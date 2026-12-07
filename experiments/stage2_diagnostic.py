"""Prospectively frozen nonlearning comparison on reserved frontier diagnostics."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from itertools import combinations, islice
import json
from math import fsum, inf
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

import numpy as np

from experiments.build_data_v3 import CONFIG, ROOT, emit, open_output, read
from experiments.stage1_audit import known_reference, records
from experiments.stage2_profile import input_instance
from rf_nco._legacy.moves import moves
from rf_nco.charging import FixedOrderReference, FixedOrderResult, Status
from rf_nco.frontier import Frontier, FrontierEngine
from rf_nco.generate import singleton
from rf_nco.validate import Stop, validate_prefix, validate_route, validate_solution


PROTOCOL = ROOT / "configs/v3/stage2_diagnostic.json"
CLOSE = 0


@dataclass(frozen=True, slots=True)
class State:
    unserved: frozenset[int]
    frontier: Frontier
    closed: tuple
    current: FixedOrderResult | None = None


def route_order(instance, stops):
    return tuple(stop.node for stop in stops if stop.node in instance.customers)


def permitted(instance, state, seed):
    used = fsum(instance.nodes[node].demand_kg for node in state.frontier.order)
    endpoint = state.frontier.order[-1] if state.frontier.order else 0
    compatible = [j for j in state.unserved if used + instance.nodes[j].demand_kg <= instance.payload_kg]
    compatible.sort(key=lambda j: (instance.travel_h[endpoint][j], j))
    options = compatible[:3]
    if len(compatible) > 3:
        options.append(random.Random(seed + len(state.unserved)).choice(compatible[3:]))
    return options


def candidates(engine, state, seed, deadline):
    good, statuses = {}, Counter()
    for node in permitted(engine.instance, state, seed):
        prefix = engine.extend(state.frontier, node, deadline=deadline)
        if prefix.frontier is None:
            statuses[prefix.status.value] += 1
            continue
        result = engine.close(prefix.frontier, deadline=deadline)
        statuses[result.status.value] += 1
        if result.status == Status.FEASIBLE:
            good[node] = prefix.frontier, result
    return good, statuses


def committed_points(engine, state):
    i = engine.instance
    endpoint = state.frontier.order[-1]
    path = state.current.stops
    where = next(index for index, stop in enumerate(path) if stop.node == endpoint)
    check = validate_prefix(i, path[:where + 1], order=state.frontier.order)
    earliest = state.frontier.witness(0)[1]
    high = max(piece.hi for piece in state.frontier.pieces)
    return ((check.duration_h, check.departure_kwh[-1]),
            ((state.frontier.minimum_time(0), earliest), (state.frontier.minimum_time(high), high)))


def point_estimate(i, origin, customer, elapsed, initial):
    """A scalar route estimate over one station per gap and valid charge choices."""
    e, t = i.energy_kwh, i.travel_h
    first = [(origin, initial, 0.0)]
    first.extend((s, initial-e[origin][s], t[origin][s]) for s in i.stations if e[origin][s] <= initial)
    best = inf
    for before, soc, time_before in first:
        base = elapsed + time_before + t[before][customer] + i.nodes[customer].service_h
        curve = i.nodes[before].curve if before != origin else None
        available = i.battery_kwh if curve else soc
        leg = e[before][customer]
        if base + t[customer][0] >= best or leg > available:
            continue
        reach_depot = leg + e[customer][0]
        if reach_depot <= available:
            additional = curve.time_at(max(soc, reach_depot)) - curve.time_at(soc) if curve else 0.0
            best = min(best, base + additional + t[customer][0])
        for after in i.stations:
            arrive_at = leg + e[customer][after]
            home = e[after][0]
            travel = base + t[customer][after] + t[after][0]
            if arrive_at > available or home > i.battery_kwh or travel >= best:
                continue
            after_curve = i.nodes[after].curve
            departures = (soc,) if curve is None else (max(soc, arrive_at), min(available, max(soc, arrive_at+home)))
            for departure in departures:
                first_charge = curve.time_at(departure) - curve.time_at(soc) if curve else 0.0
                actual_arrival = max(0.0, departure-arrive_at)
                second_charge = after_curve.time_at(max(actual_arrival, home)) - after_curve.time_at(actual_arrival)
                best = min(best, travel + first_charge + second_charge)
    return best


def priorities(engine, state, options, standalones, methods):
    if not state.frontier.order:
        return {method: {node: result.duration_h for node, (_, result) in options.items()} for method in methods}
    i = engine.instance
    origin = state.frontier.order[-1]
    result = {m: {CLOSE: 0.0} for m in methods}
    scalar = committed_points(engine, state) if any(m in ("S", "E") for m in methods) else None
    for node, (_, plan) in options.items():
        marginal = state.current.duration_h + standalones[node] + i.vehicle_cost_h
        if "F" in methods:
            result["F"][node] = plan.duration_h - marginal
        if "S" in methods:
            value = point_estimate(i, origin, node, *scalar[0])
            result["S"][node] = (value if value <= i.horizon_h else plan.duration_h) - marginal
        if "E" in methods:
            value = min(point_estimate(i, origin, node, *point) for point in scalar[1])
            result["E"][node] = (value if value <= i.horizon_h else plan.duration_h) - marginal
    return result


def advance(engine, state, action, options):
    if action == CLOSE:
        return State(state.unserved, engine.initial_frontier(), (*state.closed, state.current.stops))
    frontier, plan = options[action]
    return State(state.unserved - {action}, frontier, state.closed, plan)


def run_construction(i, engine, method, seeds, standalones, witnesses, wall):
    start = perf_counter()
    deadline = start + wall
    state = State(frozenset(i.customers), engine.initial_frontier(), ())
    history, outcomes = [], Counter()
    rng = random.Random(seeds)
    while state.unserved and perf_counter() < deadline:
        found, statuses = candidates(engine, state, seeds, deadline)
        outcomes.update(statuses)
        if state.frontier.order:
            history.append(state)
        if not found:
            if state.frontier.order:
                state = advance(engine, state, CLOSE, found)
            else:
                node = min(state.unserved)
                state = State(state.unserved-{node}, engine.initial_frontier(), (*state.closed, witnesses[node]))
                outcomes["SINGLETON_FALLBACK"] += 1
            continue
        if method == "random":
            action = rng.choice((*found, CLOSE)) if state.frontier.order and rng.random() < 0.25 else rng.choice(tuple(found))
        else:
            scores = priorities(engine, state, found, standalones, (method,))[method]
            action = min(scores, key=lambda j: (scores[j], j))
        state = advance(engine, state, action, found)
    routes = list(state.closed)
    if state.current is not None:
        routes.append(state.current.stops)
    if state.unserved:
        routes.extend(witnesses[node] for node in sorted(state.unserved))
    check = validate_solution(i, routes)
    return dict(objective_h=check.objective_h, vehicles=len(routes), charge_h=check.charge_h, wall_s=perf_counter()-start,
                covered=True, deadline_fallback_customers=len(state.unserved), statuses=outcomes), history


def teacher(i, oracle, budget=180):
    start = perf_counter()
    deadline = start + 2.5
    initial = known_reference(i, 0.5)
    paths = [tuple(Stop(**stop) for stop in route) for route in initial["stops"]]
    incumbent = {route_order(i, p): (validate_route(i, p).duration_h, p) for p in paths}
    calls = 0
    accepted = Counter()
    while calls < budget and perf_counter() < deadline:
        orders = tuple(sorted(incumbent))

        def direct_lower(order):
            sequence = (0, *order, 0)
            return i.vehicle_cost_h + fsum(i.travel_h[a][b] + i.nodes[b].service_h
                                          for a, b in zip(sequence, sequence[1:]))

        shortlist = []
        for move in moves(orders):
            if perf_counter() >= deadline:
                break
            if any(fsum(i.nodes[c].demand_kg for c in order) > i.payload_kg for order in move.routes):
                continue
            old = fsum(incumbent[orders[k]][0] + i.vehicle_cost_h for k in move.affected)
            bound = fsum(direct_lower(order) for order in move.routes) - old
            if bound < -1e-9:
                shortlist.append((bound, old, move))
        best = None
        for _, old, move in sorted(shortlist, key=lambda row: (row[0], row[2])):
            replacement = {}
            for order in move.routes:
                if calls >= budget or perf_counter() >= deadline:
                    break
                result = oracle.solve(order, deadline=deadline)
                calls += 1
                if result.status != Status.FEASIBLE:
                    break
                replacement[order] = result.duration_h, result.stops
            if len(replacement) != len(move.routes):
                continue
            new = fsum(time + i.vehicle_cost_h for time, _ in replacement.values())
            if new < old - 1e-9 and (best is None or new-old < best[0]):
                best = new-old, move, replacement
            if calls >= budget or perf_counter() >= deadline:
                break
        if best is None:
            break
        _, move, replacement = best
        for k in move.affected:
            incumbent.pop(orders[k])
        incumbent.update(replacement)
        accepted[move.kind] += 1
    best_paths = tuple(incumbent[order][1] for order in sorted(incumbent))
    checked = validate_solution(i, best_paths)
    return best_paths, dict(initial_h=initial["objective_h"], objective_h=checked.objective_h, exact_route_calls=calls,
                            wall_s=perf_counter()-start, accepted=accepted, covered=True)


def teacher_states(engine, paths, wall=15):
    i = engine.instance
    start = perf_counter()
    state = State(frozenset(i.customers), engine.initial_frontier(), ())
    history = []
    for path in paths:
        for node in route_order(i, path):
            appended = engine.extend(state.frontier, node, deadline=start+wall)
            if appended.frontier is None:
                return history, appended.status.value
            solution = engine.close(appended.frontier, deadline=start+wall)
            if solution.status != Status.FEASIBLE:
                return history, solution.status.value
            state = advance(engine, state, node, {node: (appended.frontier, solution)})
            history.append(state)
        state = advance(engine, state, CLOSE, {})
    return history, "COMPLETE"


def completion(i, oracle, state, paths, witnesses, exact_memo, wall):
    start = perf_counter()
    deadline = start + wall
    pending = set(state.unserved)
    routes = list(state.closed)
    if state.current is not None:
        stem = state.frontier.order
        result = state.current
        for _ in range(2):
            if not pending or perf_counter() >= deadline:
                break
            choices = []
            for node in sorted(pending, key=lambda j: (i.travel_h[stem[-1]][j], j))[:3]:
                option = oracle.solve((*stem, node), deadline=deadline)
                if option.status == Status.FEASIBLE:
                    choices.append((option.duration_h, node, option))
            if not choices:
                break
            _, node, result = min(choices, key=lambda cand: cand[:2])
            pending.remove(node)
            stem = (*stem, node)
        routes.append(result.stops)
    fallback = 0
    for path in paths:
        order = tuple(node for node in route_order(i, path) if node in pending)
        if not order:
            continue
        if order not in exact_memo and perf_counter() < deadline:
            actual = oracle.solve(order, deadline=deadline)
            if actual.status == Status.FEASIBLE:
                exact_memo[order] = actual.stops
        if order in exact_memo:
            routes.append(exact_memo[order])
        else:
            routes.extend(witnesses[c] for c in order)
            fallback += len(order)
    checked = validate_solution(i, routes)
    return dict(objective_h=checked.objective_h, charge_h=checked.charge_h, vehicles=len(routes),
                wall_s=perf_counter()-start, singleton_fallback=fallback, covered=True)


def sampled_states(histories):
    seen = set()
    policy = (("scalar_greedy", (0.0, 0.5)), ("random", (0.0, 1.0)), ("teacher", (0.5, 1.0)))
    for (label, positions), track in zip(policy, histories):
        lengths = {state.frontier.order[0]: len(state.frontier.order) for state in track}
        for position in positions:
            def distance(entry):
                index, state = entry
                order = state.frontier.order
                size = lengths[order[0]]
                fraction = (len(order)-1) / max(1, size-1)
                return abs(fraction-position), index

            for index, state in sorted(enumerate(track), key=distance):
                key = state.closed, state.frontier.order
                if state.unserved and key not in seen:
                    seen.add(key)
                    yield label, index, state
                    break


def measure(i, row, policy):
    seed = row["seed"] + policy["seed_offset"]
    witnesses = {node: singleton(i, node) for node in i.customers}
    singleton_cost = {node: validate_route(i, route).duration_h for node, route in witnesses.items()}
    results = {}
    for method in ("S", "E", "F", "random"):
        own = FrontierEngine(i)
        results[method], history = run_construction(i, own, method, seed, singleton_cost, witnesses,
                                                    policy["construction_wall_per_policy_s"])
        if method == "S":
            greedy_history = history
    independent = FixedOrderReference(i)
    paths, teacher_result = teacher(i, independent)
    engine = FrontierEngine(i)
    teacher_history, teacher_status = teacher_states(engine, paths)
    histories = (greedy_history, history, teacher_history)
    shortlists = []
    teacher_plans = {route_order(i, path): path for path in paths}
    for label, at, state in sampled_states(histories):
        proposed = permitted(i, state, seed)
        found, statuses = candidates(engine, state, seed, perf_counter()+1.5)
        scores = priorities(engine, state, found, singleton_cost, ("S", "E", "F"))
        choices = {m: min(values, key=lambda node: (values[node], node)) for m, values in scores.items()}
        actions = {}
        for action in (*found, CLOSE):
            following = advance(engine, state, action, found)
            actions[action] = completion(i, FixedOrderReference(i), following, paths, witnesses, teacher_plans.copy(),
                                         policy["completion_wall_per_action_s"])
        ranked = sorted(actions.values(), key=lambda value: value["objective_h"])
        best = ranked[0]["objective_h"]
        regrets = {m: actions[node]["objective_h"]-best for m, node in choices.items()}
        actual_soc, extrema = committed_points(engine, state)
        shortlists.append(dict(trajectory=label, state_index=at, order=state.frontier.order, unserved=sorted(state.unserved),
                               vehicle_payload_kg=i.payload_kg-fsum(i.nodes[j].demand_kg for j in state.frontier.order),
                               committed_witness=actual_soc, earliest_and_max=extrema, current_closure_h=state.current.duration_h,
                               prefix_piece_count=len(state.frontier.pieces), candidates=list(found), statuses=statuses,
                               uniform_action=proposed[-1] if len(proposed) == 4 else None,
                               scores=scores, chosen=choices, completion=actions, regrets_h=regrets,
                               best_sampled_h=best, second_margin_h=ranked[1]["objective_h"]-best if len(ranked)>1 else None))
    return dict(instance_id=i.name, instance_sha256=i.fingerprint(), size=row["size"], regime=row["regime"],
                methods=results, teacher=teacher_result, teacher_replay_status=teacher_status, states=shortlists)


def summarize(rows, policy):
    rng = np.random.default_rng(835033711)
    strata = {}
    for regime in ("no_charge", "low", "high"):
        for size in (20, 40, 80):
            group = [r for r in rows if r["size"] == size and r["regime"] == regime]
            if not group:
                continue
            f_obj = np.array([r["methods"]["F"]["objective_h"] for r in group])
            pairs = {}
            samples = rng.integers(len(group), size=(policy["headroom"]["bootstrap_draws"], len(group)))
            for method in ("S", "E"):
                x = np.array([r["methods"][method]["objective_h"] for r in group])
                delta = (x-f_obj)/x
                reduction = np.array([mean((s["regrets_h"][method]-s["regrets_h"]["F"])/r["teacher"]["objective_h"]
                                           for s in r["states"]) if r["states"] else 0.0 for r in group])
                lower, upper = np.quantile(delta[samples].mean(axis=1), (0.025, 0.975))
                hours_low, hours_high = np.quantile((x-f_obj)[samples].mean(axis=1), (0.025, 0.975))
                material = reduction >= policy["headroom"]["min_relative_reference_regret_reduction"]
                fraction_low, fraction_high = np.quantile(material[samples].mean(axis=1), (0.025, 0.975))
                pairs[method] = dict(mean_relative_objective_saving=float(delta.mean()), relative_95_ci=[float(lower), float(upper)],
                                     mean_saving_h=float((x-f_obj).mean()), saving_h_95_ci=[float(hours_low), float(hours_high)],
                                     material_regret_instance_fraction=float(material.mean()),
                                     material_fraction_95_ci=[float(fraction_low), float(fraction_high)])
            strata[f"{size}-{regime}"] = dict(cases=len(group), states=sum(len(r["states"]) for r in group),
                                             comparisons=pairs)
    pair_counts = Counter()
    mask_statuses = Counter()
    exploration = Counter()
    for row in rows:
        for a, b in combinations(row["states"], 2):
            if a["order"][-1] != b["order"][-1] or a["unserved"] != b["unserved"] or a["candidates"] != b["candidates"]:
                continue
            dh = policy["scalar_near_match_h"]
            de = policy["scalar_near_match_kwh"]
            dw = policy["scalar_near_match_kg"]
            x, y = a["committed_witness"], b["committed_witness"]
            if abs(x[0]-y[0]) > dh or abs(x[1]-y[1]) > de or abs(a["current_closure_h"]-b["current_closure_h"]) > dh:
                continue
            if abs(a["vehicle_payload_kg"]-b["vehicle_payload_kg"]) <= dw:
                pair_counts["near_S_pairs"] += 1
                pair_counts["different_F_choice"] += a["chosen"]["F"] != b["chosen"]["F"]
        for state in row["states"]:
            mask_statuses.update(state["statuses"])
            uniform = state["uniform_action"]
            actions = state["completion"]
            key = str(uniform) if str(uniform) in actions else uniform
            if key in actions:
                exploration["sampled_uniform_feasible"] += 1
                exploration["sampled_uniform_strictly_best"] += actions[key]["objective_h"] < min(
                    value["objective_h"] for other, value in actions.items() if other != key)-1e-9
    return dict(instances=len(rows), cells=strata, scalar_near_matches=pair_counts, common_mask_statuses=mask_statuses,
                candidate_sampling=exploration, coverage={method: sum(r["methods"][method]["covered"] for r in rows)
                                                          for method in ("S", "E", "F")})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/synthetic.jsonl")
    cli.add_argument("--skip", type=int, default=0)
    cli.add_argument("--take", type=int, default=160)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    data = read(CONFIG)
    policy = read(PROTOCOL)
    inputs = (r for r in records(args.manifest) if r["split"] == policy["data_role"])
    results = []
    with open_output(args.output, "diagnostic.jsonl") as stream:
        for row in islice(inputs, args.skip, args.skip+args.take):
            instance = input_instance(row, data)
            outcome = measure(instance, row, policy)
            emit(stream, outcome)
            stream.flush()
            results.append(outcome)
    summary = summarize(results, policy)
    with open_output(args.output, "summary.json") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
