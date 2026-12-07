"""Compare the exact engine with independent open and closed charging references."""

from argparse import ArgumentParser
from collections import Counter
import json
from math import fsum, inf, isfinite
from pathlib import Path
import random
from time import perf_counter

from experiments.build_data_v3 import CONFIG, ROOT, emit, open_output, read
from experiments.continuous_reference import solve
from experiments.stage1_audit import records
from rf_nco.charging import FixedOrderReference, Status
from rf_nco.data import parse_montoya
from rf_nco.frontier import FrontierEngine
from rf_nco.generate import Case, materialize
from rf_nco.instance import Curve, Instance, Kind, Node
from rf_nco.validate import ENERGY_TOL_KWH, TIME_TOL_H, InvalidPlan


def metric(rng, size, asymmetric):
    values = [[0 if i == j else rng.randint(2, 13) for j in range(size)] for i in range(size)]
    if not asymmetric:
        for i in range(size):
            for j in range(i):
                values[i][j] = values[j][i]
    for middle in range(size):
        for start in range(size):
            for end in range(size):
                values[start][end] = min(values[start][end], values[start][middle] + values[middle][end])
    return tuple(tuple(v / 4 for v in row) for row in values)


def fixture(index):
    rng = random.Random(835000000 + index)
    asymmetric = (index // 4) % 2 == 0
    count = index % 4
    nodes = [Node(Kind.DEPOT, 0, 0), Node(Kind.CUSTOMER, 1, 0, 15, 0.25),
             Node(Kind.CUSTOMER, 2, 0, 15, 0.125)]
    curves = ((0, 0.125, 0.75), (0, 0.25, 0.625), (0, 0.1875, 0.875))
    for station in range(count):
        nodes.append(Node(Kind.STATION, 3 + station, 0, curve=Curve((0, 2, 4), curves[station])))
    horizon = rng.choice((1.25, 2, 2.75, 3.5, 4.5))
    i = Instance(f"v3-analytic-{index}", nodes, metric(rng, len(nodes), asymmetric),
                 metric(rng, len(nodes), asymmetric), 4, 25 if index % 11 == 0 else 50,
                 horizon, 0.5, "verification")
    order = rng.choice(((1,), (2,), (1, 2), (2, 1)))
    return i, order, asymmetric


def append_order(instance, order, deadline):
    engine = FrontierEngine(instance, cache_capacity=0)
    frontier = engine.initial_frontier()
    for node in order:
        result = engine.extend(frontier, node, deadline=deadline)
        if result.status != Status.FEASIBLE:
            return engine, result
        frontier = result.frontier
    return engine, result


def check_open(output):
    totals = Counter()
    with open_output(output, "open_cases.jsonl") as handle:
        for index in range(240):
            i, order, asymmetric = fixture(index)
            start = perf_counter()
            engine, result = append_order(i, order, start + 2)
            frontier = result.frontier
            levels = {j / 4 for j in range(17)}
            if frontier:
                points = {x for p in frontier.pieces for x in (p.lo, p.hi)}
                levels.update(points)
                levels.update(x + offset for x in points for offset in (-1e-8, 1e-8)
                              if 0 < x + offset < i.battery_kwh)
                ordered = sorted(points)
                levels.update((x + y) / 2 for x, y in zip(ordered, ordered[1:]))
            outcomes = []
            for energy in sorted(levels):
                reference = solve(i, order, threshold=energy, exact_rational=True, horizon_slack=TIME_TOL_H,
                                  deadline=perf_counter() + 2)
                actual = frontier.minimum_time(energy) if frontier else inf
                outcome = "AGREE"
                if not reference.complete or result.status in (Status.TIMEOUT, Status.ERROR):
                    outcome = "UNRESOLVED"
                elif isfinite(actual) != isfinite(reference.duration_h):
                    outcome = "FEASIBILITY_MISMATCH"
                    if isfinite(actual):
                        neighboring = solve(i, order, threshold=max(0, energy - ENERGY_TOL_KWH),
                                            exact_rational=True, horizon_slack=TIME_TOL_H,
                                            deadline=perf_counter()+2)
                        if neighboring.complete and abs(actual - neighboring.duration_h) <= TIME_TOL_H:
                            outcome = "ENERGY_BOUNDARY_ROUNDOFF"
                    elif frontier and frontier.witness(max(0, energy - ENERGY_TOL_KWH)):
                        neighboring = frontier.minimum_time(max(0, energy - ENERGY_TOL_KWH))
                        if abs(neighboring - reference.duration_h) <= TIME_TOL_H:
                            outcome = "ENERGY_BOUNDARY_ROUNDOFF"
                elif isfinite(actual) and abs(actual - reference.duration_h) > TIME_TOL_H:
                    outcome = "TIME_MISMATCH"
                if isfinite(actual):
                    try:
                        plan, actual_soc = frontier.witness(energy)
                        if actual_soc < energy - ENERGY_TOL_KWH:
                            raise InvalidPlan("Witness SOC below threshold")
                        engine._verify_open(plan, actual, energy, order=order)
                    except InvalidPlan as error:
                        outcome = str(error)
                totals[outcome] += 1
                outcomes.append(dict(threshold_kwh=energy, reference_h=reference.duration_h if isfinite(reference.duration_h) else None,
                                     frontier_h=actual if isfinite(actual) else None, walks=reference.walks, outcome=outcome))
            emit(handle, dict(instance_id=i.name, order=order, asymmetric=asymmetric, stations=len(i.stations),
                              instance_sha256=i.fingerprint(), horizon_h=i.horizon_h, status=result.status.value,
                              reason=result.reason, elapsed_s=perf_counter()-start, tests=outcomes))
    return dict(totals)


def closed_orders():
    rng = random.Random(835010000)
    original_rows = records(ROOT / "data/manifests/montoya.jsonl")
    for row in original_rows:
        if row["customers"] not in (10, 20, 40):
            continue
        i = parse_montoya(ROOT / row["xml"])
        seen = set()
        for repetition in range(7):
            count = 1 + repetition % 4
            order = tuple(rng.sample(i.customers, count))
            while order in seen:
                order = tuple(rng.sample(i.customers, count))
            seen.add(order)
            yield i, order, row["split"]
    config = read(CONFIG)
    for row in records(ROOT / "data/manifests/synthetic.jsonl"):
        if row["split"] != "development" or row["case_index"] >= 13:
            continue
        case = Case(row["split"], row["size"], row["regime"], row["case_index"], row["seed"],
                    row["profile_family"], row["locked"])
        if case.locked:
            raise ValueError("Locked synthetic case encountered in a development verification")
        i, _ = materialize(case, row["attempt"], config)
        for count in (1, 2, 3, 4, 5):
            yield i, tuple(rng.sample(i.customers, count)), row["regime"]


def check_closed(output, wall_s):
    counts = Counter()
    max_difference = 0.0
    with open_output(output, "closed_orders.jsonl") as handle:
        for index, (i, order, role) in enumerate(closed_orders()):
            start = perf_counter()
            engine, prefix = append_order(i, order, start + wall_s)
            new = engine.close(prefix.frontier, deadline=start + wall_s) if prefix.frontier else prefix
            duration = getattr(new, "duration_h", None)
            elapsed = perf_counter() - start
            start = perf_counter()
            old = FixedOrderReference(i).solve(order, deadline=start + wall_s)
            legacy_elapsed = perf_counter() - start
            diff = None
            reference = None
            if new.status == old.status == Status.FEASIBLE:
                diff = abs(duration - old.duration_h)
                max_difference = max(diff, max_difference)
                outcome = "AGREE" if diff <= TIME_TOL_H else "MISMATCH"
            elif new.status == old.status == Status.PROVEN_INFEASIBLE:
                outcome = "AGREE_INFEASIBLE"
            else:
                outcome = "UNRESOLVED"
            lower = None
            if outcome == "UNRESOLVED":
                nodes = (0, *order, 0)
                direct_h = fsum(i.travel_h[a][b] for a, b in zip(nodes, nodes[1:]))
                direct_h += fsum(i.nodes[c].service_h for c in order)
                energy = fsum(i.energy_kwh[a][b] for a, b in zip(nodes, nodes[1:]))
                min_rate = min(((curve.cumulative_h[1] - curve.cumulative_h[0]) /
                                (curve.energy_kwh[1] - curve.energy_kwh[0])
                                for curve in (i.nodes[s].curve for s in i.stations)), default=inf)
                lower = direct_h + (min_rate * (energy - i.battery_kwh) if energy > i.battery_kwh else 0.0)
                if lower > i.horizon_h + TIME_TOL_H and new.status == Status.PROVEN_INFEASIBLE:
                    outcome = "INDEPENDENT_INFEASIBLE_LOWER_BOUND"
            if outcome in ("UNRESOLVED", "MISMATCH"):
                reference = solve(i, order, close=True, horizon_slack=TIME_TOL_H, deadline=perf_counter()+1)
                if reference.complete and duration is not None and abs(reference.duration_h-duration) <= TIME_TOL_H:
                    outcome = "INDEPENDENT_FRONTIER_AGREES"
                elif reference.complete and not isfinite(reference.duration_h) and new.status == Status.PROVEN_INFEASIBLE:
                    outcome = "INDEPENDENT_INFEASIBLE"
            counts[outcome] += 1
            emit(handle, dict(row=index, instance_id=i.name, regime=role, customers=len(i.customers), stations=len(i.stations),
                              order=order, frontier_status=new.status.value, frontier_reason=new.reason, frontier_h=duration,
                              frontier_s=elapsed, legacy_status=old.status.value, legacy_reason=old.reason,
                              legacy_h=old.duration_h, legacy_s=legacy_elapsed, difference_h=diff,
                              analytical_lower_bound_h=lower,
                              reference_h=reference.duration_h if reference and isfinite(reference.duration_h) else None,
                              reference_complete=reference.complete if reference else None, outcome=outcome))
    return dict(counts=counts, max_difference_h=max_difference, wall_per_method_s=wall_s)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--kind", choices=("open", "closed"), required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--wall-per-method-s", type=float, default=0.5)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    result = check_open(args.output) if args.kind == "open" else check_closed(args.output, args.wall_per_method_s)
    result["elapsed_s"] = perf_counter() - start
    with open_output(args.output, "summary.json") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result)


if __name__ == "__main__":
    main()
