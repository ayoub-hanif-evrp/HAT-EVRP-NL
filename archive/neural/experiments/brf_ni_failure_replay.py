"""Replay frozen V4 models and test exact insertion alternatives at failing states."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter

import torch

from experiments.brf_ni_stage1 import configuration
from experiments.v4_pilot import models
from experiments.v4_stage1 import ROOT, new, read, rows, write
from experiments.v4_teacher import LEARNING
from rf_nco.charging import Status
from rf_nco.decode import decode
from rf_nco.environment import CLOSE, Environment
from rf_nco.insertion import BudgetExhausted, Insertion
from rf_nco.validate import TIME_TOL_H, validate_solution
from rf_nco.v4_data import restore


def orders(i, state):
    return tuple(tuple(s.node for s in route if s.node in i.customers) for route in state.closed)


def map_state(instance, state):
    return dict(closed=orders(instance, state), open=state.frontier.order, pending=sorted(state.unserved),
                earliest_h=state.frontier.minimum_time(0.0), remaining_payload_kg=state.cap_kg,
                vehicles_left=state.vehicles_left)


def force_teacher(instance, plan, first):
    route_order = sorted(plan, key=lambda r: (r[0] != first, tuple(r)))
    env = Environment(instance)
    state = env.initial()
    trajectory = []
    for order in route_order:
        for action in (*order, CLOSE):
            step = env.transition(state, action)
            if step.status != Status.FEASIBLE:
                return dict(status=step.status.value, actions=trajectory, failed_action=action, reason=step.reason)
            trajectory.append(action)
            state = step.state
    checked = validate_solution(instance, state.closed)
    return dict(status="FEASIBLE", actions=trajectory, objective_h=checked.objective_h)


def compatible(instance, state, plan):
    fixed = set(orders(instance, state))
    prefix = state.frontier.order
    return fixed <= plan and (not prefix or any(route[:len(prefix)] == prefix for route in plan-fixed))


def blocked(instance, state, budget):
    spend = perf_counter()+budget
    env = Environment(instance)
    actions = env.actions(state)
    constructor = Insertion(instance)
    route_orders = orders(instance, state)
    if state.frontier.order:
        route_orders = (*route_orders, state.frontier.order)
    exact_moves = {}
    for action in actions:
        step = env.transition(state, action, eligible=actions, deadline=spend)
        status = step.status.value
        if step.status == Status.FEASIBLE and not env.deadline_load_allows_completion(step.state):
            status = "DEADLINE_LOAD_BOUND"
        exact_moves[action] = (status, step.reason)
    placements = []
    try:
        original = constructor.seed(route_orders, spend)
        for j in sorted(state.unserved):
            tail = constructor.placements(original, j, "route_tails", spend)
            insert = constructor.placements(original, j, "insertion", spend)
            node = instance.nodes[j]
            a, b = node.window_h or (0.0, instance.horizon_h)
            current = state.frontier.order[-1] if state.frontier.order else 0
            start = max(a, state.frontier.minimum_time(0.0)+instance.travel_h[current][j])
            placements.append(dict(customer=j, strict_append=exact_moves.get(j, ("MASKED", ""))[0],
                                   direct_start_h=start, latest_h=b, capacity_rejected=node.demand_kg > state.cap_kg,
                                   deadline_rejected=start > b+TIME_TOL_H,
                                   return_rejected=start+node.service_h+instance.travel_h[j][0] > instance.horizon_h+TIME_TOL_H,
                                   route_tails=[list(option[:3]) for option in tail],
                                   insertion=[list(option[:3]) for option in insert]))
    except BudgetExhausted:
        return dict(placements=placements, exact_moves=exact_moves, census="TIMEOUT", rescue=None)
    rescue = constructor.solve(space="insertion", rule="regret", initial=route_orders, wall_s=budget, observe=True)
    return dict(placements=placements, exact_moves=exact_moves, census="COMPLETE", rescue=rescue)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    design, protocol, foundation = configuration()
    v4 = ROOT/"results/v4/stage3"
    learning = read(LEARNING)
    fitted = models(v4, "continuation", learning, learning["cpu_fallback"], "cpu")
    teachers = {r["id"]: r for p in v4.glob("teacher_longer_*.jsonl") for r in rows(p) if r["status"] == "FEASIBLE"}
    descriptors = {r["id"]: r for r in rows(ROOT/"data/v4/validation/instances.jsonl") if not r["locked"]}
    failures = sorted((r for p in sorted(v4.glob("corrected_[0-9]/outcomes.jsonl")) for r in rows(p)
                       if r["method"] == "DC-RF" and r["width"] == 4 and r["result"] is None and r["id"] in teachers),
                      key=lambda r: (not descriptors[r["id"]]["primary"], r["id"], r["seed"]))
    registered = {}
    for row in failures:
        registered.setdefault(row["id"], row)
    selected = [r for size in design["development"]["sizes"]
                for r in [r for r in registered.values() if descriptors[r["id"]]["size"] == size]
                [:design["diagnosis"]["historical_failed_rows_per_size"]]]
    with new(args.output, "replays.jsonl") as stream:
        for index, old in enumerate(selected):
            if index % args.shards != args.shard:
                continue
            row = descriptors[old["id"]]
            i = restore(row, protocol, foundation)
            model, _ = fitted["DC-RF", old["seed"]]
            teacher = teachers[i.name]["orders"]
            guide = {tuple(r) for r in teacher}
            steps, leaves = [], []

            def observer(depth, active, next_beam, events):
                steps.append(dict(depth=depth, entering=len(active), kept=len(next_beam),
                                  teacher_compatible=sum(compatible(i, state, guide) for _, state in next_beam),
                                  attempts=dict(Counter(event[2] for event in events))))
                leaves[:] = [(state, eligible) for _, state, eligible in active]

            budget = design["budget_s"][str(row["size"])]
            result, _ = decode(i, model, "DC-RF", width=4, expansion_cap=6, wall_s=budget,
                               deadline_load_bound=True, observer=observer)
            leaf = max((state for state, _ in leaves), key=lambda s: -len(s.unserved), default=Environment(i).initial())
            work = blocked(i, leaf, budget*design["diagnosis"]["historical_teacher_budget_multiplier"])
            original = dict(status=old["status"], best_cover=old["best_cover"], reason=old["reason"])
            write(stream, dict(id=i.name, size=row["size"], primary=row["primary"], seed=old["seed"],
                               original=original, replay=result, beam=steps, leaf=map_state(i, leaf),
                               teacher=force_teacher(i, teacher, None), **work))
            stream.flush()


if __name__ == "__main__":
    main()
