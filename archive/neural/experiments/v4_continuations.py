"""Force candidate actions and price their independently checked continuations."""

from argparse import ArgumentParser
from math import exp
from pathlib import Path
import random
from time import perf_counter

from experiments.v4_stage1 import ROOT, PROTOCOL, FOUNDATION, new, read, rows, write
from experiments.v4_teacher import LEARNING, cohort
from rf_nco.charging import Status
from rf_nco.classical import Classical
from rf_nco.environment import CLOSE, Environment
from rf_nco.v4_data import restore


def teachers(root, split):
    result = {}
    for file in sorted(root.glob(f"{split}_teacher_*/teacher.jsonl")):
        if not file.with_name("summary.json").exists():
            raise ValueError(f"Teacher shard remains incomplete: {file}")
        for row in rows(file):
            if row["id"] in result:
                raise ValueError(f"Duplicate teacher: {row['id']}")
            result[row["id"]] = row
    return result


def replay(instance, orders):
    env = Environment(instance)
    state = env.initial()
    trajectory = []
    for route in orders:
        for action in (*route, CLOSE):
            eligible = env.actions(state)
            step = env.transition(state, action, eligible=eligible)
            if step.status != Status.FEASIBLE:
                raise ValueError((instance.name, action, step.status, step.reason))
            trajectory.append((state, eligible, action))
            state = step.state
    if not state.terminal:
        raise ValueError("Teacher target does not serve all customers")
    return env, trajectory


def signature(state):
    return ([[(s.node, s.charge_kwh) for s in route] for route in state.closed], list(state.frontier.order))


def candidates(instance, state, eligible, known, ranked, seed, maximum):
    current = state.frontier.order[-1] if state.frontier.order else 0
    other = [j for j in eligible if j != CLOSE]
    nearest = sorted(other, key=lambda j: (instance.travel_h[current][j], j))
    urgent = sorted(other, key=lambda j: ((instance.nodes[j].window_h or (0, instance.horizon_h))[1], j))
    rng = random.Random(seed)
    explore = rng.sample(other, len(other))
    choices = [known, CLOSE, *ranked[:2], *nearest[:1], *explore[:1], *urgent, *nearest]
    return list(dict.fromkeys(j for j in choices if j in eligible))[:maximum]


def label(env, state, eligible, actions, known, conf, seed, *, scale=1):
    policy = conf["label"]
    budget = policy["wall_s"][str(len(env.i.customers))]*scale
    results = []
    for action in actions:
        started = perf_counter()
        step = env.transition(state, action, eligible=eligible, deadline=started+budget)
        status, reason = step.status, step.reason
        objective, evaluations = None, 0
        if status == Status.FEASIBLE:
            successor = step.state
            remainder = budget-(perf_counter()-started)
            if successor.terminal:
                objective = successor.closed_h
            elif remainder > 0:
                solved = Classical(env.i).solve(wall_s=remainder, seed=seed, starts=policy["restarts"],
                                               move_evaluations=0, closed=successor.closed,
                                               prefix=successor.frontier.order)
                status, objective, evaluations, reason = solved.status, solved.objective_h, solved.evaluations, solved.reason
            else:
                status, reason = Status.TIMEOUT, "Forced transition consumed budget"
        if status == Status.ERROR:
            raise RuntimeError(reason)
        results.append(dict(action=action, status=status.value, objective_h=objective, reason=reason,
                            evaluations=evaluations, wall_s=perf_counter()-started))
    feasible = [row for row in results if row["status"] == Status.FEASIBLE.value]
    target = []
    if len(feasible) >= 2:
        best = min(row["objective_h"] for row in feasible)
        reference = next((r["objective_h"] for r in feasible if r["action"] == known), best)
        span = max(reference-state.closed_h, policy["objective_scale_floor_h"])
        weights = [exp(-(row["objective_h"]-best)/span/policy["temperature"]) for row in feasible]
        target = [(r["action"], w/sum(weights)) for r, w in zip(feasible, weights)]
    return dict(state=signature(state), known=known, attempts=results, target=target)


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--device", choices=("cpu", "gpu"), required=True)
    arg.add_argument("--teacher-root", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("--shards", type=int, default=1)
    arg.add_argument("--shard", type=int, default=0)
    args = arg.parse_args()
    conf, protocol, foundation = read(LEARNING), read(PROTOCOL), read(FOUNDATION)
    teacher = teachers(args.teacher_root, "training")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with new(args.output.parent, args.output.name) as journal:
        for index, row in enumerate(cohort("training", args.device, conf)):
            if index % args.shards != args.shard:
                continue
            source = teacher[row["id"]]
            if source["status"] != Status.FEASIBLE.value:
                write(journal, dict(id=row["id"], status="NO_TEACHER", labels=[]))
                continue
            i = restore(row, protocol, foundation)
            env, states = replay(i, source["orders"])
            selected = [states[(k+1)*len(states)//(conf["label"]["training_states_per_case"]+1)]
                        for k in range(conf["label"]["training_states_per_case"])]
            labels, larger = [], None
            for state, actions, known in selected:
                tested = candidates(i, state, actions, known, (), row["seed"], conf["label"]["alternatives"])
                labels.append(label(env, state, actions, tested, known, conf, row["seed"]))
                if index < conf["label"]["larger_budget_rows"] and larger is None:
                    larger = label(env, state, actions, tested, known, conf, row["seed"], scale=4)
            write(journal, dict(id=i.name, status="LABELED", labels=labels, larger=larger))
            journal.flush()


if __name__ == "__main__":
    main()
