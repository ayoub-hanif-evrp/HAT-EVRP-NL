"""Reconcile Stage 3 returned solutions and sampled labels independently."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from math import fsum, isclose
from pathlib import Path
import random
from time import perf_counter

from charging import FixedRouteOracle, check_solution
from evrp_v2.classical import State
from evrp_v2.moves import Move
from evrp_v2.ranking import MoveFeatures
from scripts.experiments.run_stage2 import write_record
from scripts.experiments.stage3_data import development_cases, rows, setup, sha
from evrp_v2.classical import METHODS, Search


def verify(targets, labels, matrices, output):
    settings, protocol = setup()
    start = perf_counter()
    development = {}
    all_hashes = set()
    for split in ("train", "validation"):
        for case, instance, info in development_cases(settings, protocol, split):
            if info["instance_sha256"] in all_hashes:
                raise ValueError(f"Repeated instance: {case.key}")
            all_hashes.add(info["instance_sha256"])
            development[case.key] = instance, info

    counts = Counter()
    maximum = 0.0
    catalog = defaultdict(list)
    for source in [targets / "target_runs.jsonl", *(path / "runs.jsonl" for path in matrices)]:
        for row in rows(source):
            catalog[row["instance_id"]].append(row)
    for identity, solutions in catalog.items():
        instance, info = development[identity]
        oracle = FixedRouteOracle(instance)
        for row in solutions:
            if not row["validated"]:
                counts[row["status"]] += 1
                continue
            if row["instance_sha256"] != info["instance_sha256"]:
                raise ValueError(f"Mismatched run instance: {identity}")
            routes = [oracle.solve(route) for route in row["routes"]]
            feasible, reason = check_solution(instance, routes)
            if not feasible:
                raise ValueError(f"Independent feasibility failure: {identity}: {reason}")
            error = abs(fsum(route.duration_hours for route in routes) - row["full_h"])
            maximum = max(error, maximum)
            if error > 1e-8:
                raise ValueError(f"Independent objective discrepancy: {identity}: {error}")
            counts["replayed_solution"] += 1

    states = {(row["instance_id"], row["step"]): row["routes"]
              for row in rows(labels / "state_rows.jsonl") if row["status"] == "LABELED"}
    # Deterministic reservoir by split, analytical eligibility and exact outcome.
    rng = random.Random(722991059)
    reservoirs = defaultdict(list)
    observed = Counter()
    journal = labels / "labels.jsonl.gz"
    with gzip.open(journal, "rt", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["partition"], row["rank_eligible"], row["status"]
            observed[key] += 1
            bucket = reservoirs[key]
            if len(bucket) < 50:
                bucket.append(row)
            else:
                i = rng.randrange(observed[key])
                if i < 50:
                    bucket[i] = row
    label_errors = []
    for key, bucket in sorted(reservoirs.items()):
        for row in bucket:
            identity, step = row["instance_id"], row["step"]
            instance, info = development[identity]
            if row["instance_sha256"] != info["instance_sha256"]:
                raise ValueError(f"Mismatched label instance: {identity}")
            oracle = FixedRouteOracle(instance)
            routes = tuple(map(tuple, states[identity, step]))
            state = State.build(routes, [oracle.solve(route) for route in routes])
            if not check_solution(instance, list(state.plans))[0]:
                raise ValueError(f"Invalid label source state {identity}, step {step}")
            engine = Search(instance, METHODS["B4"], seed=0, policy=protocol["pilot"], wall_limit=10)
            move = Move.build(row["move_kind"], tuple(row["affected"]), tuple(map(tuple, row["routes"])))
            item = engine.prepare(state, move, "charging", False)
            features = MoveFeatures(engine.bounds, state).row(item)
            if any(not isclose(a, b, rel_tol=0, abs_tol=1e-8)
                   for a, b in zip(features, row["x"], strict=True)):
                raise ValueError(f"Feature replay discrepancy: {identity}, step {step}")
            predicted_eligibility = engine.prepare(state, move, "charging", True) is not None
            new_routes = [oracle.solve(route) for route in move.routes]
            failed = next((plan for plan in new_routes if not plan.feasible), None)
            status = failed.status if failed is not None else "FEASIBLE"
            if (status != row["status"] and row["status"] not in ("TIMEOUT", "ERROR")
                    or predicted_eligibility != row["rank_eligible"]):
                label_errors.append([identity, step, status, row["status"], predicted_eligibility])
            elif status == "FEASIBLE" and row["delta_h"] is not None:
                delta = fsum(route.duration_hours for route in new_routes) - item.old_h
                if abs(delta - row["delta_h"]) > 1e-8:
                    label_errors.append([identity, step, delta, row["delta_h"]])
            counts["replayed_label"] += 1
    write_record(output, dict(
        counts=counts, exact_solution_max_error_h=maximum, label_errors=label_errors,
        sampled_label_groups=[(*key, observed[key], len(bucket)) for key, bucket in sorted(reservoirs.items())],
        wall_s=perf_counter() - start, label_sha256=sha(journal),
    ))
    if label_errors:
        raise ValueError("Label discrepancies found, see the independent audit")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--matrix", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.targets, args.labels, args.matrix, args.output)
