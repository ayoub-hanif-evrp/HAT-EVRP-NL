"""Collect independent exact labels on deterministic, stratified move samples."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import gzip
import json
from math import fsum
from pathlib import Path
import random
from time import perf_counter, process_time

from charging import FixedRouteOracle, OracleStatus
from evrp_v2.classical import IMPROVEMENT_H, METHODS, OracleFailure, Search
from evrp_v2.moves import moves
from evrp_v2.ranking import FEATURES, MoveFeatures, outcomes
from scripts.experiments.stage3_data import ROOT, development_cases, manifest, setup, sha
from scripts.experiments.run_stage2 import append, write_record


def search_states(instance, method, seed, protocol, settings):
    search = Search(instance, METHODS[method], seed=seed, policy=protocol["pilot"],
                    wall_limit=settings["label_search_wall_guard_s"],
                    execution_limit=settings["label_search_execution_guard"])
    states = {}
    reason = ""
    try:
        state = search.construct()
        if state is None:
            return states, search.reason or "initial state unavailable"
        wanted = settings["state_iterations"]
        for step in range(max(wanted) + 1):
            if step in wanted:
                states[step] = state
            if search.stop() or step == max(wanted):
                break
            state = search.improve(state, cap=settings["label_search_cap"])
            if search.stop():
                break
            state = search.perturb(state) or search.best
        if len(states) != len(wanted):
            reason = "state collection reached guard"
    except OracleFailure as error:
        reason = str(error)
    return states, reason


def sampled_moves(search, state, rng, settings):
    reservoirs = defaultdict(list)
    counts = Counter()
    for move in moves(state.routes):
        keep = search.prepare(state, move, "geometry", True) is not None
        size = settings["label_sample_by_group" if keep else "label_rejected_sample_by_group"]
        key = move.kind, keep
        counts[key] += 1
        bucket = reservoirs[key]
        if len(bucket) < size:
            bucket.append(move)
        else:
            index = rng.randrange(counts[key])
            if index < size:
                bucket[index] = move
    for (kind, eligible), bucket in sorted(reservoirs.items()):
        for move in sorted(bucket):
            yield move, eligible, counts[kind, eligible], len(bucket) / counts[kind, eligible]


def evaluate(oracle, item):
    counters = oracle.stats()
    before = oracle.times_s["solver"]
    started = perf_counter()
    plans = []
    status = OracleStatus.FEASIBLE
    reason = ""
    for route in item.move.routes:
        plan = oracle.solve(route)
        if not plan.feasible:
            status, reason = plan.status, plan.reason
            break
        plans.append(plan)
    delta = fsum(plan.duration_hours for plan in plans) - item.old_h if status == OracleStatus.FEASIBLE else None
    return dict(status=status, reason=reason, delta_h=delta, wall_s=perf_counter() - started,
                solver_s=oracle.times_s["solver"] - before,
                **{k: v - counters[k] for k, v in oracle.stats().items()})


def labels(output):
    settings, protocol = setup()
    output.mkdir(parents=True, exist_ok=True)
    sources = [Path(__file__), ROOT / "evrp_v2/ranking.py"]
    details = manifest(settings, ["train", "validation"], sources)
    details.update(feature_names=FEATURES, metadata="groups keyed by instance_id and state_step",
                   states=settings["state_iterations"], name="stage3-candidate-labels-v1")
    write_record(output / "labels_manifest.json", details)
    counts = Counter()
    started = perf_counter()
    cpu_started = process_time()
    with (
        (output / "state_rows.jsonl").open("x", encoding="utf-8") as state_log,
        gzip.open(output / "labels.jsonl.gz", "xt", encoding="utf-8", compresslevel=4) as label_log,
    ):
        for split in ["train", "validation"]:
            for case, instance, info in development_cases(settings, protocol, split):
                counts[f"planned_{split}"] += 1
                if perf_counter() - started >= settings["limits"]["labels_wall_s"]:
                    append(state_log, dict(instance_id=case.key, split=split, status="NOT_RUN",
                                           reason="global label wall cap"))
                    continue
                case_start = perf_counter()
                seed = case.seed + settings["label_seed_offset"]
                policies = settings["label_policies"]
                method = policies[case.index % len(policies)]
                states, reason = search_states(instance, method, seed, protocol, settings)
                emitted = 0
                label_oracle = FixedRouteOracle(instance, measure=True)
                feature_search = Search(instance, METHODS["B4"], seed=seed, policy=protocol["pilot"],
                                       wall_limit=settings["label_search_wall_guard_s"])
                unique = set()
                for step, state in states.items():
                    if state.routes in unique:
                        append(state_log, dict(instance_id=case.key, split=split, step=step,
                                               status="DUPLICATE", routes=state.routes))
                        continue
                    unique.add(state.routes)
                    grouped = sampled_moves(feature_search, state, random.Random(seed + step), settings)
                    builder = MoveFeatures(feature_search.bounds, state)
                    state_count = 0
                    for move, eligible, population, probability in grouped:
                        item = feature_search.prepare(state, move, "charging", False)
                        values = builder.row(item)
                        exact = evaluate(label_oracle, item)
                        target = outcomes(exact["status"], exact["delta_h"])
                        if not eligible and target is not None and target[1]:
                            counts["false_safe_rejections"] += 1
                        row = dict(instance_id=case.key, instance_sha256=info["instance_sha256"],
                                   split=split, partition=("fit" if split == "train" else
                                         "calibration" if case.index < 2 else "diagnostics"),
                                   size=case.size, regime=case.regime, step=step,
                                   move_kind=move.kind, affected=move.affected, routes=move.routes,
                                   rank_eligible=eligible, stratum_population=population,
                                   sample_probability=probability, x=values,
                                   geometry_priority=values[FEATURES.index("direct_delta_h")],
                                   charging_priority=min(item.priority, 4 * instance.max_route_hours),
                                   **exact)
                        label_log.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
                        counts[f"{split}_{exact['status']}"] += 1
                        state_count += 1
                    emitted += state_count
                    append(state_log, dict(instance_id=case.key, split=split, step=step,
                                           status="LABELED", routes=state.routes, labels=state_count))
                counts[f"completed_{split}"] += 1
                label_log.flush()
                append(state_log, dict(instance_id=case.key, split=split, status="INSTANCE_COMPLETE",
                                       reason=reason, method=method, search_seed=seed, labels=emitted,
                                       label_solver_s=label_oracle.times_s["solver"],
                                       wall_s=perf_counter() - case_start))
    write_record(output / "label_summary.json", dict(
        counts=counts, wall_s=perf_counter() - started, cpu_s=process_time() - cpu_started,
        labels_sha256=sha(output / "labels.jsonl.gz"), states_sha256=sha(output / "state_rows.jsonl"),
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    labels(parser.parse_args().output)
