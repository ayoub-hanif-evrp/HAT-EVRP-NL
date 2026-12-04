"""Measure large-instance search phases from independently checked singleton starts."""

from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from charging import FixedRouteOracle, OracleStatus, check_solution
from scripts.experiments.profile_stage1 import instance_for, percentile
from solver_ls import local_search, ruin_and_repair


def measure(instance, witness, seed, config):
    start = perf_counter()
    oracle = FixedRouteOracle(instance, cache_size=config["cache_capacity"], measure=True)
    init_s = perf_counter() - start
    timings = Counter()
    routes, plans = [(c,) for c in instance.customers], list(witness)
    search_start = perf_counter()
    routes, plans, _, local = local_search(
        routes, plans, oracle, max_passes=2, evaluation_budget=min(12 * len(routes), 1600),
        operators="strong_balanced", deadline=search_start + config["local_search_deadline_s"],
        timings=timings,
    )
    local_s = perf_counter() - search_start
    local_solver_s = oracle.times_s["solver"]
    repair_start = perf_counter()
    routes, plans, _, repair = ruin_and_repair(
        routes, plans, oracle, instance, max_iterations=4, seed=seed,
        evaluation_budget=min(10 * len(instance.customers), 1200),
        deadline=repair_start + config["ruin_repair_deadline_s"], timings=timings,
    )
    repair_s = perf_counter() - repair_start
    validation_start = perf_counter()
    valid, reason = check_solution(instance, plans)
    final_validation_s = perf_counter() - validation_start
    wall_s = perf_counter() - start
    exclusive_validation = oracle.times_s["validation"] + final_validation_s
    oracle_other = oracle.times_s["request"] - sum(oracle.times_s[name] for name in
                                                   ("solver", "validation", "cache", "fast_path"))
    search_other = wall_s - init_s - oracle.times_s["request"] - timings["candidate_generation"] - final_validation_s
    assert oracle.latencies_s is not None
    status = "FEASIBLE" if valid and not oracle.status_counts[OracleStatus.ERROR] else "ERROR"
    return dict(
        status=status, reason=reason, checked=valid, wall_s=wall_s, init_s=init_s,
        validation_s=exclusive_validation, local_s=local_s, local_solver_s=local_solver_s,
        repair_s=repair_s, repair_solver_s=oracle.times_s["solver"] - local_solver_s,
        local_diag=local.as_dict(), repair_diag=repair.as_dict(), candidate_generation_s=timings["candidate_generation"],
        cache_s=oracle.times_s["cache"], cheap_check_s=oracle.times_s["fast_path"],
        oracle_other_s=oracle_other, search_other_s=search_other, feature_s=0.0, neural_inference_s=0.0,
        solver_p50_s=percentile(oracle.latencies_s, 0.50), solver_p95_s=percentile(oracle.latencies_s, 0.95),
        route_lengths=dict(oracle.route_lengths), route_status_counts=dict(oracle.status_counts),
        full_h=sum(plan.duration_hours for plan in plans) if valid else None, **oracle.stats(),
    )


def main(output):
    config = json.loads((ROOT / "configs/v2/stage1_profile.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=True)
    relevant = ["charging.py", "data.py", "solver_ls.py", "scripts/experiments/profile_stage1.py",
                "scripts/experiments/profile_stage1_large_phases.py", "configs/v2/stage1_profile.json"]
    planned = [(size, regime, span, config["seed_namespace"] + 100 * size + 20 * i + index)
               for size in (160, 320) for i, (regime, span) in enumerate(config["regimes"].items())
               for index in range(config["sizes"][str(size)])]
    manifest = {
        "purpose": "Supplement when a from-scratch construction times out. Excluded from the original gate aggregate.",
        "same_original_instances": True,
        "search_replicates": config["replicates"],
        "planned_instance_keys": planned,
        "source_sha256": {path: hashlib.sha256((ROOT / path).read_bytes()).hexdigest() for path in relevant},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    rows = []
    with (output / "runs.jsonl").open("x", encoding="utf-8") as handle:
        for size, regime, span, seed in planned:
            instance = instance_for(size, seed, span)
            start = perf_counter()
            witness_oracle = FixedRouteOracle(instance)
            witness = [witness_oracle.solve((c,)) for c in instance.customers]
            valid, reason = check_solution(instance, witness)
            init = dict(size=size, regime=regime, seed=seed, witness_valid=valid, witness_reason=reason,
                        witness_wall_s=perf_counter() - start,
                        witness_solver_calls=witness_oracle.calls, instance_sha=witness_oracle.instance_fingerprint)
            for replicate in range(config["replicates"]):
                result = measure(instance, witness, seed + config["search_seed_offset"], config) if valid else {
                    "status": "NOT_RUN", "reason": "Singleton start failed independent coverage",
                }
                row = dict(replicate=replicate, **init, **result)
                rows.append(row)
                handle.write(json.dumps(row, allow_nan=False) + "\n")
                handle.flush()
            print(size, regime, seed, "validated" if valid else "witness unavailable", flush=True)
    with (output / "strata.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("size", "regime", "planned", "validated_search", "local_wall_s", "local_solver_s",
                         "repair_wall_s", "repair_solver_s", "wall_s"))
        for size in (160, 320):
            for regime in config["regimes"]:
                group = [row for row in rows if row["size"] == size and row["regime"] == regime]
                writer.writerow((size, regime, len(group), sum(row["status"] == "FEASIBLE" for row in group),
                                 *(sum(row.get(key, 0) for row in group) for key in
                                   ("local_s", "local_solver_s", "repair_s", "repair_solver_s", "wall_s"))))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Provide an output directory")
    main(Path(sys.argv[1]))
