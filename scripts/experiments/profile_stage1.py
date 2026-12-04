"""Profile the current classical search with paired cold-cache oracle settings."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from charging import FixedRouteOracle, OracleStatus, check_solution
from data import SyntheticConfig, generate_synthetic
from solver import randomized_greedy
from solver_ls import local_search, ruin_and_repair


def percentile(values, fraction):
    if not values:
        return None
    ranked = sorted(values)
    index = fraction * (len(ranked) - 1)
    low = int(index)
    high = min(low + 1, len(ranked) - 1)
    return ranked[low] + (index - low) * (ranked[high] - ranked[low])


def instance_for(size, seed, span):
    return generate_synthetic(size, seed, config=SyntheticConfig(
        geometry="random", station_placement="uniform", density=0.12,
        tech_pool=("fast", "normal", "slow"), cluster_sigma=8.0,
        region_span=span, depot_bias="center", layout_family="stage1",
    ))


def timed_run(instance, size, seed, mode, config):
    started = perf_counter()
    oracle = FixedRouteOracle(instance, fast_path=mode == "optimized",
                              cache_size=config["cache_capacity"], measure=True)
    init_s = perf_counter() - started
    results = {"init_s": init_s, "instance_sha": oracle.instance_fingerprint,
               "oracle_config_sha": oracle.fingerprint, "status": "RUNNING"}
    timings = Counter()
    phases = {}

    def phase(label, budget, solve):
        initial = oracle.times_s.copy()
        start = perf_counter()
        result = solve(start + budget)
        elapsed = perf_counter() - start
        phases[label] = {
            "wall_s": elapsed,
            "solver_s": oracle.times_s["solver"] - initial["solver"],
            "over_budget_s": max(0.0, elapsed - budget),
            "soft_budget_s": budget,
        }
        return result

    try:
        built = phase("construction", config["construction_deadline_s"][str(size)],
                      lambda deadline: randomized_greedy(
                          instance, restarts=1, seed=seed,
                          local_search_passes=0, local_search_budget=0,
                          oracle=oracle, deadline=deadline, timings=timings,
                      ))
        routes, plans = list(built.customer_routes), list(built.plans)
        results["construction_calls"] = oracle.calls
        results["construction_feasible"] = built.feasible
        results["construction_value_h"] = built.objective_hours if built.feasible else None
        if not built.feasible:
            results.update(status="TIMEOUT" if "deadline" in built.reason else "NO_SOLUTION",
                           reason=built.reason, validated=False)
        else:
            routes, plans, changes, local_diag = phase(
                "local_search", config["local_search_deadline_s"],
                lambda deadline: local_search(
                    routes, plans, oracle, max_passes=2, evaluation_budget=min(12 * size, 1600),
                    operators="strong_balanced", deadline=deadline, timings=timings,
                ),
            )
            results["local_diagnostics"] = local_diag.as_dict()
            results["local_value_h"] = sum(p.duration_hours for p in plans)
            routes, plans, repairs, repair_diag = phase(
                "ruin_repair", config["ruin_repair_deadline_s"],
                lambda deadline: ruin_and_repair(
                    routes, plans, oracle, instance, max_iterations=4, seed=seed,
                    evaluation_budget=min(10 * size, 1200), deadline=deadline, timings=timings,
                ),
            )
            results["repair_diagnostics"] = repair_diag.as_dict()
            start_validation = perf_counter()
            valid, reason = check_solution(instance, plans)
            timings["validation"] += perf_counter() - start_validation
            full = sum(p.duration_hours for p in plans)
            results.update(status="FEASIBLE" if valid else "ERROR", validated=valid, reason=reason,
                           full_h=full if valid else None,
                           literature_h=full - sum(instance.service_times) if valid else None,
                           route_count=len(routes), local_improvements=changes, repair_improvements=repairs)
        if oracle.status_counts[OracleStatus.ERROR]:
            results.update(status="ERROR", reason=f"{oracle.status_counts[OracleStatus.ERROR]} oracle errors")
    except Exception as exc:
        results.update(status="ERROR", validated=False, reason=f"{type(exc).__name__}: {exc}")

    wall_s = perf_counter() - started
    assert oracle.latencies_s is not None
    request_s = oracle.times_s["request"]
    solver_s = oracle.times_s["solver"]
    validation_s = oracle.times_s["validation"] + timings["validation"]
    cache_s = oracle.times_s["cache"]
    cheap_s = oracle.times_s["fast_path"]
    candidate_s = timings["candidate_generation"]
    oracle_other_s = request_s - solver_s - oracle.times_s["validation"] - cache_s - cheap_s
    other_s = wall_s - init_s - request_s - candidate_s - timings["validation"]
    assert min(other_s, oracle_other_s) >= -1e-8
    results.update(
        wall_s=wall_s, candidate_generation_s=candidate_s, validation_s=validation_s, cache_s=cache_s,
        cheap_check_s=cheap_s, solver_s=solver_s, oracle_request_s=request_s,
        oracle_other_s=oracle_other_s, search_other_s=other_s, feature_s=0.0, neural_inference_s=0.0,
        oracle_share=solver_s / wall_s, solver_p50_s=percentile(oracle.latencies_s, 0.50),
        solver_p95_s=percentile(oracle.latencies_s, 0.95),
        route_lengths=dict(oracle.route_lengths), route_status_counts=dict(oracle.status_counts),
        feasible_route_request_ratio=oracle.status_counts[OracleStatus.FEASIBLE] / max(oracle.requests, 1),
        generated_candidates=int(timings["candidate_count"]), phases=phases, **oracle.stats(),
    )
    return results


def summarize(rows, path):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["size"], row["regime"], row["mode"])].append(row)
    with path.open("w", newline="", encoding="utf-8") as handle:
        fields = ["size", "regime", "mode", "runs", "feasible", "timeouts", "no_solution", "errors",
                  "total_wall_s", "total_solver_s", "pooled_oracle_share", "median_run_oracle_share",
                  "median_run_wall_s", "requests", "executions", "cache_hits", "cheap_bypasses",
                  "duration_rejections", "local_completed", "ruin_repair_completed"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for (size, regime, mode), group in sorted(groups.items()):
            wall = sum(r["wall_s"] for r in group)
            solver = sum(r["solver_s"] for r in group)
            states = Counter(r["status"] for r in group)
            writer.writerow(dict(
                size=size, regime=regime, mode=mode, runs=len(group), feasible=states["FEASIBLE"],
                timeouts=states["TIMEOUT"], no_solution=states["NO_SOLUTION"], errors=states["ERROR"],
                total_wall_s=wall, total_solver_s=solver, pooled_oracle_share=solver / wall,
                median_run_oracle_share=statistics.median(r["oracle_share"] for r in group),
                median_run_wall_s=statistics.median(r["wall_s"] for r in group),
                requests=sum(r["oracle_requests"] for r in group),
                executions=sum(r["oracle_solver_executions"] for r in group),
                cache_hits=sum(r["oracle_cache_hits"] for r in group),
                cheap_bypasses=sum(r["oracle_cheap_exact_bypasses"] for r in group),
                duration_rejections=sum(r["oracle_cheap_duration_rejections"] for r in group),
                local_completed=sum("local_search" in r["phases"] for r in group),
                ruin_repair_completed=sum("ruin_repair" in r["phases"] for r in group),
            ))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v2/stage1_profile.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    config_bytes = args.config.read_bytes()
    config = json.loads(config_bytes)
    args.output.mkdir(parents=True, exist_ok=True)
    modes = ("optimized", "no_shortcuts")
    planned = []
    for size, count in config["sizes"].items():
        for regime_index, (regime, span) in enumerate(config["regimes"].items()):
            for index in range(count):
                seed = config["seed_namespace"] + 100 * int(size) + 20 * regime_index + index
                for repeat in range(config["replicates"]):
                    order = modes if (index + repeat) % 2 == 0 else tuple(reversed(modes))
                    planned.extend((int(size), regime, span, seed, repeat, mode) for mode in order)
    if args.profile_only:
        planned = [(80, "charging_intensive", config["regimes"]["charging_intensive"],
                    config["seed_namespace"] + 99999, 0, "optimized")]
    relevant = ("charging.py", "data.py", "solver.py", "solver_ls.py", "scripts/experiments/profile_stage1.py")
    manifest = {
        "suite": config["suite"], "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "checkout_base": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "source_sha256": {p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest() for p in relevant},
        "profile_only": args.profile_only,
        "platform": platform.platform(), "python": platform.python_version(), "cpu": platform.processor(),
        "thread_controls": {name: os.environ.get(name) for name in
                            ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
        "planned": [list(item) for item in planned],
    }
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise ValueError("Current config, source, execution environment or row keys differ from manifest")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    rows_path = args.output / "runs.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()] if rows_path.exists() else []
    complete = {tuple(row["key"]) for row in rows}
    if len(complete) != len(rows):
        raise ValueError("Duplicate completed keys")
    with rows_path.open("a", encoding="utf-8") as handle:
        for key in planned:
            if key in complete:
                continue
            size, regime, span, seed, repeat, mode = key
            start = perf_counter()
            instance = instance_for(size, seed, span)
            generation_s = perf_counter() - start
            result = timed_run(instance, size, seed + config["search_seed_offset"], mode, config)
            row = dict(key=key, size=size, regime=regime, data_seed=seed, replicate=repeat, mode=mode,
                       generation_s=generation_s, **result)
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
            rows.append(row)
            if len(rows) % 8 == 0 or result["status"] != "FEASIBLE":
                print(f"{len(rows)}/{len(planned)} {size} {regime} {mode} "
                      f"{result['status']} {result['wall_s']:.3f}s", flush=True)
    summarize(rows, args.output / "strata.csv")
    print(f"Completed {len(rows)} of {len(planned)} runs")


if __name__ == "__main__":
    main()
