"""Run matched classical controls, a safety audit, and a fresh ranking diagnostic."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import asdict
import csv
from hashlib import sha256
import json
from math import fsum, isfinite
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from charging import FixedRouteOracle, OracleStatus, ROUTE_TOLERANCE, check_solution
from evrp_v2.classical import IMPROVEMENT_H, METHODS, Search
from evrp_v2.instances import cases, materialize
from evrp_v2.moves import moves


def write_record(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def append(handle, row):
    handle.write(json.dumps(row, allow_nan=False) + "\n")
    handle.flush()


def manifest(config_path, split, output):
    relevant = (config_path, *(ROOT / "evrp_v2").glob("*.py"),
                ROOT / "charging.py", ROOT / "data.py", Path(__file__),
                Path(__file__).with_name("run_stage2_b0.py"))
    return {
        "split": split,
        "code": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        "sources": {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()).hexdigest() for p in relevant},
        "profile": "Stage 1 Windows CPU environment, single process",
        "output": output.name,
    }


def run_method(instance, method, seed, policy, wall, executions):
    search = Search(instance, METHODS[method], seed=seed, policy=policy,
                    wall_limit=wall, execution_limit=executions)
    state = search.run()
    wall_s = perf_counter() - search.started
    oracle = search.oracle
    times = search.times.copy()
    times.update({name: oracle.times_s[name] for name in ("solver", "cache", "fast_path")})
    times["validation"] += oracle.times_s["validation"]
    times["oracle_other"] = oracle.times_s["request"] - fsum(
        oracle.times_s[name] for name in ("solver", "cache", "fast_path", "validation")
    )
    times["search_other"] = wall_s - fsum(times.values())
    known = search.status == "FEASIBLE" and state is not None
    objective_h = state.objective_h if known else None
    return {
        "method": method, "search_seed": seed, "wall_limit_s": wall, "execution_limit": executions,
        "status": search.status, "reason": search.reason, "validated": known, "wall_s": wall_s,
        "deadline_overshoot_s": max(0.0, wall_s - wall), "full_h": objective_h,
        "literature_h": objective_h - fsum(instance.service_times) if known else None,
        "initial_h": search.start_state.objective_h if search.start_state else None,
        "route_count": len(state.routes) if known else None,
        "routes": state.routes if known else None,
        "stop": "deadline" if perf_counter() >= search.deadline else
                "execution_cap" if executions is not None and oracle.calls >= executions else "algorithm",
        "times": dict(times), "counters": dict(search.counters),
        "oracle_outcomes": dict(oracle.status_counts), **oracle.stats(), "trace": search.trace,
    }


def select_b5(rows, output):
    grid = defaultdict(dict)
    for row in rows:
        if (row["size"] in (40, 80) and row["regime"] == "high" and row["budget"] == "wall"
                and row["method"].startswith("B5_")):
            grid[row["instance_id"], row["replicate"]][row["method"]] = row
    geometry = "B5_geometry"
    charging = "B5_charging"
    paired = [cell for cell in grid.values() if set(cell) == {geometry, charging}]
    coverage = {name: sum(cell[name]["validated"] for cell in paired) for name in (geometry, charging)}
    deltas = [(cell[charging]["full_h"] / cell[geometry]["full_h"]) - 1
              for cell in paired if cell[geometry]["validated"] and cell[charging]["validated"]]
    mean = fsum(deltas) / len(deltas) if deltas else None
    if coverage[geometry] != coverage[charging]:
        selected = max(coverage, key=coverage.get)
    else:
        selected = geometry if mean is not None and mean > 1e-9 else charging
    result = dict(selected=selected, paired=len(paired), coverage=coverage, common_feasible=len(deltas),
                  mean_charging_relative_to_geometry=mean)
    write_record(output / "selected_b5.json", result)
    return result


def historical_b0(instance_case, config, archive, row_seed):
    limit = config["pilot"]["historical_h2_hard_timeout_s"]
    started = perf_counter()
    try:
        proc = subprocess.run(
            [sys.executable, str(Path(__file__).with_name("run_stage2_b0.py")), str(archive),
             json.dumps(asdict(instance_case)), str(row_seed), str(config["max_conditioning_attempts"])],
            cwd=ROOT, text=True, capture_output=True, timeout=limit, check=False,
        )
        wall = perf_counter() - started
        if proc.returncode:
            return dict(method="B0", status="ERROR", validated=False, wall_s=wall,
                        reason=(proc.stderr or proc.stdout).replace(str(ROOT), "<checkout>")
                        .replace(str(archive), "<archive>")[-600:])
        payload = json.loads(proc.stdout.splitlines()[-1])
        return dict(method="B0", wall_s=wall, **payload)
    except subprocess.TimeoutExpired:
        return dict(method="B0", status="TIMEOUT", validated=False, wall_s=perf_counter() - started,
                    reason="Frozen worker exceeded its external process limit")


def pilot(args, config):
    rows = []
    if args.archive is None:
        raise ValueError("--archive is required for the frozen B0 baseline")
    baseline_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=args.archive).strip()
    if baseline_sha != "e3e130fd9c4faa2aef214c302e91a4bc131a8656":
        raise ValueError("B0 requires the archived v1 checkout")
    policy = config["pilot"]
    planned = [(case.key, budget, rep, method)
               for case in cases(config, "dev_pilot") for budget in ("wall", "executions")
               for rep in range(policy["wall_replicates" if budget == "wall" else "execution_replicates"])
               for method in config["methods"]]
    planned += [(case.key, "historical", 0, "B0") for case in cases(config, "dev_pilot")
                if case.size in policy["historical_h2_sizes"]]
    details = manifest(args.config, "dev_pilot", args.output)
    details.update(planned=planned, b0_code=baseline_sha)
    write_record(args.output / "manifest.json", details)
    with (args.output / "runs.jsonl").open("x", encoding="utf-8") as journal:
        for case in cases(config, "dev_pilot"):
            instance, entry, _ = materialize(case, config["max_conditioning_attempts"])
            shared = {k: entry[k] for k in ("instance_id", "instance_sha256", "seed", "regime", "size", "family")}
            wall = config["wall_budgets_s"][str(case.size)]
            cap = config["execution_budgets"][str(case.size)]
            for budget in ("wall", "executions"):
                reps = policy["wall_replicates" if budget == "wall" else "execution_replicates"]
                for rep in range(reps):
                    seed = case.seed + 10117
                    order = config["methods"].copy()
                    random.Random(seed + rep).shuffle(order)
                    for method in order:
                        result = run_method(instance, method, seed, policy, wall if budget == "wall" else wall * 3,
                                            cap if budget == "executions" else None)
                        row = dict(budget=budget, replicate=rep, **shared, **result)
                        rows.append(row)
                        append(journal, row)
            if case.size in policy["historical_h2_sizes"]:
                row = dict(budget="historical", replicate=0, **shared,
                           **historical_b0(case, config, args.archive, case.seed + 10117))
                if "regenerated_instance_sha256" in row:
                    assert row["regenerated_instance_sha256"] == shared["instance_sha256"]
                rows.append(row)
                append(journal, row)
            print(case.key, f"{len(rows)}/{len(planned)}", flush=True)
    chosen = select_b5(rows, args.output)
    assert len({(r["instance_id"], r["budget"], r["replicate"], r["method"]) for r in rows}) == len(planned)
    with (args.output / "strata.csv").open("x", newline="", encoding="utf-8") as handle:
        groups = defaultdict(list)
        for row in rows:
            groups[row["size"], row["regime"], row["budget"], row["method"]].append(row)
        writer = csv.writer(handle)
        writer.writerow(("size", "regime", "budget", "method", "runs", "feasible", "timeout", "error",
                         "median_full_h", "wall_s", "exclusive_solver_s", "executions", "safe_rejections",
                         "fast_bypasses", "cache_hits", "accepted_perturbations"))
        for key, group in sorted(groups.items()):
            values = [row["full_h"] for row in group if row["validated"]]
            states = Counter(row["status"] for row in group)
            writer.writerow((*key, len(group), len(values), states["TIMEOUT"], states["ERROR"],
                             median(values) if values else None, fsum(row["wall_s"] for row in group),
                             fsum(row.get("times", {}).get("solver", 0) for row in group) if key[3] != "B0" else None,
                             sum(row.get("oracle_solver_executions") or 0 for row in group),
                             sum(row.get("counters", {}).get("safe_rejections", 0) for row in group),
                             sum(row.get("oracle_cheap_exact_bypasses", 0) for row in group),
                             sum(row.get("oracle_cache_hits", 0) for row in group),
                             sum(row.get("counters", {}).get("accepted_perturbations", 0) for row in group)))
            if key[3] == chosen["selected"]:
                writer.writerow((*key[:3], "B5", len(group), len(values), states["TIMEOUT"], states["ERROR"],
                                 median(values) if values else None, fsum(row["wall_s"] for row in group),
                                 fsum(row["times"]["solver"] for row in group),
                                 sum(row["oracle_solver_executions"] for row in group),
                                 sum(row["counters"].get("safe_rejections", 0) for row in group),
                                 sum(row["oracle_cheap_exact_bypasses"] for row in group),
                                 sum(row["oracle_cache_hits"] for row in group),
                                 sum(row["counters"].get("accepted_perturbations", 0) for row in group)))
    print(chosen)


def evaluate_move(oracle, move):
    plans = tuple(oracle.solve(route) for route in move.routes)
    unknown = [plan for plan in plans if plan.status in (OracleStatus.ERROR, OracleStatus.TIMEOUT)]
    if unknown:
        return "UNKNOWN", None, unknown[0].reason
    if not all(plan.feasible for plan in plans):
        return "INFEASIBLE", None, ""
    return "FEASIBLE", fsum(plan.duration_hours for plan in plans), ""


def audit_bounds(args, config):
    counts = Counter()
    limit = config["bounds_audit"]["candidate_routes_per_instance"]
    started = perf_counter()
    write_record(args.output / "manifest.json", manifest(args.config, "dev_bounds", args.output))
    with (args.output / "candidate_oracle_audit.jsonl").open("x", encoding="utf-8") as handle:
        for case in cases(config, "dev_bounds"):
            instance, entry, _ = materialize(case, config["max_conditioning_attempts"])
            engine = Search(instance, METHODS["B4"], seed=case.seed, policy=config["pilot"], wall_limit=15)
            state = engine.construct()
            if state is None:
                counts["initializer_failures"] += 1
                append(handle, dict(instance=entry["instance_id"], kind="initializer", status="NO_SOLUTION"))
                continue
            oracle = FixedRouteOracle(instance, fast_path=False)
            rng = random.Random(case.seed)
            for iteration in range(limit):
                route = tuple(rng.sample(instance.customers, 1 + iteration % 8))
                exact = oracle.solve(route)
                lower = engine.bounds.measure(route)
                bad = exact.feasible and (lower.lower_h > exact.duration_hours + ROUTE_TOLERANCE
                                          or engine.bounds.impossible((lower,)))
                counts["route_cases"] += 1
                counts["false_safe"] += bool(bad)
                counts["unknown"] += exact.status in (OracleStatus.ERROR, OracleStatus.TIMEOUT)
                append(handle, dict(instance=instance.name, kind="route", routes=(route,),
                                    lower_h=lower.lower_h if isfinite(lower.lower_h) else None,
                                    exact_h=exact.duration_hours if exact.feasible else None,
                                    status=exact.status, reason=exact.reason, false_safe=bool(bad)))
            neighborhood = list(moves(state.routes))
            for move in rng.sample(neighborhood, min(limit, len(neighborhood))):
                metrics = tuple(engine.bounds.measure(route) for route in move.routes)
                old_h = fsum(state.plans[i].duration_hours for i in move.affected)
                impossible = engine.bounds.impossible(metrics)
                rejected = engine.bounds.cannot_improve(metrics, old_h, IMPROVEMENT_H)
                status, cost, reason = evaluate_move(oracle, move)
                bad = (cost is not None and
                       (impossible or rejected and cost < old_h - IMPROVEMENT_H))
                counts["move_cases"] += 1
                counts["safe_rejections"] += impossible or rejected
                counts["false_safe"] += bool(bad)
                counts["unknown"] += status == "UNKNOWN"
                append(handle, dict(instance=instance.name, kind=move.kind, routes=move.routes,
                                    old_h=old_h, exact_h=cost, status=status, reason=reason,
                                    impossible=impossible, rejected=rejected, false_safe=bool(bad)))
            print(case.key, counts["move_cases"], "moves", flush=True)
    passed = (not any(counts[key] for key in ("false_safe", "unknown", "initializer_failures"))
              and counts["move_cases"] >= config["bounds_audit"]["safe_move_cases_minimum"])
    write_record(args.output / "summary.json", dict(passed=passed, elapsed_s=perf_counter() - started, **counts))
    print(passed, counts)


def headroom(args, config):
    plan = config["headroom_gate"]
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    selected = selection["selected"]
    write_record(args.output / "manifest.json", dict(manifest(args.config, "dev_headroom", args.output),
                                                    selected_b5=selected))
    summaries = []
    phase_costs = defaultdict(list)
    with (args.output / "candidate_labels.jsonl").open("x", encoding="utf-8") as labels:
        for case in cases(config, "dev_headroom"):
            instance, _, _ = materialize(case, config["max_conditioning_attempts"])
            search = Search(instance, METHODS[selected], seed=case.seed + 10117, policy=config["pilot"],
                            wall_limit=config["wall_budgets_s"][str(case.size)])
            best = search.run()
            wall_s = perf_counter() - search.started
            phase_costs[case.size, case.regime].append((search.oracle.times_s["solver"], wall_s))
            distinct = set()
            for tag, state in zip(plan["states"], (search.start_state, best), strict=True):
                base = dict(instance=instance.name, size=case.size, regime=case.regime, state=tag,
                            search_status=search.status, search_wall_s=wall_s,
                            search_solver_s=search.oracle.times_s["solver"])
                if state is None or state.routes in distinct or search.status != "FEASIBLE":
                    summaries.append(dict(status="NOT_RUN", reason="Unresolved or duplicate state", **base))
                    continue
                distinct.add(state.routes)
                groups = defaultdict(list)
                for move in moves(state.routes):
                    item = search.prepare(state, move, "charging", True)
                    if item is not None:
                        groups[move.kind].append(item)
                rng = random.Random(case.seed + plan["sample_seed_offset"] + len(distinct))
                population = [item for group in groups.values()
                              for item in rng.sample(group, min(len(group), plan["per_move_kind_sample"]))]
                oracle = FixedRouteOracle(instance, measure=True)
                ordered = sorted(population, key=lambda item: (item.priority, item.move))
                gains = []
                unknowns = 0
                for rank, item in enumerate(ordered, 1):
                    status, cost, reason = evaluate_move(oracle, item.move)
                    gain = max(0.0, item.old_h - cost) if cost is not None else 0.0
                    gains.append(gain if gain > IMPROVEMENT_H else 0.0)
                    unknowns += status == "UNKNOWN"
                    append(labels, dict(instance=instance.name, state=tag, rank=rank,
                                        move=item.move.kind, affected=item.move.affected, routes=item.move.routes,
                                        status=status, reason=reason, old_h=item.old_h, new_h=cost, gain_h=gain,
                                        b4_priority=item.priority))
                optimum = max(gains, default=0.0)
                cutoffs = {str(k): {"b4_gain_h": max(gains[:k], default=0.0),
                                    "relative_regret": 1 - max(gains[:k], default=0.0) / optimum if optimum > 0 else None}
                           for k in plan["cutoffs"]}
                summaries.append(dict(status="UNKNOWN" if unknowns else "EXACT", case_candidates=sum(map(len, groups.values())),
                                      labeled=len(gains), unknown=unknowns, best_gain_h=optimum, cutoffs=cutoffs,
                                      label_solver_s=oracle.times_s["solver"], executions=oracle.calls, **base))
            print(case.key, search.status, flush=True)
    primary_key = plan["primary_size"], plan["primary_regime"]
    by_instance = defaultdict(list)
    for row in summaries:
        if (row["size"], row["regime"]) != primary_key or row["status"] != "EXACT":
            continue
        value = row["cutoffs"][str(plan["primary_cutoff"])]["relative_regret"]
        if value is not None:
            by_instance[row["instance"]].append(value)
    regret = median(fsum(values) / len(values) for values in by_instance.values()) if by_instance else None
    solver, wall = map(fsum, zip(*phase_costs[primary_key], strict=True))
    unresolved = any(row["status"] == "UNKNOWN" or row["search_status"] == "ERROR" for row in summaries)
    passed = (not unresolved and len(by_instance) >= plan["minimum_distinct_instances_with_positive_gain"]
              and regret is not None and regret >= plan["minimum_median_relative_regret"]
              and solver / wall >= plan["minimum_expensive_share"])
    gate = dict(passed=passed, positive_instances=len(by_instance), median_relative_regret=regret,
                expensive_solver_share=solver / wall, primary_cutoff=plan["primary_cutoff"],
                unresolved=unresolved, state_results=summaries)
    write_record(args.output / "headroom.json", gate)
    print({k: v for k, v in gate.items() if k != "state_results"})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("pilot", "bounds", "headroom"))
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v2/protocol_dev.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "results/v2/stage2")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    args.config = args.config.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text(encoding="utf-8"))
    {"pilot": pilot, "bounds": audit_bounds, "headroom": headroom}[args.command](args, config)


if __name__ == "__main__":
    main()
