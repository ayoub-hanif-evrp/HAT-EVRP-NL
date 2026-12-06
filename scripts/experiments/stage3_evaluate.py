"""Audit matched Stage 3 rows and apply the unchanged paired gate."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import fsum, isclose
from pathlib import Path
from statistics import mean, median

import numpy as np

from scripts.experiments.run_stage2 import write_record
from scripts.experiments.stage3_data import read, rows, setup, sha


def audit(directory):
    details = read(directory / "manifest.json")
    summary = read(directory / "matrix_summary.json")
    journal = directory / "runs.jsonl"
    records = list(rows(journal))
    planned = {tuple(key) for key in details["planned"]}
    actual = {tuple(row["key"]) for row in records}
    if actual != planned or len(actual) != len(records) or sha(journal) != summary["sha256"]:
        raise ValueError(f"Incomplete or changed journal: {directory}")
    for row in records:
        known = row["status"] == "FEASIBLE"
        if known != row["validated"]:
            raise ValueError(f"Invalid status: {row['run_id']}")
        if row["status"] == "NOT_RUN":
            continue
        trace = row["trace"]
        if any(a["wall_s"] > b["wall_s"] or a["full_h"] <= b["full_h"] or a["calls"] > b["calls"]
               for a, b in zip(trace, trace[1:])):
            raise ValueError(f"Invalid anytime trace: {row['run_id']}")
        if known:
            dec = row["objective_components"]
            if (not trace or not isclose(trace[-1]["full_h"], row["full_h"], abs_tol=1e-7)
                    or not isclose(fsum(dec[k] for k in ("travel_h", "service_h", "charging_h")),
                                   row["full_h"], abs_tol=1e-6)):
                raise ValueError(f"Invalid objective: {row['run_id']}")
        if not isclose(fsum(row["times"].values()), row["wall_s"], abs_tol=1e-8):
            raise ValueError(f"Invalid time accounting: {row['run_id']}")
        if row["execution_cap"] is not None and row["oracle_solver_executions"] > row["execution_cap"]:
            raise ValueError(f"Exceeded actual oracle cap: {row['run_id']}")
        if row["oracle_requests"] < (row["oracle_solver_executions"] + row["oracle_cache_hits"]
                                     + row["oracle_cheap_exact_bypasses"]):
            raise ValueError(f"Invalid oracle accounting: {row['run_id']}")
    openings = defaultdict(set)
    for row in records:
        if row.get("initial_h") is not None:
            instance, budget, rep, _, _ = row["key"]
            openings[instance, budget, rep].add(row["initial_h"])
    return records, sum(len(values) != 1 for values in openings.values())


def reached(row, window):
    if row["status"] == "FEASIBLE":
        for entry in row["trace"]:
            if entry["wall_s"] <= window and entry["full_h"] <= row["target_h"] + 1e-8:
                return True, entry["wall_s"], entry["calls"]
    return False, window, None


def relative_saving(treatment, control):
    return float(1 - treatment / control) if control > 0 else None


def paired_metrics(groups, samples):
    totals = np.asarray([np.sum(values, axis=0) for values in groups])
    trials = totals[samples].sum(axis=1)
    summed = totals.sum(axis=0)
    ci = []
    for numerator, denominator in ((2, 3), (4, 5)):
        valid = trials[:, denominator] > 0
        results = 1 - trials[valid, numerator] / trials[valid, denominator]
        ci.append(np.quantile(results, [0.025, 0.975]).tolist() if len(results) else None)
    treatment_hits, control_hits, treatment_time, control_time, treatment_calls, control_calls, common = summed
    return dict(target_hits=int(treatment_hits), control_hits=int(control_hits), common_successes=int(common),
                pairs=sum(map(len, groups)), restricted_time_saving=relative_saving(treatment_time, control_time),
                call_saving=relative_saving(treatment_calls, control_calls), time_ci95=ci[0], calls_ci95=ci[1],
                restricted_time_s=treatment_time, control_restricted_time_s=control_time,
                target_calls=int(treatment_calls), control_target_calls=int(control_calls))


def primary(treatment, comparator, window, boot):
    groups = defaultdict(list)
    seed_groups = defaultdict(lambda: defaultdict(list))
    for candidate in treatment:
        instance, _, rep, _, seed = candidate["key"]
        comparison = comparator[instance, rep]
        thit, ttime, tcalls = reached(candidate, window)
        chit, ctime, ccalls = reached(comparison, window)
        common = thit and chit
        record = (thit, chit, ttime, ctime, tcalls if common else 0, ccalls if common else 0, common)
        groups[instance].append(record)
        seed_groups[seed][instance].append(record)
    ids = sorted(groups)
    samples = np.random.default_rng(boot).integers(len(ids), size=(10000, len(ids)))
    whole = paired_metrics([groups[k] for k in ids], samples)
    whole["instances"] = ids
    whole["model_seed_results"] = {str(seed): paired_metrics([sub[k] for k in ids], samples)
                                   for seed, sub in seed_groups.items()}
    instance_savings = [sum(r[3] - r[2] for r in groups[k]) / len(groups[k]) for k in ids]
    whole["median_seconds_saved"] = median(instance_savings)
    return whole


def wall_summary(journal):
    buckets = defaultdict(list)
    for row in journal:
        _, budget, _, method, _ = row["key"]
        buckets[method, row["size"], row["regime"], budget].append(row)
    outputs = []
    for (method, size, regime, budget), records in sorted(buckets.items()):
        feasible = [r for r in records if r["validated"]]
        measured = [r for r in records if "times" in r]
        seconds = fsum(r["wall_s"] for r in measured)
        time_pairs = [reached(r, r["deadline_s"]) for r in measured]
        outputs.append(dict(method=method, size=size, regime=regime, budget=budget, runs=len(records),
                            status_counts=Counter(r["status"] for r in records),
                            feasible=len(feasible),
                            median_full_h=median(r["full_h"] for r in feasible) if feasible else None,
                            median_calls=median(r["oracle_solver_executions"] for r in measured) if measured else None,
                            target_hits=sum(t[0] for t in time_pairs),
                            capped_time_to_target_s=mean(t[1] for t in time_pairs) if measured else None,
                            wall_s=seconds,
                            features_s=fsum(r["times"].get("features", 0) for r in measured),
                            model_s=fsum(r["times"].get("model", 0) for r in measured),
                            model_load_s=fsum(r["times"].get("model_load", 0) for r in measured),
                            solver_s=fsum(r["times"].get("solver", 0) for r in measured),
                            fallback_runs=sum(bool(r["model_error"]) for r in measured),
                            expansions=sum(r["counters"].get("fallback_expansions", 0) for r in measured),
                            cap_reached=sum(r["execution_cap"] is not None and
                                            r["oracle_solver_executions"] == r["execution_cap"] for r in measured)))
    return outputs


def gate(initial, output, correction=None):
    settings, protocol = setup()
    all_rows, start_disagreements = audit(initial)
    if correction:
        extra, _ = audit(correction)
        all_rows.extend(extra)
    window = protocol["stage3_decision"]["primary_window_s"]
    primary_methods = defaultdict(list)
    ordinary_methods = defaultdict(dict)
    for row in all_rows:
        instance, budget, rep, method, seed = row["key"]
        if budget == "wall":
            if row["size"] == 80 and row["regime"] == "high":
                primary_methods[method].append(row)
            if row["regime"] in ("no_charge", "low") and seed in (None, settings["model_seeds"][0]):
                ordinary_methods[method][instance, rep] = row
    candidates = settings["learned_methods"] + (settings["corrective_methods"] if correction else [])
    findings = {}
    for challenger in candidates:
        baselines = settings["classical_methods"] + (["B6"] if challenger in ("L1", "L2") else [])
        comparisons = {}
        for control in baselines:
            paired = {(r["key"][0], r["key"][2]): r for r in primary_methods[control]}
            results = primary(primary_methods[challenger], paired, window, 722991001)
            left, right = ordinary_methods[challenger], ordinary_methods[control]
            if left.keys() != right.keys():
                raise ValueError("Unmatched ordinary-regime rows")
            losses = [(left[key]["full_h"] / right[key]["full_h"]) - 1
                      for key in left if left[key]["validated"] and right[key]["validated"]]
            feasible_delta = sum(r["validated"] for r in left.values()) - sum(r["validated"] for r in right.values())
            ordinary_loss = median(losses) if losses else None
            passed = (
                results["target_hits"] >= results["control_hits"] and results["call_saving"] is not None
                and results["call_saving"] >= 0.30 and results["restricted_time_saving"] is not None
                and results["restricted_time_saving"] >= 0.15 and feasible_delta >= 0
                and ordinary_loss is not None and ordinary_loss <= 0.01
            )
            comparisons[control] = dict(**results, kept_ordinary=len(losses), ordinary_total=len(left),
                                        ordinary_median_loss=ordinary_loss, ordinary_feasibility_delta=feasible_delta,
                                        time_interval_supports_margin=bool(results["time_ci95"] and
                                                                           results["time_ci95"][0] >= 0.15),
                                        calls_interval_supports_margin=bool(results["calls_ci95"] and
                                                                            results["calls_ci95"][0] >= 0.30),
                                        passed=passed)
        findings[challenger] = comparisons
    good = [name for name, tests in findings.items() if all(v["passed"] for v in tests.values())]
    good.sort(key=lambda name: (mean(reached(r, window)[1] for r in primary_methods[name]),
                                sum(reached(r, window)[2] or 0 for r in primary_methods[name]) /
                                max(1, sum(reached(r, window)[0] for r in primary_methods[name])),
                                name.startswith("L"), name))
    statuses = Counter(row["status"] for row in all_rows)
    errors = [row["run_id"] for row in all_rows if row["status"] == "ERROR" or row.get("model_error")]
    write_record(output, dict(passed=bool(good) and not statuses["NOT_RUN"] and not errors,
                 candidates_clear_thresholds=good, start_cost_disagreement_cells=start_disagreements,
                 correction=bool(correction), statuses=statuses, failure_runs=errors,
                 total_wall_s=fsum(row.get("wall_s", 0.0) for row in all_rows), comparisons=findings,
                 matrix_summary=wall_summary(all_rows)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", type=Path, required=True)
    parser.add_argument("--correction", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gate(args.matrix, args.output, args.correction)
