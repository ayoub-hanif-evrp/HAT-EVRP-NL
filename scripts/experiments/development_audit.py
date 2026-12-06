"""Reconstruct the development endpoints independently of the frozen evaluator."""

from collections import Counter, defaultdict
from math import fsum, isclose, isfinite
from statistics import median

import numpy as np

from scripts.experiments.stage3_data import read, rows, sha


def read_frozen_targets(directory, settings):
    path = directory / "targets.json"
    frozen = read(path)
    journal = directory / "target_runs.jsonl"
    manifest = read(directory / "target_manifest.json")
    planned = {tuple(cell) for cell in manifest["planned"]}
    observed = set()
    result = {}
    if (sha(journal) != frozen["sha256"]
            or manifest["multiplier"] != settings["target_multiplier"]
            or manifest["wall_s"] != settings["target_wall_s"]
            or frozen["unavailable"]):
        raise ValueError("Frozen target inputs disagree")
    for row in rows(journal):
        instance = row["instance_id"]
        identity = instance, row["search_seed"]
        target = frozen["targets"][instance]
        if (identity not in planned or instance in result or row["status"] != "FEASIBLE"
                or not row["validated"] or row["method"] != manifest["b5"]
                or row["wall_limit_s"] != manifest["wall_s"]
                or not row["trace"] or row["trace"][-1]["wall_s"] > manifest["wall_s"]
                or row["trace"][-1]["full_h"] != row["full_h"]
                or target != row["target_h"] or target != manifest["multiplier"] * row["full_h"]):
            raise ValueError(f"Frozen target row disagrees: {identity}")
        observed.add(identity)
        result[instance] = row
    if (observed != planned or result.keys() != frozen["targets"].keys()
            or len(result) != len(manifest["planned"])
            or len(result) != frozen["observed"] or len(result) != frozen["planned"]):
        raise ValueError("Frozen target coverage disagrees")
    return result, sha(path)


def validate_trace(row):
    trace = row["trace"]
    valid = row["validated"]
    if valid != (row["status"] == "FEASIBLE"):
        raise ValueError("Run status and validation flag disagree")
    if valid and (not trace or trace[-1]["full_h"] != row["full_h"]):
        raise ValueError("Returned objective and trace disagree")
    previous = (0, float("inf"), 0)
    for event in trace:
        elapsed, full, calls = event["wall_s"], event["full_h"], event["calls"]
        if (not previous[0] <= elapsed <= row["deadline_s"] or not isfinite(full)
                or full >= previous[1] or not previous[2] <= calls <= row["oracle_solver_executions"]):
            raise ValueError("Trace contains a late, invalid or nonmonotonic incumbent")
        previous = elapsed, full, calls
    cap = row["execution_cap"]
    if (cap is not None and row["oracle_solver_executions"] > cap
            or row["oracle_requests"] != (row["oracle_solver_executions"] + row["oracle_cache_hits"]
                                           + row["oracle_cheap_exact_bypasses"])
            or not isclose(fsum(row["times"].values()), row["wall_s"], rel_tol=0, abs_tol=1e-7)):
        raise ValueError("Oracle or elapsed-time accounting disagrees")


def read_matrix(directory, targets, target_hash, correction):
    journal = directory / "runs.jsonl"
    manifest = read(directory / "manifest.json")
    summary = read(directory / "matrix_summary.json")
    plan = {tuple(cell) for cell in manifest["planned"]}
    if (sha(journal) != summary["sha256"] or manifest["targets_sha256"] != target_hash
            or len(plan) != len(manifest["planned"]) or len(plan) != summary["planned"]
            or manifest["split"] != "validation" or manifest["correction"] != correction):
        raise ValueError(f"Matrix provenance disagrees: {directory.name}")
    collected = {}
    for row in rows(journal):
        key = tuple(row["key"])
        if key not in plan or key in collected:
            raise ValueError(f"Unexpected run key: {key}")
        target = targets[key[0]]
        if (key[0] != row["instance_id"]
                or any(row[k] != target[k] for k in ("instance_sha256", "size", "regime", "target_h"))):
            raise ValueError(f"Unexpected instance or target: {key}")
        if row["status"] != "NOT_RUN":
            validate_trace(row)
        collected[key] = row
    counts = Counter(row["status"] for row in collected.values())
    if collected.keys() != plan or dict(counts) != summary["counts"] or len(collected) != summary["observed"]:
        raise ValueError(f"Matrix coverage disagrees: {directory.name}")
    return collected, counts


def solution_at_target(record, limit):
    if record["validated"]:
        for event in record["trace"]:
            if event["wall_s"] <= limit and event["full_h"] <= record["target_h"] + 1e-8:
                return event["wall_s"], event["calls"]
    return limit, None


def saving(value, reference):
    return float(1 - value / reference) if reference > 0 else None


def cluster_effect(measurements, baseline):
    """Carry every search and model seed of the same instance into each draw."""
    groups = defaultdict(list)
    for key, treatment in measurements.items():
        groups[key[0]].append((treatment, baseline[key[:3]]))
    totals = []
    for instance in sorted(groups):
        pairs = groups[instance]
        common = [(a[1], b[1]) for a, b in pairs if a[1] is not None and b[1] is not None]
        totals.append((len(pairs), sum(a[1] is not None for a, _ in pairs), sum(b[1] is not None for _, b in pairs),
                       len(common), fsum(a[0] for a, _ in pairs), fsum(b[0] for _, b in pairs),
                       sum(a for a, _ in common), sum(b for _, b in common)))
    # Seed and sample count come from the frozen Stage 2 protocol.
    picks = np.random.default_rng(722991001).integers(len(totals), size=(10000, len(totals)))
    trials = np.asarray(totals)[picks].sum(axis=1)
    fields = ("pairs", "target_hits", "control_hits", "common_successes", "restricted_time_s",
              "control_restricted_time_s", "target_calls", "control_target_calls")
    combined = dict(zip(fields, map(fsum, zip(*totals)), strict=True))
    for name, a, b in (("time", 4, 5), ("calls", 6, 7)):
        valid = trials[:, b] > 0
        samples = trials[valid]
        interval = np.quantile(1 - samples[:, a] / samples[:, b], [0.025, 0.975]).tolist() if len(samples) else None
        combined[f"{name}_ci95"] = interval
        combined[f"{name}_defined_resamples"] = len(samples)
    combined["restricted_time_saving"] = saving(combined["restricted_time_s"], combined["control_restricted_time_s"])
    combined["call_saving"] = saving(combined["target_calls"], combined["control_target_calls"])
    for name in ("pairs", "target_hits", "control_hits", "common_successes", "target_calls", "control_target_calls"):
        combined[name] = int(combined[name])
    return combined


def ordinary_effect(treatment, control):
    if treatment.keys() != control.keys():
        raise ValueError("Ordinary-regime pairs disagree")
    ratios = [row["full_h"] / control[key]["full_h"] - 1 for key, row in treatment.items()
              if row["validated"] and control[key]["validated"]]
    return dict(ordinary_total=len(treatment), kept_ordinary=len(ratios),
                ordinary_median_loss=median(ratios) if ratios else None,
                ordinary_feasibility_delta=sum(r["validated"] for r in treatment.values())
                - sum(r["validated"] for r in control.values()))


def matches(observed, expected):
    if isinstance(observed, list):
        return isinstance(expected, list) and len(observed) == len(expected) and all(
            matches(a, b) for a, b in zip(observed, expected, strict=True))
    if isinstance(observed, float):
        return expected is not None and isclose(observed, expected, rel_tol=0, abs_tol=1e-12)
    return observed == expected


def reconstruct_gate(primary, measured, settings, archived, correction):
    ordinary = defaultdict(dict)
    for key, row in measured.items():
        if key[1] == "wall" and row["regime"] in ("no_charge", "low") and key[4] in (None, settings["model_seeds"][0]):
            ordinary[key[3]][key[:3]] = row
    candidates = settings["learned_methods"] + (settings["corrective_methods"] if correction else [])
    if set(candidates) != archived["comparisons"].keys() or archived["correction"] != correction:
        raise ValueError("Archived gate comparison family disagrees")
    comparisons = []
    cleared = set()
    for method in candidates:
        controls = settings["classical_methods"] + (["B6"] if method in ("L1", "L2") else [])
        if set(controls) != archived["comparisons"][method].keys():
            raise ValueError(f"Archived comparison family disagrees: {method}")
        passes = []
        for control in controls:
            baseline = {key[:3]: value for key, value in primary[control].items()}
            effect = cluster_effect(primary[method], baseline)
            effect.update(ordinary_effect(ordinary[method], ordinary[control]))
            # Practical thresholds, including the coverage and ordinary-case rules,
            # are frozen in protocol_dev.yaml. Interval support is reported separately.
            passed = (effect["target_hits"] >= effect["control_hits"]
                      and effect["call_saving"] is not None and effect["call_saving"] >= 0.30
                      and effect["restricted_time_saving"] is not None and effect["restricted_time_saving"] >= 0.15
                      and effect["ordinary_median_loss"] is not None and effect["ordinary_median_loss"] <= 0.01
                      and effect["ordinary_feasibility_delta"] >= 0)
            effect["passed"] = passed
            effect["time_interval_supports_margin"] = bool(effect["time_ci95"] and effect["time_ci95"][0] >= 0.15)
            effect["calls_interval_supports_margin"] = bool(effect["calls_ci95"] and effect["calls_ci95"][0] >= 0.30)
            original = archived["comparisons"][method][control]
            if any(name not in original or not matches(effect[name], original[name])
                   for name in effect.keys() - {"time_defined_resamples", "calls_defined_resamples"}):
                raise ValueError(f"Archived effect or confidence interval disagrees: {method}/{control}")
            passes.append(passed)
            comparisons.append(dict(treatment=method, comparator=control, **effect))
        if all(passes):
            cleared.add(method)
    statuses = Counter(row["status"] for row in measured.values())
    errors = [row["run_id"] for row in measured.values() if row["status"] == "ERROR" or row.get("model_error")]
    outcome = bool(cleared) and not statuses["NOT_RUN"] and not errors
    if (dict(statuses) != archived["statuses"] or errors != archived["failure_runs"]
            or cleared != set(archived["candidates_clear_thresholds"]) or outcome != archived["passed"]):
        raise ValueError("Archived gate verdict disagrees")
    return comparisons, outcome
