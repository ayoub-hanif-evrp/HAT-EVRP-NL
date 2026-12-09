"""Reconstruct paired pilot tables and uncertainty from complete run journals."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.v4_continuations import replay
from experiments.v4_stage1 import FOUNDATION, PROTOCOL, new, read, rows, write
from experiments.v4_teacher import LEARNING, cohort, validation_cohort
from rf_nco.policy import MODES
from rf_nco.v4_data import restore
from rf_nco.validate import TIME_TOL_H, Stop, validate_solution


def ci(values):
    finite = np.asarray(values)[np.isfinite(values)]
    return np.quantile(finite, [.025, .975]).tolist() if len(finite) else None


def compare(by_id, population, candidate, reference, width, conf, seed_values=None):
    seeds = conf["seeds"] if seed_values is None else seed_values
    instance_effects = []
    savings = []
    times = []
    objective_diff_h = []
    components = defaultdict(list)
    n_first, n_second, n_common = 0, 0, 0
    for key in population:
        cover, pair_savings = [], []
        for seed in seeds:
            first = by_id[key][candidate, seed, width]
            second = by_id[key][reference, seed, width] if reference != "Classical" else by_id[key][reference, None, None]
            a, b = first["result"], second["result"]
            n_first += a is not None
            n_second += b is not None
            cover.append(int(a is not None)-int(b is not None))
            times.append(first["wall_s"]-second["wall_s"])
            if a is not None and b is not None:
                n_common += 1
                change = (b["objective_h"]-a["objective_h"])/b["objective_h"]
                difference = b["objective_h"]-a["objective_h"]
                pair_savings.append(change)
                savings.append(change)
                objective_diff_h.append(difference)
                for field in ("travel_h", "service_h", "wait_h", "charge_h", "vehicles"):
                    components[field].append(b[field]-a[field])
        instance_effects.append((mean(cover), sum(pair_savings), len(pair_savings)))
    n_case = len(population)
    n = n_case*len(seeds)
    if not n:
        return dict(cases=0, pairs=0, common=0)
    column = np.asarray(instance_effects)
    rng = np.random.default_rng(861300010)
    draw = rng.integers(n_case, size=(conf["gate"]["bootstrap_replicates"], n_case))
    grouped = column[draw].sum(axis=1)
    nonzero = grouped[:, 2] != 0
    objective_ci = ci(grouped[nonzero, 1]/grouped[nonzero, 2])
    difference = (n_first-n_second)/n
    trivial_cover = all(row[0] == 0 for row in instance_effects)
    # An exact upper incidence bound when all observed clusters show zero coverage contrast.
    unseen = 1-.05**(1/n_case) if trivial_cover else None
    return dict(cases=n_case, pairs=n, common=n_common, rf_covers=n_first, reference_covers=n_second,
                common_instances=int(np.count_nonzero(column[:, 2])),
                coverage_difference=difference, coverage_ci=ci(grouped[:, 0]/n_case),
                no_observed_coverage_difference_95_upper_incidence=unseen,
                objective_saving=mean(savings) if savings else None, objective_ci=objective_ci,
                no_common_bootstrap_fraction=1-float(nonzero.mean()),
                objective_saving_median=median(savings) if savings else None,
                objective_saving_h=mean(objective_diff_h) if savings else None,
                components_delta_h={field: mean(data) for field, data in components.items()},
                wins=sum(v > 1e-8 for v in savings), ties=sum(abs(v) <= 1e-8 for v in savings),
                losses=sum(v < -1e-8 for v in savings), wall_difference_s=mean(times))


def labels(root, eligible):
    statuses = Counter()
    amounts = Counter()
    stable, changed, incomparable = 0, 0, 0
    for path in sorted([*root.glob("teacher_labels_*.jsonl"), *root.glob("aggregate_*.jsonl")]):
        for row in rows(path):
            if row["id"] not in eligible:
                continue
            source = "aggregate" if path.name.startswith("aggregate") else "teacher"
            amounts[(source, "cases")] += 1
            for record in row["labels"]:
                amounts[(source, "states")] += 1
                amounts[(source, "comparisons")] += bool(record["target"])
                statuses.update((source, attempt["status"]) for attempt in record["attempts"])
            if row.get("larger"):
                a = {r["action"]: r["objective_h"] for r in row["labels"][0]["attempts"] if r["objective_h"] is not None}
                b = {r["action"]: r["objective_h"] for r in row["larger"]["attempts"] if r["objective_h"] is not None}
                both = a.keys() & b.keys()
                if len(both) < 2:
                    incomparable += 1
                elif min(both, key=lambda j: (a[j], j)) == min(both, key=lambda j: (b[j], j)):
                    stable += 1
                else:
                    changed += 1
    return dict(counts={f"{origin}_{field}": n for (origin, field), n in (amounts+statuses).items()},
                larger_budget_best_same=stable, larger_budget_best_changed=changed, larger_budget_incomparable=incomparable)


def action_summary(probes):
    counts = Counter()
    for row in probes:
        p = row["predictions"]
        for index, target in enumerate(row["expected"]):
            counts["teacher_states"] += 1
            counts["teacher_CLOSE"] += target == 0
            counts["DC-RF_at_least_three_distinct_tokens"] += p["DC-RF"]["tokens"][index] >= 3
            for arm in MODES:
                top = p[arm]["top"][index]
                counts[f"{arm}_exact_teacher_match"] += top == target
                counts[f"{arm}_CLOSE_recall_matches"] += top == target == 0
                counts[f"{arm}_CLOSE_predictions"] += top == 0
                counts[f"{arm}_disagreement_with_DC-RF"] += top != p["DC-RF"]["top"][index]
    return dict(counts)


def tables(args):
    conf = read(LEARNING)
    expected = {r["id"]: r for r in validation_cohort(args.scope, conf, reserve=args.reserve)}
    protocol, foundation = read(PROTOCOL), read(FOUNDATION)
    instances = {key: restore(row, protocol, foundation) for key, row in expected.items()}
    eligible = {r["id"] for r in cohort("training", args.scope, conf)}
    by_id = defaultdict(dict)
    probes = []
    checked = Counter()
    audited_prefixes = Counter()
    for shard in sorted(args.root.glob(f"{args.prefix}*")):
        if not shard.name.removeprefix(args.prefix).isdigit():
            continue
        if not (shard/"complete").is_file():
            raise ValueError(f"Incomplete evaluation shard: {shard}")
        probes.extend(rows(shard/"actions.jsonl"))
        for r in rows(shard/"outcomes.jsonl"):
            key = r["method"], r["seed"], r.get("width")
            if key in by_id[r["id"]] or expected[r["id"]]["sha256"] != r["sha256"]:
                raise ValueError((r["id"], key, "Duplicate row or incorrect instance"))
            if r["result"] is not None:
                result = r["result"]
                plan = [[Stop(**stop) for stop in route] for route in result["routes"]]
                value = validate_solution(instances[r["id"]], plan)
                for component in ("objective_h", "travel_h", "service_h", "charge_h", "wait_h"):
                    if abs(getattr(value, component)-result[component]) > TIME_TOL_H:
                        raise ValueError((r["id"], key, component, "Invalid objective decomposition"))
                if len(plan) != result["vehicles"] or r["status"] != "FEASIBLE":
                    raise ValueError((r["id"], key, "Invalid terminal classification"))
                if r["method"] != "Classical" and not 0 <= r["first_feasible_s"] <= r["budget_s"]:
                    raise ValueError((r["id"], key, "Incumbent found outside deadline"))
                if args.audit_bound:
                    env, trajectory = replay(instances[r["id"]], result["orders"])
                    for state, _, _ in trajectory:
                        if not env.deadline_load_allows_completion(state):
                            raise ValueError((r["id"], key, "Bound rejected a known complete route prefix"))
                    audited_prefixes[r["method"]] += len(trajectory)
                checked[r["method"]] += 1
            by_id[r["id"]][key] = r
    if set(by_id) != set(expected):
        raise ValueError("Missing validation instances")
    pops = {"all": list(expected), "primary": [key for key, r in expected.items() if r["primary"]]}
    probes_by_size = conf["checkpoint"]["validation_probe_per_size"]
    selected = set() if args.reserve else {key for size in {r["size"] for r in expected.values()}
                                           for key in [key for key, r in expected.items() if r["size"] == size][:probes_by_size]}
    pops["outside_checkpoint_probe"] = [key for key in expected if key not in selected]
    pops["primary_outside_checkpoint_probe"] = [key for key in pops["primary"] if key not in selected]
    for dimension in ("size", "energy", "windows", "fleet"):
        for value in sorted({r[dimension] for r in expected.values()}):
            pops[f"{dimension}_{value}"] = [key for key, r in expected.items() if r[dimension] == value]
    strata = []
    for name, cases in pops.items():
        for width in conf["decoding"]["widths"]:
            for reference in ("N-S", "N-E", "Classical"):
                outcome = compare(by_id, cases, "DC-RF", reference, width, conf)
                strata.append(dict(population=name, width=width, reference=reference, **outcome))
                if name in ("primary", "all"):
                    for seed in conf["seeds"]:
                        outcome = compare(by_id, cases, "DC-RF", reference, width, conf, [seed])
                        strata.append(dict(population=name, width=width, reference=reference, seed=seed, **outcome))
    summary = []
    for name, cases in pops.items():
        for mode in (*MODES, "Classical"):
            for width in conf["decoding"]["widths"] if mode != "Classical" else (None,):
                data = [row for key in cases for (method, _, w), row in by_id[key].items() if (method, w) == (mode, width)]
                good = [r for r in data if r["result"] is not None]
                failures = Counter(r["reason"] for r in data if r["result"] is None)
                summary.append(dict(population=name, method=mode, width=width, cases=len(cases), observations=len(data),
                                    covers=len(good), wall_s=median(r["wall_s"] for r in data),
                                    first_feasible_s=median(r["first_feasible_s"] for r in good) if good else None,
                                    mean_common_h=mean(r["result"]["objective_h"] for r in good) if good else None,
                                    median_failed_served=median(r.get("best_cover", 0)/r["size"] for r in data if r["result"] is None) if failures else None,
                                    failures=dict(failures)))
    args.output.mkdir(parents=True, exist_ok=False)
    for filename, table in [("paired.csv", strata), ("coverage_runtime.csv", summary)]:
        with new(args.output, filename) as f:
            writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for record in table for k in record)))
            writer.writeheader()
            writer.writerows(table)
    with new(args.output, "analysis.jsonl") as f:
        result = dict(action_diagnostics=action_summary(probes), label_diagnostics=labels(args.root, eligible),
                      independently_revalidated=dict(checked), paired=strata, methods=summary)
        if args.audit_bound:
            result["audited_accepted_plan_prefixes"] = dict(audited_prefixes)
        write(f, result)


def main():
    args = ArgumentParser(description=__doc__)
    args.add_argument("--scope", choices=("gpu", "cpu"), required=True)
    args.add_argument("--root", type=Path, required=True)
    args.add_argument("--prefix", default="comparison_")
    args.add_argument("--reserve", action="store_true")
    args.add_argument("--audit-bound", action="store_true")
    args.add_argument("--output", type=Path, required=True)
    tables(args.parse_args())


if __name__ == "__main__":
    main()
