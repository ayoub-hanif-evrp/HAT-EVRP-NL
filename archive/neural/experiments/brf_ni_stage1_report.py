"""Validate every complete order and summarize the paired construction experiment."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
import json
from math import fsum
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.brf_ni_stage1 import configuration
from experiments.v4_stage1 import new, rows, write
from rf_nco.charging import Status
from rf_nco.frontier import FrontierEngine
from rf_nco.validate import TIME_TOL_H, validate_solution
from rf_nco.v4_data import restore


def solution(solver, instance, result):
    if result["status"] != "FEASIBLE":
        return None
    paths = [solver.solve(order) for order in result["orders"]]
    if any(plan.status != Status.FEASIBLE for plan in paths):
        raise ValueError((instance.name, "Complete order failed independent repricing"))
    value = validate_solution(instance, [p.stops for p in paths])
    original = result.get("components") or result
    if abs(original["objective_h"]-value.objective_h) > TIME_TOL_H:
        raise ValueError((instance.name, value.objective_h, original["objective_h"]))
    return dict(objective_h=value.objective_h, charge_h=value.charge_h, wait_h=value.wait_h,
                route_count=len(paths), charged_routes=sum(route.charge_h > 1e-8 for route in value.routes),
                orders=result["orders"], stops=[[asdict(stop) for stop in path.stops] for path in paths])


def pair(group, candidate, baseline, count):
    cover_effect = []
    objective = []
    for _, valid, _ in group:
        a, b = valid[candidate], valid[baseline]
        cover_effect.append(int(a is not None)-int(b is not None))
        objective.append((a["objective_h"]/b["objective_h"]-1)*100 if a and b else np.nan)
    if not cover_effect:
        return {}
    rng = np.random.default_rng(850125001)
    idx = rng.integers(len(group), size=(count, len(group)))
    delta = np.asarray(cover_effect)[idx].mean(axis=1)*100
    differences = np.array(objective)
    paired = np.isfinite(differences)
    selected = differences[idx]
    sizes = np.isfinite(selected).sum(axis=1)
    means = np.nansum(selected, axis=1)[sizes > 0]/sizes[sizes > 0]
    return dict(candidate=candidate, baseline=baseline, coverage_gain_pp=mean(cover_effect)*100,
                coverage_ci_pp=np.quantile(delta, [.025, .975]).tolist(), common=int(paired.sum()),
                objective_excess_pct=float(differences[paired].mean()) if paired.any() else None,
                objective_ci_pct=np.quantile(means,[.025,.975]).tolist() if len(means) else None)


def run(root, output):
    config, protocol, foundation = configuration()
    filelist = sorted(root.glob("compare_[0-9]/outcomes.jsonl"))
    original = [r for file in filelist for r in rows(file)]
    if sorted(r["descriptor"]["index"] for r in original) != list(range(config["development"]["count"])):
        raise ValueError("Missing or duplicate registrations")
    results = []
    with new(output, "validated_solutions.jsonl") as journal:
        for row in original:
            case = row["descriptor"]
            if row["status"] == "UNWITNESSED":
                continue
            i = restore(case, protocol, foundation)
            solver = FrontierEngine(i)
            valid = {name: solution(solver, i, result) for name, result in row["methods"].items()}
            write(journal, dict(id=i.name, models=valid))
            results.append((case, valid, row["methods"]))
    subsets = {"all": results, "primary": [r for r in results if r[0]["primary"]]}
    for size in config["development"]["sizes"]:
        subsets[f"primary_{size}"] = [r for r in subsets["primary"] if r[0]["size"] == size]
    subsets.update({level: [r for r in results if r[0]["energy"] == level] for level in ("ordinary", "high", "no_charge")})
    comparisons = [(f"insertion_{rule}", f"{other}_{rule}") for rule in config["decision_rules"]
                   for other in ("append", "route_tails")]
    comparisons += [(f"insertion_{rule}", "v4_classical_search") for rule in config["decision_rules"]]
    details = {}
    for label, group in subsets.items():
        if not group:
            continue
        measures = {}
        for name in sorted(group[0][1]):
            outcomes = [valid[name] for _, valid, _ in group if valid[name] is not None]
            runs = [methods[name] for _, _, methods in group]
            measures[name] = dict(statuses=dict(Counter(run["status"] for run in runs)),
                                  median_wall_s=median(run["wall_s"] for run in runs),
                                  median_exact_calls=median(run.get("effort",{}).get("exact_calls",run.get("evaluations",0)) for run in runs),
                                  mean_objective_h=mean(r["objective_h"] for r in outcomes) if outcomes else None,
                                  charging_share=fsum(r["charge_h"] for r in outcomes)/fsum(r["objective_h"] for r in outcomes) if outcomes else None,
                                  charged_routes=sum(r["charged_routes"] for r in outcomes))
        details[label] = dict(cases=len(group), methods=measures,
                              comparisons=[pair(group,a,b,config["gate"]["bootstrap_replicates"]) for a,b in comparisons])
    historic = [r for p in sorted(root.glob("replay_[0-9]/replays.jsonl")) for r in rows(p)]
    counts = Counter()
    for row in historic:
        counts["cases"] += 1
        counts["forced_teacher_complete"] += row["teacher"]["status"] == "FEASIBLE"
        if row["replay"]["result"] is not None:
            counts["replay_complete"] += 1
            continue
        counts["replay_failed"] += 1
        counts["census_complete"] += row["census"] == "COMPLETE"
        counts["replay_timeout"] += row["replay"]["reason"] == "wall limit"
        counts["rescue_complete"] += row["rescue"] is not None and row["rescue"]["status"] == "FEASIBLE"
        counts["leaf_has_exact_survivor"] += any(s[0] == "FEASIBLE" for s in row["exact_moves"].values())
        for entry in row["placements"]:
            counts["residual_placements_evaluated"] += 1
            for cause in ("capacity_rejected", "deadline_rejected", "return_rejected"):
                counts[cause] += bool(entry[cause])
            counts["append_rejected"] += entry["strict_append"] not in ("FEASIBLE", "TIMEOUT")
            counts["append_rejected_insertable"] += entry["strict_append"] not in ("FEASIBLE", "TIMEOUT") and bool(entry["insertion"])
            counts["all_tails_rejected_insertable"] += not entry["route_tails"] and bool(entry["insertion"])
    with new(output, "summary.json") as f:
        json.dump(dict(cohorts=details, diagnostic=counts, verified_complete=sum(sum(r is not None for r in v.values())
                                                                                  for _, v, _ in results)),f,indent=2)
        f.write("\n")


if __name__ == "__main__":
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--root", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    args = arg.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    run(args.root, args.output)
