"""Aggregate the frozen Stage 2 diagnostic and evaluate gate G2."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median, quantiles

from experiments.build_data_v3 import ROOT, open_output, read
from experiments.stage1_audit import records
from experiments.stage2_diagnostic import PROTOCOL, summarize


def quantile95(values):
    return quantiles(values, n=20, method="inclusive")[-1]


def gate(rows, policy, profile):
    diagnostic = summarize(rows, policy)
    primary = [row for row in rows if row["size"] == 80 and row["regime"] == "high"]
    if len(primary) != 32:
        raise ValueError("The preregistered high-exposure primary cohort must contain 32 instances")
    strongest_obj = min(("S", "E"), key=lambda model: mean(r["methods"][model]["objective_h"] for r in primary))
    strongest_regret = min(("S", "E"), key=lambda model: mean(
        mean(s["regrets_h"][model] for s in r["states"]) / r["teacher"]["objective_h"] if r["states"] else 0.0
        for r in primary))
    objective = diagnostic["cells"]["80-high"]["comparisons"][strongest_obj]
    regret = diagnostic["cells"]["80-high"]["comparisons"][strongest_regret]
    rule = policy["headroom"]
    budgets = policy["engine_budgets"]
    covered = all(diagnostic["coverage"]["F"] >= diagnostic["coverage"][m] for m in ("S", "E"))
    n80_wall = [row["methods"]["F"]["wall_s"] for row in rows if row["size"] == 80]
    fallback = Counter()
    all_results = Counter()
    for row in rows:
        for model, method in row["methods"].items():
            fallback[model] += method["deadline_fallback_customers"]
            all_results.update(method["statuses"])
    observed = dict(n80_median_s=median(n80_wall), n80_p95_s=quantile95(n80_wall),
                    peak_gib=profile["traced_peak_bytes"] / 1024**3)
    signal = (objective["mean_relative_objective_saving"] >= rule["min_mean_paired_objective_saving"] or
              regret["material_regret_instance_fraction"] >= rule["min_independent_instance_fraction"])
    no_charge_equivalence = all(abs(pair["mean_relative_objective_saving"]) <= 1e-10
                                for key, row in diagnostic["cells"].items() if key.endswith("no_charge")
                                for pair in row["comparisons"].values())
    pass_engine = all(measure <= budgets[name] for name, measure in observed.items())
    unresolved = any(all_results[status] for status in ("UNKNOWN", "ERROR", "TIMEOUT"))
    return dict(**diagnostic,
                primary_cases=len(primary), strongest_scalar_on_objective=strongest_obj,
                strongest_scalar_on_regret=strongest_regret, primary_objective=objective, primary_regret=regret,
                engineering=observed, engine_pass=pass_engine, frontier_cover_no_loss=covered,
                no_charge_equivalence=no_charge_equivalence, headroom_pass=signal,
                construction_trial_statuses=all_results, fallback_after_deadline_customers=fallback,
                unresolved_construction_actions=unresolved,
                gate_G2="PASS" if signal and covered and pass_engine else "NO_GO",
                note="Effect calculations use full covers. Stage 2 includes exact closure-cost access for frontier prioritization as a computational diagnostic.")


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/synthetic.jsonl")
    cli.add_argument("--profile", type=Path, default=ROOT / "results/v3/stage2/profile/summary.json")
    cli.add_argument("part", type=Path, nargs="+")
    args = cli.parse_args()
    policy = read(PROTOCOL)
    source = tuple(records(args.manifest))
    expected = {row["instance_id"]: row["instance_sha256"] for row in source if row["split"] == policy["data_role"]}
    raw = sorted((row for part in args.part for row in records(part)), key=lambda row: row["instance_id"])
    observed = {row["instance_id"]: row["instance_sha256"] for row in raw}
    if observed != expected or len(raw) != len(observed) or len(raw) != policy["all_cases"]:
        raise ValueError("Diagnostic is incomplete, duplicated, or from a different split")
    result = gate(raw, policy, read(args.profile))
    result["descriptor_manifest_sha256"] = sha256(args.manifest.read_bytes()).hexdigest()
    result["inputs"] = {str(part): sha256(part.read_bytes()).hexdigest() for part in args.part}
    args.output.mkdir(parents=True, exist_ok=False)
    with open_output(args.output, "gate.json") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    fields = ("gate_G2", "headroom_pass", "primary_objective", "primary_regret", "engineering", "engine_pass",
              "no_charge_equivalence", "construction_trial_statuses", "fallback_after_deadline_customers")
    print(json.dumps({key: result[key] for key in fields}, indent=2))


if __name__ == "__main__":
    main()
