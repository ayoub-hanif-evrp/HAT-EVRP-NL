"""Independently reproduce the development outcome and its comparison table."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from experiments.build_data_v3 import ROOT, open_output, read
from experiments.stage1_audit import records


def evaluate(root, output):
    stage2 = root / "results/v3/stage2"
    rules = read(root / "configs/v3/stage2_diagnostic.json")["headroom"]
    cases = tuple(records(stage2 / "correction_inputs/synthetic.jsonl"))
    inputs = {r["instance_id"]: r["instance_sha256"] for r in cases}
    if any(case["locked"] or case["split"] != "frontier_diagnostic" for case in cases):
        raise ValueError("Incorrect confirmation access")
    groups = defaultdict(list)
    raw = sorted(stage2.glob("diagnostic_corrected_*/diagnostic.jsonl"))
    seen = set()
    totals = Counter()
    for path in raw:
        for row in records(path):
            case = row["instance_id"]
            if case in seen or row["instance_sha256"] != inputs[case]:
                raise ValueError(f"Incorrect diagnostic row: {case}")
            seen.add(case)
            groups[(row["size"], row["regime"])].append(row)
            for method in ("S", "E", "F"):
                totals[method] += row["methods"][method]["covered"]
            for state in row["states"]:
                if set(state["chosen"]) != {"S", "E", "F"} or any(
                    str(action) not in state["completion"] for action in state["chosen"].values()
                ):
                    raise ValueError(f"A control used a different candidate universe: {case}")
    if len(seen) != 160 or seen != inputs.keys() or len(groups[(80, "high")]) != 32:
        raise ValueError("Incomplete corrected diagnostic")
    stats = read(stage2 / "diagnostic_final_gate/gate.json")
    merged = []
    for (size, regime), rows in sorted(groups.items()):
        for method in ("S", "E"):
            values = [(row["methods"][method]["objective_h"], row["methods"]["F"]["objective_h"]) for row in rows]
            difference = mean((left-right)/left for left, right in values)
            material = sum(mean((state["regrets_h"][method]-state["regrets_h"]["F"])
                                / row["teacher"]["objective_h"] for state in row["states"]) >=
                           rules["min_relative_reference_regret_reduction"] for row in rows if row["states"])
            original = stats["cells"][f"{size}-{regime}"]["comparisons"][method]
            if abs(difference - original["mean_relative_objective_saving"]) > 1e-12:
                raise ValueError("Independent objective aggregate disagrees")
            if abs(material/len(rows)-original["material_regret_instance_fraction"]) > 1e-12:
                raise ValueError("Independent regret incidence disagrees")
            merged.append(dict(size=size, regime=regime, cases=len(rows), control=method,
                               control_mean_h=mean(left for left, _ in values), frontier_mean_h=mean(right for _, right in values),
                               relative_saving=difference, ci_low=original["relative_95_ci"][0],
                               ci_high=original["relative_95_ci"][1], material_regret_count=material))
    primary = min((entry for entry in merged if entry["size"] == 80 and entry["regime"] == "high"),
                  key=lambda entry: entry["control_mean_h"])
    if (stats["gate_G2"] != "NO_GO" or primary["relative_saving"] >= rules["min_mean_paired_objective_saving"]
            or stats["primary_regret"]["material_regret_instance_fraction"] >= rules["min_independent_instance_fraction"]):
        raise ValueError("Negative closeout does not match the headroom gate")
    if any(total != len(cases) for total in totals.values()):
        raise ValueError("Feasibility coverage changed")
    with open_output(output, "diagnostic_table.csv") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(merged[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(merged)
    result = dict(independent_cases=len(seen), coverage=totals, primary=primary, gate="NO_GO",
                  source_sha256={str(path.relative_to(root).as_posix()):sha256(path.read_bytes()).hexdigest() for path in raw},
                  diagnostic_gate_sha256=sha256((stage2 / "diagnostic_final_gate/gate.json").read_bytes()).hexdigest())
    with open_output(output, "independent_audit.json") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return merged


def figure(table, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"S": "#184f75", "E": "#a84f20"}
    labels = ("no_charge", "low", "high")
    labels_pretty = ("No charging required", "Low charging exposure", "High charging exposure")
    fig, panels = plt.subplots(1, 3, figsize=(8.4, 3.25), sharex=True, sharey=True, layout="constrained")
    for ax, regime, title in zip(panels, labels, labels_pretty):
        for row in (entry for entry in table if entry["regime"] == regime):
            position = {20: 2, 40: 1, 80: 0}[row["size"]] + (0.10 if row["control"] == "S" else -0.10)
            x = 100*row["relative_saving"]
            ax.errorbar(x, position, xerr=[[x-100*row["ci_low"]], [100*row["ci_high"]-x]], fmt="o", markersize=4,
                        color=colors[row["control"]], linewidth=1.15, capsize=2.3)
        ax.axvline(0, color="#8998a0", linewidth=0.8)
        ax.set_title(title, fontsize=9, loc="left", pad=9)
        ax.set(ylim=(-0.45, 2.45), yticks=(0, 1, 2), yticklabels=("80", "40", "20"))
        ax.spines[["top", "right"]].set_visible(False)
    panels[0].set_ylabel("Customers per instance")
    panels[2].vlines(1, -0.45, 0.40, color="#687984", linewidth=0.8, linestyle=(0, (4, 4)))
    for name, color in colors.items():
        panels[1].plot([], [], "o", color=color, label=f"Scalar {name}", markersize=4)
    panels[1].legend(loc="upper right", fontsize=8, frameon=False)
    fig.supxlabel("Paired mean objective saving by the frontier rule (%)")
    fig.savefig(output / "paired_frontier_effect.pdf", metadata={"CreationDate": None, "ModDate": None})


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--figure", action="store_true")
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    table = evaluate(ROOT, args.output)
    if args.figure:
        figure(table, args.output)
    print("Independent audit reproduced 160 cases and the Stage 2 no-go.")


if __name__ == "__main__":
    main()
