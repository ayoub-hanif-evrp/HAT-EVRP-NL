"""Plot reproducible pilot learning curves and independently checked coverage."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.v4_stage1 import rows


MODES = ("N-S", "N-E", "DC-RF", "Classical")
COLORS = ("#607080", "#947446", "#116675", "#964644")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    initial = next(rows(args.root/"initial_analysis/analysis.jsonl"))
    corrected = next(rows(args.root/"corrected_analysis/analysis.jsonl"))
    fig, (learning, coverage) = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    for mode, color in zip(MODES[:3], COLORS):
        for phase, style in (("warm", "-"), ("continuation", "--")):
            logs = [list(rows(args.root/f"{phase}_{mode}_{seed}/training.jsonl")) for seed in range(3)]
            accuracy = np.array([[row["teacher_action_accuracy"] for row in log] for log in logs])*100
            epoch = [r["epoch"] for r in logs[0]]
            learning.fill_between(epoch, accuracy.min(0), accuracy.max(0), color=color, alpha=.12, linewidth=0)
            learning.plot(epoch, accuracy.mean(0), color=color, linestyle=style, label=mode if phase == "warm" else None)
    learning.set(xlabel="Recorded epoch", ylabel="Teacher action match (%)", title="Training trajectories")
    learning.annotate("Continuation", xy=(25, 34), fontsize=8)
    learning.legend(frameon=False, loc="lower right")
    for center, method, color in zip(range(4), MODES, COLORS):
        for offset, audit, tint in ((-.15, initial, .38), (.15, corrected, 1.)):
            row = next(r for r in audit["methods"] if r["population"] == "primary"
                       and r["method"] == method and r["width"] in (4, None))
            ratio = row["covers"]/row["observations"]
            coverage.bar(center+offset, 100*ratio, .28, color=color, alpha=tint)
            coverage.text(center+offset, 100*ratio+1.5, f"{row['covers']}/{row['observations']}",
                          ha="center", va="bottom", fontsize=7)
    coverage.set(xticks=range(4), xticklabels=MODES, ylabel="Validated complete covers (%)",
                 ylim=(0, 105), title="Eight primary validation cases")
    coverage.text(.02, .96, "Left initial · right corrected", transform=coverage.transAxes, fontsize=8, va="top")
    for axis in (learning, coverage):
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="0.9", linewidth=.6)
        axis.set_axisbelow(True)
    fig.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})


if __name__ == "__main__":
    main()
