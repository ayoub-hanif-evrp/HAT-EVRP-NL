"""Render the validated charging-dependent continuation fixture as a vector figure."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rf_nco.frontier import FrontierEngine
from tests.test_frontier import valuable_extension


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    i = valuable_extension()
    engine = FrontierEngine(i)
    frontier = engine.extend(engine.initial_frontier(), 1).frontier
    early = (frontier.minimum_time(0.0), frontier.witness(0.0)[1])
    required = i.energy_kwh[1][2] + i.energy_kwh[2][4]
    late = (frontier.minimum_time(required), frontier.witness(required)[1])

    fig, ax = plt.subplots(figsize=(5.5, 3.3), layout="constrained")
    for piece in frontier.pieces:
        points = [(frontier.minimum_time(q), frontier.witness(q)[1]) for q in (piece.lo, piece.hi)]
        ax.plot(*zip(*points), color="#184f75", linewidth=2.3)
    ax.axhline(required, color="#687984", linewidth=1.1, linestyle=(0, (4, 4)))
    ax.scatter(*early, s=41, color="#184f75", zorder=3)
    ax.scatter(*late, s=44, color="#a84f20", zorder=3)
    ax.annotate("Earliest state", xy=early, xytext=(0.55, 3.65), fontsize=9,
                arrowprops=dict(arrowstyle="-", color="#8194a2"), va="center")
    ax.annotate("8 kWh to visit B\nand reach a station", xy=late, xytext=(0.51, 8.5), fontsize=9,
                arrowprops=dict(arrowstyle="-", color="#8194a2"), va="center")
    ax.set(xlabel="Elapsed time after customer A (h)", ylabel="Attained battery charge (kWh)",
           xlim=(0.35, 0.9), ylim=(3.3, 9.05), xticks=(0.4, 0.5, 0.6, 0.7, 0.8), yticks=(4, 5, 6, 7, 8, 9))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.20, linewidth=0.6)
    ax.set_axisbelow(True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    options = {"CreationDate": None, "ModDate": None} if args.output.suffix == ".pdf" else None
    fig.savefig(args.output, metadata=options)


if __name__ == "__main__":
    main()
