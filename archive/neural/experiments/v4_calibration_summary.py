"""Assemble the transparent design-only difficulty report and figure."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

from experiments.v4_stage1 import ROOT, rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/v4/stage1")
    args = parser.parse_args()
    path = args.output
    journals = sorted(path.glob("calibration_*/runs.jsonl"))
    records = sorted((r for p in journals for r in rows(p)), key=lambda r:r["id"])
    if len(records) != 144 or len({r["id"] for r in records}) != 144:
        raise ValueError("Calibration audit is incomplete or duplicated")
    tabular = sorted(set().union(*(r.keys() for r in records))-{"routes", "reason"})
    with (path/"exposure.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, tabular, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    buckets = defaultdict(list)
    for row in records:
        buckets[row["energy"]].append(row)
        if row["energy"] == "high" and row["windows"] == row["fleet"] == "tight":
            buckets["primary"].append(row)
    report = {}
    measured = ("charged_route_fraction", "charge_share_objective", "station_visits", "energy_added_over_initial",
                "taper_charge_share", "vehicles_per_K", "payload_utilization", "workday_utilization", "wait_h",
                "window_slack_mean_h", "customers_per_route", "unlimited_battery_route_duration_gain_h")
    for label, group in buckets.items():
        solved = [r for r in group if r["cover"]]
        means = {key:mean(r[key] for r in solved if r[key] is not None) for key in measured}
        counts = {key:sum(r[key] for r in solved) for key in ("direct_route_battery_conflict", "sampled_prefixes",
                                                             "soc_tradeoff_prefixes", "window_trial_recoveries")}
        report[label] = {"cases":len(group), "statuses":Counter(r["status"] for r in group), "means_on_cover":means, **counts}
    with (path/"exposure_summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report,stream,indent=2)
        stream.write("\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ("No-charge", "Ordinary", "High", "Primary")
    keys = ("no_charge", "ordinary", "high", "primary")
    fig, ax = plt.subplots(1, 2, figsize=(8.2, 3.1), layout="constrained")
    for panel, metric, title in zip(ax, ("charged_route_fraction", "charge_share_objective"),
                                     ("Routes with charging (%)", "Charging share of objective (%)"), strict=True):
        values = [100*report[key]["means_on_cover"][metric] for key in keys]
        bars = panel.bar(labels, values, color=("#8ba3aa", "#4f8f9c", "#1d5875", "#a44a27"), width=.58)
        panel.bar_label(bars, fmt="%.1f", padding=3, fontsize=8)
        panel.set(ylabel=title, ylim=(0, max(values)*1.22))
        panel.spines[["right", "top"]].set_visible(False)
        panel.tick_params(axis="x", labelsize=8)
    fig.savefig(path/"exposure.pdf", metadata={"CreationDate":None, "ModDate":None})


if __name__ == "__main__":
    main()
