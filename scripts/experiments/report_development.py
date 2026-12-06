"""Regenerate the development report tables or run a checked B4 example."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from math import fsum, isclose
from pathlib import Path
from statistics import median

from scripts.experiments.run_stage2 import write_record
from scripts.experiments.stage3_data import ROOT, SETTINGS, development_cases, read, rows, sha


METHODS = ("B2", "B3", "B4", "B5", "B4_ILS", "B3_adapt", "B4_adapt",
           "B6", "L1", "L2", "L1_geometry", "L1_no_bounds", "B6_adapt")


def write_csv(path, table):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def solution_at_target(record, limit):
    if record["validated"]:
        for event in record["trace"]:
            if event["wall_s"] <= limit and event["full_h"] <= record["target_h"] + 1e-8:
                return event["wall_s"], event["calls"]
    return limit, None


def compare(measurements, baseline):
    paired = [(measurement, baseline[key[:3]]) for key, measurement in measurements.items()]
    hits = [(a[1], b[1]) for a, b in paired if a[1] is not None and b[1] is not None]
    calls = sum(b for _, b in hits)
    time = fsum(b[0] for _, b in paired)
    return dict(pairs=len(paired), target_hits=sum(a[1] is not None for a, _ in paired),
                control_hits=sum(b[1] is not None for _, b in paired), common_successes=len(hits),
                restricted_time_saving=1 - fsum(a[0] for a, _ in paired) / time if time else None,
                call_saving=1 - sum(a for a, _ in hits) / calls if calls else None)


def plot_primary(path, table):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    display = [r for r in table if r["method"] not in ("L1_geometry", "L1_no_bounds")]
    names = [r["method"].replace("_", " ") for r in display]
    color = ["#156973" if r["method"] in ("B2", "B3", "B4") else
             "#956132" if r["method"] in ("B6", "L1", "L2", "B6_adapt") else "#66808c"
             for r in display]
    fig, (coverage, time) = plt.subplots(1, 2, sharey=True, figsize=(9, 4.7),
                                        layout="constrained")
    coverage.barh(names, [100 * r["target_hits"] / r["runs"] for r in display], color=color)
    time.barh(names, [r["mean_restricted_time_s"] for r in display], color=color)
    coverage.set_xlim(0, 104)
    time.set_xlim(0, 6.25)
    coverage.invert_yaxis()
    coverage.set_xlabel("Target attainment (%)")
    time.set_xlabel("Mean restricted time to target (s)")
    for i, row in enumerate(display):
        coverage.text(100 * row["target_hits"] / row["runs"] + 1, i,
                      f'{row["target_hits"]}/{row["runs"]}', va="center", fontsize=8)
        time.text(row["mean_restricted_time_s"] + 0.08, i,
                  f'{row["mean_restricted_time_s"]:.2f}', va="center", fontsize=8)
    for ax in (coverage, time):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
    fig.suptitle("High-charging development cases with 80 customers")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def report(output):
    stage2 = ROOT / "results/v2/stage2"
    stage3 = ROOT / "results/v2/stage3"
    frozen = read(ROOT / "configs/v2/protocol_dev.yaml")
    limit = frozen["stage3_decision"]["primary_window_s"]
    gate = read(stage3 / "final_gate.json")
    sources = [stage2 / "bounds/summary.json", stage2 / "independent_audit.json",
               stage2 / "pilot/runs.jsonl", stage3 / "final_gate.json", stage3 / "targets/targets.json",
               stage3 / "independent_audit.json", ROOT / "configs/v2/protocol_dev.yaml"]
    primary = defaultdict(dict)
    statuses = Counter()
    matrix_summary = []
    for phase in ("matrix", "correction"):
        directory = stage3 / phase
        journal = directory / "runs.jsonl"
        sources.extend([journal, directory / "manifest.json", directory / "matrix_summary.json"])
        manifest = read(directory / "manifest.json")
        summary = read(directory / "matrix_summary.json")
        plan = {tuple(cell) for cell in manifest["planned"]}
        encountered = set()
        counts = Counter()
        for row in rows(journal):
            key = tuple(row["key"])
            if key not in plan or key in encountered:
                raise ValueError(f"Unexpected run key: {key}")
            encountered.add(key)
            counts[row["status"]] += 1
            if row["size"] == 80 and row["regime"] == "high" and key[1] == "wall":
                primary[key[3]][key] = solution_at_target(row, limit)
        if encountered != plan or dict(counts) != summary["counts"] or sha(journal) != summary["sha256"]:
            raise ValueError(f"Matrix reconciliation failed: {phase}")
        matrix_summary.append(dict(phase=phase, completed=len(encountered), **dict(counts)))
        statuses.update(counts)
    primary_table = [
        dict(method=method, runs=len(primary[method]), target_hits=sum(c is not None for _, c in primary[method].values()),
             mean_restricted_time_s=fsum(t for t, _ in primary[method].values()) / len(primary[method]))
        for method in METHODS
    ]
    paired = []
    for treatment, comparisons in gate["comparisons"].items():
        for control, record in comparisons.items():
            baseline = {key[:3]: value for key, value in primary[control].items()}
            effect = compare(primary[treatment], baseline)
            for metric, observed in effect.items():
                expected = record[metric]
                if observed != expected and (observed is None or expected is None
                                             or not isclose(observed, expected, abs_tol=1e-12)):
                    raise ValueError(f"Paired reconciliation failed: {treatment}/{control} {metric}")
            for name in ("time", "calls"):
                interval = record[f"{name}_ci95"] or (None, None)
                effect[f"{name}_ci95_lower"], effect[f"{name}_ci95_upper"] = interval
            paired.append(dict(treatment=treatment, comparator=control, **effect,
                               ordinary_median_loss=record["ordinary_median_loss"],
                               ordinary_feasibility_delta=record["ordinary_feasibility_delta"],
                               passed=record["passed"]))
    if dict(statuses) != gate["statuses"]:
        raise ValueError("Gate matrix status totals disagree")
    one_step = read(stage2 / "independent_audit.json")["one_step_reference"]
    screens = [dict(instance=r["case"], same_best_neighbor=r["same_best_neighbor"],
                    b1_calls=r["B1"]["calls"], b2_calls=r["B2"]["calls"],
                    generated_moves=r["B1"]["generated_moves"]) for r in one_step]
    pilot = defaultdict(list)
    for row in rows(stage2 / "pilot/runs.jsonl"):
        if row["regime"] == "high" and row["size"] == 80 and row["budget"] == "wall":
            pilot[row["method"]].append(row)
    pilot_table = [dict(method=name, runs=len(group),
                        median_full_h=median(r["full_h"] for r in group),
                        median_expensive_solves=median(r["oracle_solver_executions"] for r in group),
                        pooled_solver_share=fsum(r["times"]["solver"] for r in group)
                        / fsum(r["wall_s"] for r in group)) for name, group in sorted(pilot.items())]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "primary_methods.csv", primary_table)
    write_csv(output / "paired_effects.csv", paired)
    write_csv(output / "screening_replay.csv", screens)
    write_csv(output / "pilot_high80.csv", pilot_table)
    plot_primary(output / "primary_target.png", primary_table)
    write_record(output / "summary.json", dict(
        evidence_anchor="hat-evrp-nl-v2-stage-03-archive", gate_passed=gate["passed"], matrices=matrix_summary,
        screening_scans=len(screens), identical_best=sum(r["same_best_neighbor"] for r in screens),
        b1_expensive_solves=sum(r["b1_calls"] for r in screens), b2_expensive_solves=sum(r["b2_calls"] for r in screens),
        source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sources if stage3 in p.parents},
        lf_text_source_sha256={p.relative_to(ROOT).as_posix():
                               sha256(p.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                               for p in sources if stage3 not in p.parents},
        artifact_sha256={name: sha(output / name) for name in
                         ("primary_methods.csv", "paired_effects.csv", "screening_replay.csv",
                          "pilot_high80.csv", "primary_target.png")},
    ))


def example(output):
    from charging import FixedRouteOracle, check_solution, decompose_solution
    from evrp_v2.classical import METHODS, Search

    settings = read(SETTINGS)
    protocol = read(ROOT / settings["frozen_gate"])
    case, instance, descriptor = next(item for item in development_cases(settings, protocol, "validation")
                                      if item[0].size == 20 and item[0].regime == "high")
    search = Search(instance, METHODS["B4"], seed=case.seed, policy=protocol["pilot"],
                    wall_limit=5.0, execution_limit=500)
    state = search.run()
    if search.status != "FEASIBLE":
        raise ValueError(f"Example search failed: {search.reason}")
    cold = FixedRouteOracle(instance)
    plans = [cold.solve(route) for route in state.routes]
    valid, reason = check_solution(instance, plans)
    if not valid or not isclose(fsum(p.duration_hours for p in plans), state.objective_h, abs_tol=1e-8):
        raise ValueError(f"Independent solution check failed: {reason}")
    result = dict(instance=case.key, instance_sha256=descriptor["instance_sha256"], method="B4",
                  status="FEASIBLE", validated=True, decomposition=decompose_solution(instance, plans),
                  customer_orders=state.routes, concrete_routes=[p.stops for p in plans],
                  oracle=search.oracle.stats())
    output.parent.mkdir(parents=True, exist_ok=True)
    write_record(output, result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--output", type=Path, help="directory for regenerated study tables")
    group.add_argument("--example", type=Path, help="path for a checked small routing solution")
    args = parser.parse_args()
    if args.output:
        report(args.output)
    else:
        example(args.example)
