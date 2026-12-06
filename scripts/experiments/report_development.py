"""Regenerate the development report tables or run a checked B4 example."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
from statistics import median

from scripts.experiments.development_audit import read_frozen_targets, read_matrix, reconstruct_gate, solution_at_target
from scripts.experiments.stage3_data import ROOT, SETTINGS, development_cases, read, rows, sha


METHODS = ("B2", "B3", "B4", "B5", "B4_ILS", "B3_adapt", "B4_adapt",
           "B6", "L1", "L2", "L1_geometry", "L1_no_bounds", "B6_adapt")
ARTIFACTS = ("primary_methods.csv", "paired_effects.csv", "screening_replay.csv",
             "pilot_high80.csv", "primary_target.png", "budget_strata.csv",
             "primary_attainment_curve.csv", "primary_attainment_curve.png")


def write_csv(path, table):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=table[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


def budget_strata(records):
    groups = defaultdict(list)
    for row in records:
        groups[row["key"][3], row["size"], row["regime"], row["key"][1]].append(row)
    table = []
    for (method, size, regime, budget), group in sorted(groups.items()):
        measured = [row for row in group if row["status"] != "NOT_RUN"]
        feasible = [row["full_h"] for row in measured if row["validated"]]
        limits = {(row["deadline_s"], row["execution_cap"]) for row in measured}
        if len(limits) > 1:
            raise ValueError(f"Variable budgets in stratum: {method}, {size}, {regime}, {budget}")
        deadline, cap = next(iter(limits), (None, None))
        table.append(dict(
            method=method, size=size, regime=regime, budget=budget, planned_runs=len(group),
            measured_runs=len(measured), feasible=len(feasible), deadline_s=deadline, execution_cap=cap,
            target_hits=sum(solution_at_target(row, deadline)[1] is not None for row in measured),
            cap_reached=sum(cap is not None and row["oracle_solver_executions"] == cap for row in measured),
            median_calls=median(row["oracle_solver_executions"] for row in measured) if measured else None,
            median_wall_s=median(row["wall_s"] for row in measured) if measured else None,
            median_full_h=median(feasible) if feasible else None,
        ))
    return table


def attainment_curve(primary, limit):
    table = []
    for method in ("B2", "B4", "B5", "B4_adapt", "L2", "B6_adapt"):
        data = primary[method].values()
        hits = Counter(t for t, calls in data if calls is not None)
        attained = 0
        for cutoff in sorted({0, limit, *hits}):
            attained += hits[cutoff]
            table.append(dict(method=method, elapsed_s=cutoff, attained=attained, runs=len(data)))
    return table


def plot_attainment(path, curve, limit):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
    styles = {"B2": "--", "B5": ":", "L2": "--"}
    for method in dict.fromkeys(row["method"] for row in curve):
        results = [row for row in curve if row["method"] == method]
        ax.step([r["elapsed_s"] for r in results], [100 * r["attained"] / r["runs"] for r in results],
                where="post", linewidth=1.8, linestyle=styles.get(method, "-"), label=method.replace("_", " "))
    ax.set(xlim=(0, limit), ylim=(0, 100), xlabel="Wall-clock cutoff (s)", ylabel="Target attainment (%)")
    ax.set_title("Target attainment over time, high charging with 80 customers")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right", ncols=2)
    fig.savefig(path, dpi=180)
    plt.close(fig)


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
    for name in (*ARTIFACTS, "summary.json"):
        if (output / name).exists() or (output / name).is_symlink():
            raise FileExistsError(f"Choose a fresh report directory. Already exists: {output / name}")
    stage2 = ROOT / "results/v2/stage2"
    stage3 = ROOT / "results/v2/stage3"
    frozen = read(ROOT / "configs/v2/protocol_dev.yaml")
    settings = read(SETTINGS)
    limit = frozen["stage3_decision"]["primary_window_s"]
    targets, target_hash = read_frozen_targets(stage3 / "targets", settings)
    sources = [stage2 / "bounds/summary.json", stage2 / "independent_audit.json",
               stage2 / "pilot/runs.jsonl", stage3 / "initial_gate.json", stage3 / "final_gate.json",
               stage3 / "targets/targets.json", stage3 / "targets/target_runs.jsonl",
               stage3 / "targets/target_manifest.json", ROOT / "configs/v2/protocol_dev.yaml", SETTINGS]
    primary = defaultdict(dict)
    measured = {}
    matrix_summary = []
    gate_summary = {}
    for phase in ("matrix", "correction"):
        directory = stage3 / phase
        sources.extend(directory / name for name in ("runs.jsonl", "manifest.json", "matrix_summary.json"))
        correction = phase == "correction"
        collected, counts = read_matrix(directory, targets, target_hash, correction)
        if measured.keys() & collected.keys():
            raise ValueError("Run keys overlap across phases")
        measured.update(collected)
        for key, row in collected.items():
            if row["size"] == 80 and row["regime"] == "high" and key[1] == "wall":
                primary[key[3]][key] = solution_at_target(row, limit)
        matrix_summary.append(dict(phase=phase, completed=len(collected), **dict(counts)))
        archived = read(stage3 / ("final_gate.json" if correction else "initial_gate.json"))
        paired, outcome = reconstruct_gate(primary, measured, settings, archived, correction)
        gate_summary[phase] = dict(passed=outcome, comparisons_rechecked=len(paired))
    primary_table = [
        dict(method=method, runs=len(primary[method]), target_hits=sum(c is not None for _, c in primary[method].values()),
             mean_restricted_time_s=fsum(t for t, _ in primary[method].values()) / len(primary[method]))
        for method in METHODS
    ]
    for effect in paired:
        for name in ("time", "calls"):
            interval = effect.pop(f"{name}_ci95") or (None, None)
            effect[f"{name}_ci95_lower"], effect[f"{name}_ci95_upper"] = interval
    one_step = read(stage2 / "independent_audit.json")["one_step_reference"]
    screens = []
    for row in one_step:
        b1, b2 = row["B1"], row["B2"]
        same = isclose(b1["full_h"], b2["full_h"], rel_tol=0, abs_tol=1e-7)
        if {b1["status"], b2["status"]} != {"EXHAUSTED"} or same != row["same_best_neighbor"]:
            raise ValueError(f"One-step replay disagrees: {row['case']}")
        screens.append(dict(instance=row["case"], initial_h=row["initial_h"], b1_full_h=b1["full_h"],
                            b2_full_h=b2["full_h"], same_final_objective=same,
                            improved=b1["full_h"] < row["initial_h"] - 1e-8, b1_calls=b1["calls"],
                            b2_calls=b2["calls"], generated_moves=b1["generated_moves"]))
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
    write_csv(output / "budget_strata.csv", budget_strata(measured.values()))
    curve = attainment_curve(primary, limit)
    write_csv(output / "primary_attainment_curve.csv", curve)
    plot_primary(output / "primary_target.png", primary_table)
    plot_attainment(output / "primary_attainment_curve.png", curve, limit)
    summary = dict(
        evidence_anchor="hat-evrp-nl-v2-stage-03-archive", gate_passed=outcome, matrices=matrix_summary,
        gate_reconstruction=gate_summary, verified_target_instances=len(targets),
        screening_scans=len(screens), matching_one_step_objectives=sum(r["same_final_objective"] for r in screens),
        improving_scans=sum(r["improved"] for r in screens),
        execution_cap_runs=sum(r["execution_cap"] is not None for r in measured.values() if "execution_cap" in r),
        execution_caps_reached=sum(r.get("execution_cap") is not None and
                                   r["oracle_solver_executions"] == r["execution_cap"] for r in measured.values()),
        b1_expensive_solves=sum(r["b1_calls"] for r in screens), b2_expensive_solves=sum(r["b2_calls"] for r in screens),
        source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sources if stage3 in p.parents},
        lf_text_source_sha256={p.relative_to(ROOT).as_posix():
                               sha256(p.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
                               for p in sources if stage3 not in p.parents},
        artifact_sha256={name: sha(output / name) for name in ARTIFACTS},
    )
    with (output / "summary.json").open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(summary, stream, indent=2, allow_nan=False)
        stream.write("\n")


def example(output):
    from charging import FixedRouteOracle, check_solution, decompose_solution
    from evrp_v2.classical import METHODS, Search

    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a fresh example path: {output}")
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
    if not valid or not isclose(fsum(p.duration_hours for p in plans), state.objective_h, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"Independent solution check failed: {reason}")
    result = dict(instance=case.key, instance_sha256=descriptor["instance_sha256"], method="B4",
                  status="FEASIBLE", validated=True, decomposition=decompose_solution(instance, plans),
                  customer_orders=state.routes, concrete_routes=[p.stops for p in plans],
                  oracle=search.oracle.stats())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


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
