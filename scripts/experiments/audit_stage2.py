"""Independently reconcile Stage 2 manifests and replay returned customer orders."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from math import fsum, isclose
from pathlib import Path
import re
from statistics import mean, median
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from charging import FixedRouteOracle, check_solution
from evrp_v2.classical import METHODS, OracleFailure, Search
from evrp_v2.instances import cases, materialize


def rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def historical_seeds(archive):
    seeds = set()
    inspected = Counter()

    def add(value):
        if isinstance(value, int) and not isinstance(value, bool):
            seeds.add(value)
        elif isinstance(value, str):
            if re.fullmatch(r"\d+([.]0+)?", value):
                seeds.add(int(value.split(".")[0]))
            seeds.update(int(m) for m in re.findall(r"(?:_s|_seed)(\d+)\b", value))
        elif isinstance(value, list):
            for item in value:
                add(item)

    def walk(value):
        if isinstance(value, dict):
            for key, child in value.items():
                if "seed" in key.lower() or "instance" in key.lower():
                    add(child)
                walk(child)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    search_roots = (archive / "results/raw", ROOT / "results/v2/stage1")
    for folder in search_roots:
        for path in folder.rglob("*"):
            if path.suffix == ".csv":
                with path.open(newline="", encoding="utf-8-sig", errors="replace") as handle:
                    reader = csv.DictReader(handle)
                    relevant = [field for field in (reader.fieldnames or ()) if "seed" in field.lower()
                                or "instance" in field.lower()]
                    if relevant:
                        inspected["csv_with_relevant_fields"] += 1
                        for row in reader:
                            for field in relevant:
                                add(row[field])
            elif path.suffix in (".json", ".jsonl"):
                try:
                    if path.suffix == ".jsonl":
                        walk(rows(path))
                    else:
                        walk(json.loads(path.read_text(encoding="utf-8-sig", errors="replace")))
                    inspected["json_or_jsonl"] += 1
                except (UnicodeError, json.JSONDecodeError):
                    inspected["unparsed"] += 1
    return seeds, inspected


def one_step_reference(config):
    """Exhaust the declared neighborhood on the same nine n=20 initial states."""
    for case in cases(config, "dev_bounds"):
        if case.size != 20:
            continue
        instance, _, _ = materialize(case, config["max_conditioning_attempts"])
        start = Search(instance, METHODS["B2"], seed=case.seed, policy=config["pilot"],
                       wall_limit=60).construct()
        if start is None:
            yield {"case": case.key, "status": "NO_SOLUTION"}
            continue
        methods = {}
        for name in ("B1", "B2"):
            engine = Search(instance, METHODS[name], seed=case.seed, policy=config["pilot"], wall_limit=60)
            try:
                final = engine.improve(start)
                status = "TIMEOUT" if engine.stop() else "EXHAUSTED"
                methods[name] = dict(status=status, full_h=final.objective_h,
                                     calls=engine.oracle.calls, wall_s=perf_counter() - engine.started,
                                     **engine.counters)
            except OracleFailure as error:
                methods[name] = dict(status="ERROR", reason=str(error))
        completed = all(cell["status"] == "EXHAUSTED" for cell in methods.values())
        agrees = completed and isclose(methods["B1"]["full_h"], methods["B2"]["full_h"],
                                       rel_tol=0, abs_tol=1e-7)
        yield dict(case=case.key, status="PASS" if agrees else "UNRESOLVED", initial_h=start.objective_h,
                   same_best_neighbor=agrees, **methods)


def stress_suite(stage, config):
    from scripts.experiments.run_stage2 import run_method

    selected = json.loads((stage / "pilot/selected_b5.json").read_text(encoding="utf-8"))["selected"]
    outcomes = Counter()
    with (stage / "stress_runs.jsonl").open("x", encoding="utf-8") as handle:
        for case in cases(config, "dev_stress"):
            instance, descriptor, _ = materialize(case, config["max_conditioning_attempts"])
            row = run_method(instance, selected, case.seed + 10117, config["pilot"],
                             config["wall_budgets_s"][str(case.size)], None)
            row.update(instance_id=case.key, instance_sha256=descriptor["instance_sha256"],
                       witness_status=descriptor["status"], size=case.size, regime=case.regime)
            outcomes[row["status"]] += 1
            handle.write(json.dumps(row, allow_nan=False) + "\n")
            handle.flush()
    return dict(method=selected, statuses=dict(outcomes), scope="unfiltered stress; outside the gate metric")


def ranking_audit(stage, config, pilot):
    selected = json.loads((stage / "pilot/selected_b5.json").read_text(encoding="utf-8"))
    paired = defaultdict(dict)
    for row in pilot:
        if row["size"] in {40, 80} and row["regime"] == "high" and row["budget"] == "wall":
            if row["method"] in {"B5_charging", "B5_geometry"}:
                paired[row["instance_id"], row["replicate"]][row["method"]] = row
    members = ("B5_geometry", "B5_charging")
    cover = [sum(pair[method]["validated"] for pair in paired.values()) for method in members]
    relative = [pair[members[1]]["full_h"] / pair[members[0]]["full_h"] - 1
                for pair in paired.values() if all(pair[method]["validated"] for method in members)]
    computed = members[0] if cover[0] > cover[1] or (
        cover[0] == cover[1] and relative and mean(relative) > 1e-9
    ) else members[1]
    assert computed == selected["selected"]

    gate_spec = config["headroom_gate"]
    gate = json.loads((stage / "headroom/headroom.json").read_text(encoding="utf-8"))
    by_state = defaultdict(list)
    for row in rows(stage / "headroom/candidate_labels.jsonl"):
        by_state[row["instance"], row["state"]].append(row)
    regrets = defaultdict(list)
    timings = {}
    for row in gate["state_results"]:
        if (row["size"], row["regime"]) != (gate_spec["primary_size"], gate_spec["primary_regime"]):
            continue
        timings[row["instance"]] = row["search_solver_s"], row["search_wall_s"]
        if row["status"] != "EXACT":
            continue
        sequence = sorted(by_state[row["instance"], row["state"]], key=lambda item: item["rank"])
        assert [item["rank"] for item in sequence] == list(range(1, len(sequence) + 1))
        gains = [max(0, item["old_h"] - item["new_h"]) if item["status"] == "FEASIBLE" else 0
                 for item in sequence]
        gains = [gain if gain > 1e-8 else 0 for gain in gains]
        best = max(gains, default=0)
        assert abs(best - row["best_gain_h"]) <= 1e-8
        if best > 0:
            cutoff = gate_spec["primary_cutoff"]
            regrets[row["instance"]].append(1 - max(gains[:cutoff]) / best)
    relative_regret = median(mean(v) for v in regrets.values()) if regrets else None
    share = fsum(v[0] for v in timings.values()) / fsum(v[1] for v in timings.values())
    assert relative_regret == gate["median_relative_regret"]
    assert isclose(share, gate["expensive_solver_share"], abs_tol=1e-12)
    assert len(regrets) == gate["positive_instances"]
    return {"selected_b5": computed, "primary_regret": relative_regret, "solver_share": share,
            "primary_positive_instances": len(regrets)}


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--stage", type=Path, default=ROOT / "results/v2/stage2")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stress", action="store_true", help="also run the selected control on unfiltered cases")
    args = parser.parse_args()
    start = perf_counter()
    config = json.loads((ROOT / "configs/v2/protocol_dev.yaml").read_text(encoding="utf-8"))
    stage = args.stage
    data = rows(stage / "splits/instances.jsonl")
    geo = rows(stage / "geography/geography.jsonl")
    known_seeds, seed_files = historical_seeds(args.archive)
    fresh_seeds = {row["seed"] for row in (*data, *geo)}
    fresh_seeds.update(row["geometry_seed"] for row in rows(stage / "splits/conditioning_attempts.jsonl"))
    overlap = known_seeds & fresh_seeds
    assert not overlap, overlap
    assert len({row["instance_sha256"] for row in (*data, *geo)}) == len(data) + len(geo)
    with (ROOT / "results/v2/stage1/correctness/official_xml_sha256.csv").open(newline="", encoding="utf-8") as handle:
        official = list(csv.DictReader(handle))
    for row in official:
        assert sha256((ROOT / row["path"]).read_bytes()).hexdigest() == row["checkout_sha256"], row["path"]

    pilot_manifest = json.loads((stage / "pilot/manifest.json").read_text(encoding="utf-8"))
    pilot_rows = rows(stage / "pilot/runs.jsonl")
    key_fields = ("instance_id", "budget", "replicate", "method")
    assert Counter(tuple(row[key] for key in key_fields) for row in pilot_rows) == Counter(
        tuple(key) for key in pilot_manifest["planned"])
    assert {row["instance_id"] for row in pilot_rows} == {row["instance_id"] for row in data
                                                         if row["split"] == "dev_pilot"}
    for relative, checksum in pilot_manifest["sources"].items():
        assert sha256((ROOT / relative).read_bytes()).hexdigest() == checksum, relative
    by_case = defaultdict(list)
    for row in pilot_rows:
        by_case[row["instance_id"]].append(row)
    completed = 0
    maximum = 0.0
    initializations = defaultdict(list)
    for case in cases(config, "dev_pilot"):
        instance, entry, _ = materialize(case, config["max_conditioning_attempts"])
        oracle = FixedRouteOracle(instance, fast_path=False)
        for row in by_case[case.key]:
            assert row["instance_sha256"] == entry["instance_sha256"]
            if row["validated"]:
                assert isclose(row["literature_h"] + fsum(instance.service_times), row["full_h"],
                               rel_tol=0, abs_tol=1e-7)
            if row["method"] == "B0":
                continue
            if row["execution_limit"] is not None:
                assert row["oracle_solver_executions"] <= row["execution_limit"]
            assert abs(fsum(row["times"].values()) - row["wall_s"]) <= 1e-7
            assert row["oracle_requests"] == sum(row["oracle_outcomes"].values())
            assert row["oracle_requests"] == (row["oracle_solver_executions"] + row["oracle_cache_hits"]
                                              + row["oracle_cheap_exact_bypasses"])
            trace = row["trace"]
            assert all(a["wall_s"] <= b["wall_s"] and a["full_h"] > b["full_h"] for a, b in zip(trace, trace[1:]))
            if row["validated"]:
                assert trace[-1]["full_h"] == row["full_h"]
                assert trace[-1]["wall_s"] <= row["wall_limit_s"] + 0.0001
                plans = [oracle.solve(tuple(route)) for route in row["routes"]]
                valid, reason = check_solution(instance, plans)
                assert valid, (case.key, reason)
                delta = abs(row["full_h"] - fsum(plan.duration_hours for plan in plans))
                assert delta <= 1e-7, (case.key, row["method"], delta)
                maximum = max(maximum, delta)
                completed += 1
            if row["method"] in {"B3", "B4", "B5_geometry", "B5_charging"}:
                initializations[case.key, row["budget"], row["replicate"]].append(row["initial_h"])
    disagreements = {str(key): values for key, values in initializations.items()
                     if len(set(values)) > 1}
    exhaustive = list(one_step_reference(config))
    ranking = ranking_audit(stage, config, pilot_rows)
    result = {
        "official_files_unchanged": len(official),
        "historical_seeds_read": len(known_seeds), "historical_seed_fields_scanned": dict(seed_files),
        "seed_collisions": sorted(overlap), "synthetic_cases": len(data), "geo_cases": len(geo),
        "pilot_rows": len(pilot_rows), "status_counts": dict(Counter(row["status"] for row in pilot_rows)),
        "classical_solutions_rechecked": completed, "max_recheck_difference_h": maximum,
        "strong_control_initialization_cells": len(initializations),
        "strong_control_initial_cost_disagreements": disagreements,
        "one_step_reference": exhaustive,
        "recomputed_ranking": ranking,
        "elapsed_s": perf_counter() - start,
    }
    if args.stress:
        result["unfiltered_stress"] = stress_suite(stage, config)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(result)


if __name__ == "__main__":
    main()
