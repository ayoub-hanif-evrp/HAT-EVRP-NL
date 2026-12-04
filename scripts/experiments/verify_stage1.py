"""Recover v1 evidence and compare the current adapter to independent references."""

from argparse import ArgumentParser
from collections import Counter
import csv
import hashlib
import importlib.util
from io import BytesIO
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from charging import FixedRouteOracle, RoutePlan, check_route, check_solution, decompose_solution
from data import instance_files, parse_instance
from scripts.experiments.profile_stage1 import instance_for
from tests.test_stage1_oracle import enumerate_station_sequences, fixture_cases, stress_fixtures


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def original_blob_hashes(checkout, relatives):
    queries = "".join(f"HEAD:{path.as_posix()}\n" for path in relatives).encode()
    stream = BytesIO(subprocess.check_output(["git", "-C", str(checkout), "cat-file", "--batch"], input=queries))
    for relative in relatives:
        _, kind, size = stream.readline().split()
        if kind != b"blob":
            raise ValueError(f"Expected an archived blob for {relative}")
        yield hashlib.sha256(stream.read(int(size))).hexdigest()
        if stream.read(1) != b"\n":
            raise ValueError(f"Unexpected Git framing after {relative}")


def objective(plan):
    return plan.duration_hours if plan.feasible else None


def replay(checkout):
    solution = "results/dimacs_xml/tc0c10s2cf1.xml"
    recorded = "results/raw/nonlinear_charging/fixed_route_charging_comparison.csv"
    instance = parse_instance(checkout / "dataset/montoya-et-al-2017/tc0c10s2cf1.xml")
    root = ET.parse(checkout / solution).getroot()
    plans = []
    for route in root.findall("route"):
        concrete = tuple((int(stop.attrib["id"]), float(stop.findtext("charge")) if stop.tag == "station" else None)
                         for stop in route)
        checked = check_route(instance, concrete)
        plans.append(RoutePlan(checked.feasible, checked.duration_hours, concrete, checked.reason))
    valid, reason = check_solution(instance, plans)
    if not valid:
        raise ValueError(reason)
    values = decompose_solution(instance, plans)
    with (checkout / recorded).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    expected, = [row for row in rows if row["instance"] == instance.name
                 and row["method"] == "plan_TRUE-NL" and row["seed"] == "42"]
    locked = checkout / "results/raw/bc_rl_full_v1/eval_stochastic/official_samples.csv"
    with locked.open(newline="", encoding="utf-8") as handle:
        sample_rows = sum(1 for _ in csv.DictReader(handle))
    return {
        "solution": solution, "solution_sha256": file_sha(checkout / solution),
        "objective_source": recorded,
        "recorded_full_h": float(expected["full_h_true"]),
        "recorded_lit_h": float(expected["lit_h_true"]),
        "objective_tolerance_h": 1e-7,
        "matches_record": all(abs(values[key] - float(expected[col])) <= 1e-7 for key, col in
                              (("full_h", "full_h_true"), ("lit_h", "lit_h_true"))),
        "simulator": {key: values[key] for key in
                      ("full_h", "lit_h", "travel_h", "service_h", "charging_h", "n_routes", "identity_ok")},
        "coverage_checked": valid, "locked_sample_rows": sample_rows, "locked_sample_sha256": file_sha(locked),
    }


def compare_routes(checkout):
    spec = importlib.util.spec_from_file_location("stage1_frozen_charging", checkout / "charging.py")
    legacy = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = legacy
    spec.loader.exec_module(legacy)
    rows = []
    for size in (10, 20, 40, 80, 160, 320):
        for regime, span in (("ordinary", 55.0), ("charging_intensive", 105.0)):
            seed = 721104200 + size + int(span)
            instance = instance_for(size, seed, span)
            reference = legacy.FixedRouteOracle(instance)
            current = FixedRouteOracle(instance)
            rng = random.Random(seed)
            for index in range(24):
                route = tuple(rng.sample(instance.customers, 1 + index % 6))
                old, new = reference.solve(route), current.solve(route)
                same = old.feasible == new.feasible
                if old.feasible and new.feasible:
                    same = math.isclose(old.duration_hours, new.duration_hours, rel_tol=0, abs_tol=1e-7)
                rows.append(dict(size=size, regime=regime, seed=seed, route=route,
                                 old_h=objective(old), old_reason=old.reason, new_h=objective(new),
                                 new_status=new.status, new_reason=new.reason, consistent=same))
    return rows


def independent_references():
    rows = []
    fixtures = [(name, instance, value) for name, (instance, value) in fixture_cases().items()]
    fixtures.extend((name, instance, None) for name, instance in stress_fixtures())
    for name, instance, analytical in fixtures:
        result, sequences, steps = enumerate_station_sequences(instance, instance.customers)
        values = {}
        for fast in (False, True):
            oracle = FixedRouteOracle(instance, fast_path=fast)
            plan = oracle.solve(instance.customers)
            values["optimized" if fast else "no_shortcuts"] = {
                "objective_h": objective(plan), "status": plan.status, "stops": plan.stops,
            }
        rows.append(dict(fixture=name, reference_h=result if math.isfinite(result) else None,
                         analytical_h=analytical if analytical is None or math.isfinite(analytical) else None,
                         reference_feasible=math.isfinite(result), enumerated_sequences=sequences,
                         max_arcs=steps, **values))
    return rows


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive-checkout", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = instance_files(ROOT / "dataset")
    assert len(files) == 120
    with (args.output / "official_xml_sha256.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("path", "checkout_sha256", "checkout_bytes", "customers", "git_blob_sha256"))
        relatives = [path.relative_to(ROOT) for path in files]
        for path, relative, blob_sha in zip(files, relatives, original_blob_hashes(args.archive_checkout, relatives)):
            digest = file_sha(path)
            assert digest == file_sha(args.archive_checkout / relative), relative
            writer.writerow((relative.as_posix(), digest, path.stat().st_size, len(parse_instance(path).customers), blob_sha))
    baseline = replay(args.archive_checkout)
    matched = compare_routes(args.archive_checkout)
    exactness = independent_references()
    for name, payload in (("legacy_replay", baseline), ("legacy_route_comparisons", matched),
                          ("independent_reference", exactness)):
        (args.output / f"{name}.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Verified official XMLs:", len(files))
    print("Legacy replay:", baseline["simulator"])
    print("Legacy route objective/status differences:", Counter((r["size"], r["new_status"])
                                                              for r in matched if not r["consistent"]))
    print("Independent route fixtures:", len(exactness))
    if not baseline["matches_record"] or any(not row["consistent"] for row in matched):
        raise SystemExit("Stage 1 replay mismatch")


if __name__ == "__main__":
    main()
