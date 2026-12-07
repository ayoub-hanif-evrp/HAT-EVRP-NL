"""Audit historical seeds and measure charging on the frozen development sample."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import codecs
from dataclasses import asdict
import gzip
import json
from math import atan2, fsum
from pathlib import Path
import re
from statistics import mean
from time import perf_counter

from experiments.build_data_v3 import CONFIG, ROOT, emit, file_sha, open_output, read
from rf_nco.charging import FixedOrderReference, Status
from rf_nco.generate import Case, materialize, singleton
from rf_nco.validate import validate_solution


def records(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def contains_seed_field(key):
    key = key.lower()
    return "seed" in key or "instance" in key


def collect_seeds(value, seeds):
    if type(value) is int:
        seeds.add(value)
    elif isinstance(value, str):
        if re.fullmatch(r"\d+(?:\.0+)?", value):
            seeds.add(int(value.split(".")[0]))
        seeds.update(int(match) for match in re.findall(r"(?:_s|seed[-_]?)(\d+)\b", value, re.I))
    elif isinstance(value, list):
        for item in value:
            collect_seeds(item, seeds)


def scan_fields(value, seeds):
    if isinstance(value, dict):
        for key, child in value.items():
            if contains_seed_field(key):
                collect_seeds(child, seeds)
            scan_fields(child, seeds)
    elif isinstance(value, list):
        for item in value:
            scan_fields(item, seeds)


def audit_seeds(args):
    old = set()
    counts = Counter()
    errors = []
    for record in records(ROOT / "results/v3/stage1/archive/historical_blobs.jsonl"):
        path = args.historical_tree / record["path"]
        suffix = path.suffix.lower()
        inner = path.with_suffix("").suffix.lower() if suffix == ".gz" else suffix
        if inner not in {".csv", ".json", ".jsonl", ".md", ".py", ".txt", ".yml", ".yaml"}:
            counts["other_formats"] += 1
            continue
        opener = gzip.open if suffix == ".gz" else open
        try:
            with opener(path, "rb") as stream:
                prefix = stream.read(2)
            encoding = "utf-16" if prefix in (codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE) else "utf-8-sig"
            with opener(path, "rt", encoding=encoding, newline="") as stream:
                if inner == ".csv":
                    reader = csv.DictReader(stream)
                    fields = [key for key in reader.fieldnames or () if contains_seed_field(key)]
                    if not fields:
                        counts["csv_without_seed_or_instance_fields"] += 1
                        continue
                    for row in reader:
                        for key in fields:
                            collect_seeds(row[key], old)
                elif inner == ".json":
                    scan_fields(json.load(stream), old)
                elif inner == ".jsonl":
                    for line in stream:
                        if line.strip():
                            scan_fields(json.loads(line), old)
                else:
                    for line in stream:
                        old.update(int(match) for match in re.findall(
                            r"\bseed[\w -]{0,25}[`\"']?\s*[:=]?\s*[`\"']?(\d{6,})\b", line, re.I))
                        old.update(int(match) for match in re.findall(r"(?:_s|seed[-_]?)(\d{6,})\b", line, re.I))
            counts[inner] += 1
        except (UnicodeError, csv.Error, json.JSONDecodeError) as error:
            errors.append({"path": record["path"], "error": str(error)})
    sets = {
        file: {row[key] for row in records(args.manifests / file)}
        for file, key in (("synthetic.jsonl", "seed"), ("draws.jsonl", "geometry_seed"),
                          ("external.jsonl", "seed"), ("montoya_capacity.jsonl", "seed"))
    }
    active = set().union(*sets.values())
    result = {
        "historical_seed_like_values": len(old), "files_scanned_by_format": dict(counts),
        "parse_exceptions": errors, "new_values_per_manifest": {key: len(value) for key, value in sets.items()},
        "distinct_new_values": len(active), "new_namespace_overlaps": sum(map(len, sets.values())) - len(active),
        "historical_collisions": sorted(active & old),
        "scope": "Structured seed and instance fields, seed-labelled text, and numeric seed suffixes in the archived tree. Binary files and values without seed metadata are outside the scan.",
        "first_attempt_same_descriptor_hashes": {
            path.name: file_sha(path) == file_sha(args.manifests / path.name)
            for path in sorted(args.first_attempt.glob("*.jsonl"))
        } if args.first_attempt else {},
    }
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    if result["historical_collisions"] or result["new_namespace_overlaps"]:
        raise ValueError("Seed collisions require investigation")


def known_reference(instance, wall_s):
    start = perf_counter()
    deadline = start + wall_s
    origin = instance.nodes[0]
    pending = sorted(instance.customers, key=lambda c: (
        atan2(instance.nodes[c].y_km - origin.y_km, instance.nodes[c].x_km - origin.x_km), c))
    old_routes = {c: singleton(instance, c) for c in pending}
    validate_solution(instance, old_routes.values())
    reference = FixedOrderReference(instance)
    statuses = Counter()
    routes = []
    while pending:
        customer, *pending = pending
        order, accepted = (customer,), old_routes[customer]
        while pending and perf_counter() < deadline:
            candidate = (*order, pending[0])
            if fsum(instance.nodes[c].demand_kg for c in candidate) > instance.payload_kg:
                statuses["CAPACITY_STOP"] += 1
                break
            attempt = reference.solve(candidate, deadline=deadline)
            statuses[attempt.status.value] += 1
            if attempt.status != Status.FEASIBLE:
                break
            order, accepted = candidate, attempt.stops
            pending.pop(0)
        routes.append(accepted)
    checked = validate_solution(instance, routes)
    return {
        "elapsed_s": perf_counter() - start, "candidate_statuses": dict(statuses),
        "vehicles": len(routes), "charged_routes": sum(route.charge_h > 1e-9 for route in checked.routes),
        "objective_h": checked.objective_h, "duration_h": checked.duration_h, "travel_h": checked.travel_h,
        "service_h": checked.service_h, "charge_h": checked.charge_h, "vehicle_penalty_h": checked.vehicle_cost_h,
        "stops": [[asdict(stop) for stop in route] for route in routes],
        "max_payload_fraction": max(route.payload_kg for route in checked.routes) / instance.payload_kg,
        "max_horizon_fraction": max(route.duration_h for route in checked.routes) / instance.horizon_h,
    }


def curves_cross(instance):
    curves = [instance.nodes[station].curve for station in instance.stations]
    for index, a in enumerate(curves):
        for b in curves[index + 1:]:
            delta = [a.time_at(q) - b.time_at(q) for q in set(a.energy_kwh + b.energy_kwh)]
            if min(delta) < -1e-9 and max(delta) > 1e-9:
                return True
    return False


def audit_exposure(args):
    config = read(CONFIG)
    policy = config["exposure_reference"]
    if policy["split"] != "development":
        raise ValueError("The exposure audit is restricted to development")
    args.output.mkdir(parents=True, exist_ok=False)
    groups = defaultdict(list)
    with open_output(args.output, "routes.jsonl") as stream:
        for row in records(args.manifests / "synthetic.jsonl"):
            if row["split"] != "development" or row["case_index"] >= policy["first_in_each_cell"]:
                continue
            if row["locked"]:
                raise ValueError("Attempted to inspect a locked case")
            case = Case(row["split"], row["size"], row["regime"], row["case_index"], row["seed"],
                        row["profile_family"], row["locked"])
            instance, seed = materialize(case, row["attempt"], config)
            if instance.fingerprint() != row["instance_sha256"] or seed != row["geometry_seed"]:
                raise ValueError(f"Instance drift: {case.name}")
            result = dict(instance_id=case.name, size=case.size, regime=case.regime,
                          instance_sha256=instance.fingerprint(), crossing_curves=curves_cross(instance),
                          **known_reference(instance, policy["wall_per_case_s"]))
            if case.regime == "no_charge" and result["charge_h"] != 0:
                raise ValueError(f"Unexpected charging in control: {case.name}")
            emit(stream, result)
            groups[case.regime].append(result)
    result = {
        "reference": "Deterministic angular sweep with contiguous fixed-order extensions and independently verified singleton fallback. No optimization performance claim.",
        "wall_per_case_s": policy["wall_per_case_s"],
        "samples": sum(map(len, groups.values())),
        "regimes": {
            key: dict(instances=len(rows), with_charging=sum(row["charged_routes"] > 0 for row in rows),
                      routes=sum(row["vehicles"] for row in rows),
                      charged_routes=sum(row["charged_routes"] for row in rows),
                      crossing_instances=sum(row["crossing_curves"] for row in rows),
                      mean_charge_h=mean(row["charge_h"] for row in rows),
                      mean_max_payload_fraction=mean(row["max_payload_fraction"] for row in rows),
                      mean_max_horizon_fraction=mean(row["max_horizon_fraction"] for row in rows),
                      max_elapsed_s=max(row["elapsed_s"] for row in rows))
            for key, rows in groups.items()
        },
    }
    with open_output(args.output, "summary.json") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", type=Path, default=ROOT / "data/manifests")
    commands = parser.add_subparsers(required=True)
    seeds = commands.add_parser("seeds")
    seeds.add_argument("--historical-tree", type=Path, required=True)
    seeds.add_argument("--first-attempt", type=Path)
    seeds.add_argument("--output", type=Path, required=True)
    seeds.set_defaults(run=audit_seeds)
    exposure = commands.add_parser("exposure")
    exposure.add_argument("--output", type=Path, required=True)
    exposure.set_defaults(run=audit_exposure)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
