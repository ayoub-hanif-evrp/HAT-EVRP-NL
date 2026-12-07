"""Freeze Stage 1 descriptors, pre-policy conditioning, and source hashes."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
from time import perf_counter

from rf_nco.data import GeographicProjection, augment_montoya, montoya_demand_seed, official_files, parse_montoya
from rf_nco.generate import capacity_tightness, cases, geometry_span_km, materialize, singleton


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/v3/data.json"
SOURCES = ROOT / "data/source"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(data):
    return sha256(json.dumps(data, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    return sha256(path.read_bytes()).hexdigest()


def emit(stream, row):
    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def open_output(directory, name):
    return (directory / name).open("x", encoding="utf-8", newline="\n")


def geometry_hash(instance):
    return digest([(node.kind, node.x_km, node.y_km) for node in instance.nodes])


def describe(instance):
    return dict(
        instance_id=instance.name, instance_sha256=instance.fingerprint(), geometry_sha256=geometry_hash(instance),
        curve_bundle_sha256=digest([(instance.nodes[s].curve.energy_kwh, instance.nodes[s].curve.cumulative_h)
                                   for s in instance.stations]),
        customers=len(instance.customers), stations=len(instance.stations),
        battery_kwh=instance.battery_kwh, payload_kg=instance.payload_kg, horizon_h=instance.horizon_h,
        mean_demand_fraction_of_payload=capacity_tightness(instance), geometry_span_km=geometry_span_km(instance),
        vehicle_cost_h=instance.vehicle_cost_h, speed_kmph=instance.euclidean.speed_kmph,
        energy_kwh_per_km=instance.euclidean.energy_kwh_per_km,
    )


def synthetic(directory, config):
    counts = defaultdict(Counter)
    fingerprints = set()
    geometry = set()
    curves = defaultdict(set)
    seeds = set()
    sensitivity = []
    with open_output(directory, "synthetic.jsonl") as stream, open_output(directory, "draws.jsonl") as log:
        for case in cases(config):
            if case.seed in seeds:
                raise ValueError(f"Duplicate v3 seed {case.seed}")
            seeds.add(case.seed)
            attempts = 1 if case.split == "stress" else config["max_conditioning_draws"]
            row = None
            for attempt in range(attempts):
                seed = case.seed * 32 + attempt
                try:
                    instance, _ = materialize(case, attempt, config)
                except ValueError as error:
                    if "Travel time must be positive" not in str(error):
                        raise
                    emit(log, dict(instance_id=case.name, attempt=attempt, geometry_seed=seed,
                                   status="UNSUPPORTED_COLOCATION"))
                    counts[case.split]["unsupported_draws"] += 1
                    continue
                # Core eligibility uses certificates only. No locked route objectives,
                # charging exposure, or learning features are emitted.
                overweight = any(instance.nodes[c].demand_kg > instance.payload_kg for c in instance.customers)
                witnessed = all(singleton(instance, c) is not None for c in instance.customers)
                status = "WITNESSED" if witnessed else "PROVEN_INFEASIBLE" if overweight else "UNKNOWN"
                row = dict(split=case.split, size=case.size, regime=case.regime, seed=case.seed,
                           case_index=case.index, locked=case.locked, attempt=attempt, geometry_seed=seed,
                           parent_geometry_id=f"v3-layout-{seed}", profile_family=case.profile,
                           profile_group_id=f"{case.split}-{case.profile}-{case.seed}",
                           demand_stratum="tighter" if case.index % 2 else "ordinary",
                           horizon_stratum="energy_limited_control" if case.regime == "no_charge" else
                           "shorter" if instance.horizon_h < 8.5 else "longer",
                           geometry_family="clustered" if case.index % 3 else "uniform", status=status,
                           **describe(instance))
                emit(log, {k: row[k] for k in ("instance_id", "attempt", "geometry_seed", "instance_sha256", "status")})
                if status == "WITNESSED" or case.split == "stress":
                    break
                counts[case.split]["rejected_draws"] += 1
            if row is None and case.split == "stress":
                emit(stream, dict(instance_id=case.name, split=case.split, size=case.size, regime=case.regime,
                                  seed=case.seed, case_index=case.index, locked=False, attempt=0,
                                  profile_family=case.profile, status="UNSUPPORTED_COLOCATION"))
                continue
            if row is None or (case.split != "stress" and row["status"] != "WITNESSED"):
                raise ValueError(f"Could not build the planned core certificate: {case.name}")
            if row["geometry_sha256"] in geometry or row["instance_sha256"] in fingerprints:
                raise ValueError(f"Duplicate layout or mathematical instance: {case.name}")
            geometry.add(row["geometry_sha256"])
            fingerprints.add(row["instance_sha256"])
            curves[case.split].add(row["curve_bundle_sha256"])
            counts[case.split][row["status"]] += 1
            emit(stream, row)
            policy = config["sensitivity_subset"]
            if case.split == policy["split"] and case.index < policy["first_in_each_size_and_regime"]:
                sensitivity.append(dict(instance_id=case.name, penalties_h=config["vehicle_cost_sensitivity_h"]))
    known = set().union(*(v for name, v in curves.items() if name != "physics_shift"))
    if curves["physics_shift"] & known:
        raise ValueError("Held-out physics overlaps another split")
    with open_output(directory, "sensitivity.jsonl") as stream:
        for row in sensitivity:
            emit(stream, row)
    return dict(counts=counts, parent_geometries=len(geometry), distinct_instances=len(fingerprints),
                sensitivity_instances=len(sensitivity), distinct_base_seeds=len(seeds))


def external(directory, config):
    projection = GeographicProjection(SOURCES)
    seen = Counter()
    with open_output(directory, "external.jsonl") as stream:
        for index, layout in enumerate(projection.layouts()):
            seed = config["external_seed_base"] + index
            instance = projection.instance(layout, seed)
            seen[layout["territory"]] += 1
            emit(stream, dict(split="external", locked=True, seed=seed, territory=layout["territory"],
                              parent_geometry_id=layout["geometry_sha256"], source_layout=layout["instance_id"],
                              profile_group_id=layout["vehicle_profile"], **describe(instance)))
    return dict(seen)


def montoya(directory, config):
    historical = {}
    manifest = ROOT / "results/v3/stage1/archive/historical_blobs.jsonl"
    with manifest.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["path"].startswith("dataset/montoya-et-al-2017/") and Path(row["path"]).suffix == ".xml":
                historical[row["path"]] = row["sha256"]
    counts = Counter()
    seeds = set()
    folder = ROOT / "dataset/montoya-et-al-2017"
    with open_output(directory, "montoya.jsonl") as original, open_output(directory, "montoya_capacity.jsonl") as augmented:
        for path in official_files(folder):
            key = path.relative_to(ROOT).as_posix()
            # Compare canonical Git bytes without rewriting a Windows checkout.
            xml_sha = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            if xml_sha != historical.pop(key):
                raise ValueError(f"Official XML changed: {key}")
            instance = parse_montoya(path)
            counts[len(instance.customers)] += 1
            geo = geometry_hash(instance)
            emit(original, dict(split="montoya", xml=key, xml_sha256=xml_sha, locked=True,
                                parent_geometry_id=geo, **describe(instance)))
            seed = montoya_demand_seed(instance.name, config["montoya_demand_seed_base"])
            if seed in seeds:
                raise ValueError("Duplicate Montoya demand seed")
            seeds.add(seed)
            derived = augment_montoya(instance, seed)
            emit(augmented, dict(split="montoya_capacity", locked=True, seed=seed, xml=key,
                                 xml_sha256=xml_sha, parent_geometry_id=geo, published_bks_h=None, **describe(derived)))
    if historical or sum(counts.values()) != 120:
        raise ValueError("Official inventory must match all 120 archived XMLs")
    return dict(counts)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    start = perf_counter()
    config = read(CONFIG)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    data = dict(synthetic=synthetic(output, config), external=external(output, config), montoya=montoya(output, config))
    sources = [CONFIG, Path(__file__), *sorted(SOURCES.iterdir()),
               *(ROOT / "rf_nco" / name for name in ("instance.py", "data.py", "generate.py", "validate.py", "_legacy/data.py"))]
    reproducible = dict(
        **data, generator_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        source_sha256={p.relative_to(ROOT).as_posix(): file_sha(p) for p in sources if p.is_file()},
        output_sha256={p.name: file_sha(p) for p in sorted(output.glob("*.jsonl"))},
        locked_scope="Input descriptors only. Singleton certificates are used solely for core eligibility.",
        historical_seed_inventory="results/v3/stage1/seed_audit.json",
    )
    with open_output(output, "provenance.json") as stream:
        json.dump(reproducible, stream, indent=2)
        stream.write("\n")
    print(f"Generated and verified descriptors in {perf_counter() - start:.3f} s")


if __name__ == "__main__":
    main()
