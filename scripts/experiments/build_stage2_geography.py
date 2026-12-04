"""Build locked Euclidean projections using Census places and public AFDC stations."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from math import cos, hypot, radians
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from charging import cumulative_charging_time
from data import ChargingCurve, validate_charging_curve
from evrp_v2.instances import digest, fingerprint, geographic_instance, singleton_witness


def project(lat, lon, lat0, lon0):
    return (6371.0088 * radians(lon - lon0) * cos(radians(lat0)),
            6371.0088 * radians(lat - lat0))


def read_territories(source, config):
    for territory, settings in config["territories"].items():
        file = source / settings["census_source"]
        rows = [{key.strip(): value.strip() for key, value in row.items()}
                for row in csv.DictReader(file.read_text(encoding="utf-8-sig").splitlines(), delimiter="|")]
        depot, = [row for row in rows if row["NAME"] == settings["place_name"]]
        lat0, lon0 = float(depot["INTPTLAT"]), float(depot["INTPTLONG"])
        records = []

        def point(kind, name, lat, lon):
            x, y = project(lat, lon, lat0, lon0)
            if hypot(x, y) <= config["projection_radius_km"]:
                records.append(dict(territory=territory, kind=kind, source_id=name,
                                    latitude=lat, longitude=lon, x_km=x, y_km=y))

        point("depot", depot["GEOID"], lat0, lon0)
        for row in rows:
            if row is depot:
                continue
            point("customer", row["GEOID"], float(row["INTPTLAT"]), float(row["INTPTLONG"]))
        stations = {}
        for file in sorted(source.glob(f"afdc-{territory}-*.json")):
            for station in json.loads(file.read_text(encoding="utf-8"))["fuel_stations"]:
                if (station["access_code"] == "public" and station["status_code"] == "E"
                        and "J1772COMBO" in station["ev_connector_types"] and station["ev_dc_fast_num"]):
                    stations[station["id"]] = station
        for station in sorted(stations.values(), key=lambda row: row["id"]):
            point("station", str(station["id"]), station["latitude"], station["longitude"])
        assert sum(p["kind"] == "customer" for p in records) >= max(config["sizes"]), territory
        assert sum(p["kind"] == "station" for p in records) >= 20, territory
        yield territory, records


def calibrate(profile, speed_factors):
    battery = profile["battery_wh"]
    knots = profile["energy_fractions"]
    low, high = profile["calibration_interval"]
    reference = profile["target_minutes"] / 60
    intervals = tuple(zip(knots, knots[1:]))
    overlaps = [max(0, min(high, b) - max(low, a)) * battery for a, b in intervals]
    powers = profile["powers_w"].copy()
    unknown, = [i for i, power in enumerate(powers) if power is None]
    remaining = reference - sum(q / power for q, power in zip(overlaps, powers) if power)
    powers[unknown] = overlaps[unknown] / remaining
    assert 0 < min(powers) <= max(powers) <= profile["vehicle_station_limit_w"]
    assert all(a >= b for a, b in zip(powers, powers[1:]))
    energies = tuple(x * battery for x in knots)
    curves = {}
    for label, factor in speed_factors.items():
        times = [0.0]
        for (a, b), power in zip(intervals, powers, strict=True):
            times.append(times[-1] + (b - a) * battery / (power * factor))
        curves[label] = ChargingCurve(label, tuple(times), energies)
        validate_charging_curve(curves[label], battery)
    fitted = cumulative_charging_time(curves["fast"], high * battery) - cumulative_charging_time(
        curves["fast"], low * battery
    )
    return curves, dict(calibrated_segment_powers_w=powers, interval_target_minutes=reference * 60,
                        interval_result_minutes=fitted * 60, absolute_fit_error_minutes=abs(reference - fitted) * 60,
                        fast_soc_knots=list(knots), fast_cumulative_time_h=curves["fast"].times)


def generate_cases(points_by_territory, config, calibrations):
    for tid, (territory, points) in enumerate(points_by_territory):
        customers = [row for row in points if row["kind"] == "customer"]
        stations = [row for row in points if row["kind"] == "station"]
        depot, = [row for row in points if row["kind"] == "depot"]
        for size in config["sizes"]:
            for pid, (vehicle, profile) in enumerate(config["vehicle_profiles"].items()):
                curves, _ = calibrations[vehicle]
                for index in range(config["replicates_per_size_and_vehicle"]):
                    seed = config["seed_base"] + 10000 * tid + 50 * size + 10 * pid + index
                    rng = random.Random(seed)
                    sampled_customers = rng.sample(customers, size)
                    sampled_stations = rng.sample(stations, max(6, size // 7))
                    station_types = [list(curves)[i % len(curves)] for i in range(len(sampled_stations))]
                    rng.shuffle(station_types)
                    coordinates = [(0, depot["x_km"], depot["y_km"], None)]
                    coordinates.extend((1, p["x_km"], p["y_km"], None) for p in sampled_customers)
                    coordinates.extend((2, p["x_km"], p["y_km"], style)
                                       for p, style in zip(sampled_stations, station_types, strict=True))
                    case_id = f"v2-geo-{territory}-n{size}-{vehicle}-{index:02}"
                    instance = geographic_instance(case_id, coordinates, profile["battery_wh"],
                                                   profile["consumption_wh_per_km"], config["speed_kmph"],
                                                   config["horizon_h"], config["service_h"], curves, territory)
                    unknown = [i for i in instance.customers if singleton_witness(instance, i) is None]
                    yield instance, dict(instance_id=case_id, split="geography", locked=True, seed=seed,
                                         territory=territory, size=size, vehicle_profile=vehicle,
                                         depot_source_id=depot["source_id"],
                                         customer_source_ids=[row["source_id"] for row in sampled_customers],
                                         station_source_ids=[row["source_id"] for row in sampled_stations],
                                         station_types=station_types, instance_sha256=fingerprint(instance),
                                         geometry_sha256=digest(coordinates),
                                         status="UNKNOWN" if unknown else "WITNESSED", missing_singletons=unknown)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v2/stage2_geography.json")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--sources", type=Path, help="local downloaded Census and AFDC files")
    inputs.add_argument("--points", type=Path, help="archived point subset for offline reproduction")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    if args.sources:
        territories = list(read_territories(args.sources, config))
        provenance = {p.name: sha256(p.read_bytes()).hexdigest()
                      for p in sorted(args.sources.iterdir()) if p.name.startswith(("census-", "afdc-"))}
    else:
        with args.points.open(encoding="utf-8", newline="") as handle:
            records = list(csv.DictReader(handle))
        for row in records:
            for name in ("latitude", "longitude", "x_km", "y_km"):
                row[name] = float(row[name])
        territories = [(territory, [r for r in records if r["territory"] == territory])
                       for territory in config["territories"]]
        provenance = {"offline_points_sha256": sha256(args.points.read_bytes()).hexdigest()}

    with (args.output / "source_points.csv").open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("territory", "kind", "source_id", "latitude",
                                                    "longitude", "x_km", "y_km"))
        writer.writeheader()
        for _, rows in territories:
            writer.writerows(rows)
    calibrations = {name: calibrate(profile, config["station_curves_relative_speed"])
                    for name, profile in config["vehicle_profiles"].items()}
    rows = [record for _, record in generate_cases(territories, config, calibrations)]
    assert len({row["instance_sha256"] for row in rows}) == len(rows)
    with (args.output / "geography.jsonl").open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + "\n")
    summary = {
        "config_sha256": sha256(args.config.read_bytes()).hexdigest(),
        "source_sha256": provenance, "retrieval_date": config["retrieval_date"],
        "census_url": "https://www.census.gov/geographies/reference-files/time-series/geo/gazetteer-files.html",
        "afdc_url": "https://developer.nlr.gov/docs/transportation/alt-fuel-stations-v1/nearest/",
        "description": "Census place representative points, synthetic depot role, sampled public CCS station locations; "
                       "local planar distances and simulated service, charge curves and driving speed.",
        "curve_calibration": {name: record for name, (_, record) in calibrations.items()},
        "counts": dict(Counter(row["status"] for row in rows)), "territory_counts": dict(Counter(
            row["territory"] for row in rows)),
    }
    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                             encoding="utf-8")
    print(summary["counts"], summary["territory_counts"])


if __name__ == "__main__":
    main()
