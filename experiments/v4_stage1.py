"""Build V4 manifests and measure limited-fleet/time-window difficulty."""

from argparse import ArgumentParser
from collections import Counter
import csv
from dataclasses import asdict
from hashlib import sha256
import json
from math import fsum, inf
from pathlib import Path
from statistics import mean
from time import perf_counter

from rf_nco.charging import Status
from rf_nco.classical import Classical
from rf_nco.frontier import FrontierEngine
from rf_nco.instance import Kind
from rf_nco.v4_data import benchmark, certificate, descriptors, geometry, restore, stress_windows, with_windows
from rf_nco.validate import validate_solution


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/v4_protocol.json"
FOUNDATION = ROOT / "configs/v3/data.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def write(stream, value):
    stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False)+"\n")


def new(directory, name):
    return (directory / name).open("x", encoding="utf-8", newline="\n")


def dataset(args, protocol, foundation):
    stats = Counter()
    split = args.split
    with new(args.output, "instances.jsonl") as manifest, new(args.output, "draws.jsonl") as draws:
        for row in descriptors(split, protocol):
            resolved = False
            for attempt in range(1 if split == "stress" else protocol["construction"]["max_attempts"]):
                try:
                    base, seed = geometry(row, attempt, protocol, foundation)
                except ValueError as error:
                    if "positive between distinct nodes" not in str(error):
                        raise
                    stats["unsupported_colocation"] += 1
                    write(draws, dict(id=row["id"], attempt=attempt, result="unsupported_colocation"))
                    continue
                if split == "stress":
                    windows = stress_windows(base, row, protocol)
                    instance, plans, builder = with_windows(base, windows), (), None
                    status = "PROVEN_CAPACITY" if (max(base.nodes[j].demand_kg for j in base.customers) > base.payload_kg or
                                                   fsum(base.nodes[j].demand_kg for j in base.customers) > base.payload_kg*base.fleet_limit) else "UNKNOWN"
                else:
                    result = certificate(base, row, seed, protocol)
                    if result is None:
                        stats["unresolved_draw"] += 1
                        write(draws, dict(id=row["id"], attempt=attempt, draw_seed=seed, result="no_capped_certificate"))
                        continue
                    instance, plans, builder, windows = result
                    status = "WITNESSED"
                proof = sha256(json.dumps([[asdict(stop) for stop in r] for r in plans], separators=(",", ":")).encode()).hexdigest() if plans else None
                geo = sha256(json.dumps([(n.kind, n.x_km, n.y_km) for n in instance.nodes], separators=(",", ":")).encode()).hexdigest()
                record = dict(**row, attempt=attempt, draw_seed=seed, geometry_sha256=geo, sha256=instance.fingerprint(),
                              status=status, certificate_sha256=proof, window_h=windows, fleet_limit=instance.fleet_limit,
                              horizon_h=instance.horizon_h, stations=len(instance.stations))
                if not row["locked"]:
                    record["certificate_construction_variant"] = builder
                write(draws, dict(id=row["id"], attempt=attempt, draw_seed=seed, result=status))
                write(manifest, record)
                stats[status] += 1
                resolved = True
                break
            if not resolved:
                stats["unresolved_instance"] += 1
                write(manifest, dict(**row, status="UNKNOWN", sha256=None))
    return {"split": split, "counts": stats}


def benchmark_manifest(args, protocol):
    policy = protocol["benchmark"]
    counts = Counter()
    with new(args.output, "instances.jsonl") as content:
        for file in sorted(args.source.glob("*_21.txt")):
            for n in policy["sizes"]:
                try:
                    i, source_hash = benchmark(file, n, policy)
                except ValueError as error:
                    if "positive between distinct nodes" not in str(error):
                        raise
                    counts["unsupported_colocation"] += 1
                    write(content, dict(base_geometry_id=file.stem, size=n, status="UNSUPPORTED_COLOCATION", locked=True))
                    continue
                groups = "mixed" if file.stem.startswith("rc") else "clustered" if file.stem.startswith("c") else "random"
                family = file.stem[2] if groups == "mixed" else file.stem[1]
                write(content, dict(id=i.name, base_geometry_id=file.stem, size=n, split="benchmark", locked=True,
                                    source=file.name, source_sha256=source_hash, sha256=i.fingerprint(),
                                    status="UNKNOWN", fleet_limit=i.fleet_limit, horizon_h=i.horizon_h,
                                    stations=len(i.stations), window_family=family, geometry_family=groups))
                counts[f"n{n}"] += 1
    if sum(counts[f"n{n}"] for n in policy["sizes"]) < policy["minimum_count"]:
        raise ValueError("The selected benchmark source is incomplete")
    return {"counts": counts, "license": "CC BY-NC 3.0", "source_doi": policy["source_doi"], "mirror": policy["mirror_revision"]}


def _trial(i, source, target, q, elapsed, stations):
    def start(t):
        a, b = i.nodes[target].window_h or (0, i.horizon_h)
        start_h = max(a, t)
        return start_h if start_h <= min(b, i.horizon_h-i.nodes[target].service_h) else inf

    e, t = i.energy_kwh, i.travel_h
    best = start(elapsed+t[source][target]) if q >= e[source][target] else inf
    if not stations:
        return best
    for s in i.stations:
        if e[source][s] > q or e[s][target] > i.battery_kwh:
            continue
        soc = max(0, q-e[source][s])
        curve = i.nodes[s].curve
        charged = curve.time_at(max(soc, e[s][target]))-curve.time_at(soc)
        best = min(best, start(elapsed+t[source][s]+charged+t[s][target]))
    return best


def _prefixes(i, engine, i_orders, budget, sample, delta):
    counts = Counter()
    touched = tuple((j, r) for r in i_orders for j in range(1, len(r)+1))
    for index in range(min(len(touched), sample)):
        length, order = touched[(2*index+1)*len(touched)//(2*min(len(touched), sample))]
        choices = engine.initial_frontier()
        for j in order[:length]:
            step = engine.extend(choices, j, deadline=budget)
            if step.status != Status.FEASIBLE:
                choices = None
                counts[step.status.value] += 1
                break
            choices = step.frontier
        if not choices:
            continue
        top = max(p.hi for p in choices.pieces)
        t0, q0 = choices.minimum_time(0), choices.witness(0)[1]
        t1, q1 = choices.minimum_time(top), choices.witness(top)[1]
        counts["prefixes"] += 1
        if q1-q0 < i.battery_kwh*delta:
            continue
        counts["distinct_soc_tradeoff"] += 1
        for node in i.customers:
            if node in choices.order or i.nodes[node].window_h is None:
                continue
            endpoint = choices.order[-1]
            before = _trial(i, endpoint, node, q0, t0, True)
            qmid = (q0+q1)/2
            middle = choices.witness(qmid)
            later = min(_trial(i, endpoint, node, q1, t1, True),
                        _trial(i, endpoint, node, middle[1], choices.minimum_time(qmid), True) if middle else inf)
            if later < before - 1e-7:
                counts["alternative_improves_service_start"] += 1
                counts["alternative_recovers_window_trial"] += before == inf
    return counts


def calibration(args, protocol, foundation):
    policy = protocol["calibration"]
    entries = []
    with new(args.output, "runs.jsonl") as journal, new(args.output, "exposure.csv") as table:
        columns = ("id", "size", "energy", "fleet", "windows", "K", "status", "cover", "objective_h", "travel_h",
                   "service_h", "charge_h", "wait_h", "vehicles", "vehicles_per_K", "charged_route_fraction",
                   "charge_share_objective", "station_visits", "energy_added_over_initial", "arrival_station_soc",
                   "taper_charge_share", "payload_utilization", "workday_utilization", "window_slack_mean_h",
                   "customers_per_route", "unlimited_battery_route_duration_gain_h", "direct_route_battery_conflict",
                   "sampled_prefixes", "soc_tradeoff_prefixes", "window_trial_recoveries", "route_evaluations", "wall_s")
        writer = csv.DictWriter(table, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for index, row in enumerate(rows(args.manifest)):
            if index % args.shards != args.shard:
                continue
            if row["split"] != "calibration" or row["locked"]:
                raise ValueError("Only the design calibration split may be used for this audit")
            values = {key:row[key] for key in ("id", "size", "energy", "fleet", "windows")}
            if row["sha256"] is None:
                writer.writerow(values | {"status": "UNRESOLVED_DRAW", "cover": False})
                write(journal, values | {"status": "UNRESOLVED_DRAW", "cover": False})
                continue
            i = restore(row, protocol, foundation)
            start = perf_counter()
            engine = FrontierEngine(i, cache_capacity=256)
            result = Classical(i, engine=engine).solve(wall_s=policy["wall_s"][str(row["size"])], seed=row["seed"],
                                                       starts=4, move_evaluations=80)
            values.update(K=i.fleet_limit, status=result.status.value, cover=result.status == Status.FEASIBLE,
                          route_evaluations=result.evaluations, wall_s=perf_counter()-start)
            if result.status == Status.FEASIBLE:
                checked = validate_solution(i, result.paths)
                energy_added = fsum(s.charge_kwh for route in result.paths for s in route)
                taper, soc_arrivals, window_slack = 0.0, [], []
                for plan, route in zip(result.paths, checked.routes, strict=True):
                    for k, stop in enumerate(plan):
                        node = i.nodes[stop.node]
                        if node.kind == Kind.STATION:
                            soc_arrivals.append(route.arrival_kwh[k] / i.battery_kwh)
                            taper += max(0.0, route.departure_kwh[k]-max(0.8*i.battery_kwh, route.arrival_kwh[k]))
                        if node.window_h:
                            window_slack.append(node.window_h[1]-max(node.window_h[0], route.arrival_h[k]))
                direct_routes = [(0, *order, 0) for order in result.orders]
                conflicts = sum(fsum(i.energy_kwh[a][b] for a,b in zip(route,route[1:])) > i.battery_kwh for route in direct_routes)
                prefix = _prefixes(i, engine, result.orders, perf_counter()+1.5, policy["prefixes_per_instance"], policy["relative_soc_delta"])
                vehicles = len(result.paths)
                values.update(objective_h=checked.objective_h, travel_h=checked.travel_h, service_h=checked.service_h,
                              charge_h=checked.charge_h, wait_h=checked.wait_h, vehicles=vehicles, vehicles_per_K=vehicles/i.fleet_limit,
                              charged_route_fraction=sum(r.charge_h>1e-9 for r in checked.routes)/vehicles,
                              charge_share_objective=checked.charge_h/checked.objective_h, station_visits=len(soc_arrivals),
                              energy_added_over_initial=energy_added/(vehicles*i.battery_kwh),
                              arrival_station_soc=mean(soc_arrivals) if soc_arrivals else None,
                              taper_charge_share=taper/energy_added if energy_added else 0.0,
                              payload_utilization=mean(r.payload_kg/i.payload_kg for r in checked.routes),
                              workday_utilization=mean(r.duration_h/i.horizon_h for r in checked.routes),
                              window_slack_mean_h=mean(window_slack) if window_slack else None,
                              customers_per_route=len(i.customers)/vehicles, direct_route_battery_conflict=conflicts,
                              unlimited_battery_route_duration_gain_h=checked.duration_h-fsum(engine.lower_bound(r) for r in result.orders),
                              sampled_prefixes=prefix["prefixes"], soc_tradeoff_prefixes=prefix["distinct_soc_tradeoff"],
                              window_trial_recoveries=prefix["alternative_recovers_window_trial"])
            entries.append(values)
            writer.writerow(values)
            write(journal, values | {"routes":[[asdict(stop) for stop in path] for path in result.paths], "reason":result.reason})
            journal.flush()
    return {"stats": Counter(row["status"] for row in entries), "calibration_only": True}


def main():
    cli = ArgumentParser(description=__doc__)
    actions = cli.add_subparsers(dest="action", required=True)
    gen = actions.add_parser("generate")
    gen.add_argument("--split", required=True)
    bench = actions.add_parser("benchmark")
    bench.add_argument("--source", type=Path, required=True)
    calc = actions.add_parser("calibrate")
    calc.add_argument("--manifest", type=Path, required=True)
    calc.add_argument("--shards", type=int, default=1)
    calc.add_argument("--shard", type=int, default=0)
    for sub in (gen, bench, calc):
        sub.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    protocol, foundation = read(PROTOCOL), read(FOUNDATION)
    start = perf_counter()
    if args.action == "generate":
        result = dataset(args, protocol, foundation)
    elif args.action == "benchmark":
        result = benchmark_manifest(args, protocol)
    else:
        result = calibration(args, protocol, foundation)
    result.update(wall_s=perf_counter()-start, protocol_sha256=sha256(PROTOCOL.read_bytes()).hexdigest(),
                  outputs={p.name:sha256(p.read_bytes()).hexdigest() for p in sorted(args.output.iterdir())})
    with new(args.output, "summary.json") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(result)


if __name__ == "__main__":
    main()
