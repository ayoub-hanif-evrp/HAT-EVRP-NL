"""Versioned development instances and independently checked singleton witnesses."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
import random
import numpy as np

from charging import ConcreteRoute, check_route
from data import ChargingCurve, Instance, Node, SyntheticConfig, generate_synthetic

REGIMES = ("no_charge", "low", "moderate", "high")
LOCKED = frozenset(("confirmation", "scaling", "physics_shift", "geography"))


@dataclass(frozen=True)
class Case:
    split: str
    size: int
    regime: str
    seed: int
    family: str
    index: int

    @property
    def key(self) -> str:
        return f"v2-{self.split}-n{self.size}-{self.regime}-{self.seed}"


def cases(config: dict, split: str):
    description = config["splits"][split]
    for size in description["sizes"]:
        for regime in description["regimes"]:
            for index in range(description["per_cell"]):
                seed = config["seed_namespaces"][split] + size * 240 + REGIMES.index(regime) * 50 + index
                family = "diverse" if index % 2 or split == "physics_shift" else "montoya_like"
                yield Case(split, size, regime, seed, family, index)


def digest(value) -> str:
    return sha256(json.dumps(value, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def fingerprint(instance: Instance) -> str:
    """Portable identity for a Euclidean instance whose matrices derive from these inputs."""
    return digest([
        [(node.id, node.kind, node.x, node.y, node.station_type) for node in instance.nodes],
        instance.depot, instance.customers, instance.stations, instance.service_times,
        instance.speed_kmph, instance.consumption_wh_per_km, instance.battery_wh,
        instance.max_route_hours, instance.decimals,
        [(key, curve.times, curve.energies) for key, curve in sorted(instance.curves.items())],
    ])


def pmedian_sites(base: Instance, span: float, rng: random.Random):
    count = len(base.stations)
    sites = [(rng.uniform(0.02 * span, 0.98 * span), rng.uniform(0.02 * span, 0.98 * span))
             for _ in range(max(24, 5 * count))]
    demand = np.array([(node.x, node.y) for node in base.nodes if node.kind != 2])
    offsets = np.asarray(sites)[:, None, :] - demand[None, :, :]
    distances = np.hypot(offsets[..., 0], offsets[..., 1])
    nearest = np.full(len(demand), np.inf)
    selected = []
    for _ in range(count):
        costs = np.minimum(distances, nearest).sum(axis=1)
        costs[selected] = np.inf
        index = int(costs.argmin())
        selected.append(index)
        nearest = np.minimum(nearest, distances[index])
    return tuple(sites[index] for index in selected)


def make_instance(case: Case, attempt: int) -> tuple[Instance, str, str]:
    geometry_seed = (case.seed << 5) + attempt
    rng = random.Random(geometry_seed)
    tier = REGIMES.index(case.regime)
    if case.family == "montoya_like":
        name = "montoya-16"
        battery, consumption, speed, horizon = 16000.0, 125.0, 40.0, 10.0
        curve_shape = (0.0, 0.85, 0.95, 1.0)
        powers = (13600 / .31, 1600 / .08, 800 / .12)
        service_range = (0.5, 0.5)
    elif case.split == "physics_shift":
        name = "shift-36"
        battery, consumption, speed, horizon = 36000.0, 248.0, 46.0, 8.5
        curve_shape = (0.0, 0.45, 0.72, 0.89, 1.0)
        powers = (42000.0, 29000.0, 16500.0, 8300.0)
        service_range = (0.11, 0.52)
    elif case.index % 4 == 1:
        name = "regional-28"
        battery, consumption, speed, horizon = 28000.0, 178.0, 42.0, 8.0
        curve_shape = (0.0, 0.62, 0.83, 1.0)
        powers = (44000.0, 24000.0, 10000.0)
        service_range = (0.20, 0.46)
    else:
        name = "regional-42"
        battery, consumption, speed, horizon = 42000.0, 212.0, 45.0, 9.0
        curve_shape = (0.0, 0.55, 0.76, 0.90, 1.0)
        powers = (56000.0, 41000.0, 21000.0, 10500.0)
        service_range = (0.16, 0.36)

    range_km = battery / consumption
    ratio = (0.25, 0.48, 0.70, 0.88)[tier]
    span = range_km * ratio * rng.uniform(0.95, 1.05)
    density = (0.10, 0.13, 0.15, 0.17)[tier]
    depot_bias = "offset" if tier >= 2 and case.index % 3 == 2 else "center"
    if case.split == "dev_stress":
        span *= 1.4
        density *= 0.45
    if tier == 0:
        horizon = min(horizon, 0.94 * range_km / speed)
    geometry = ("random", "mixed", "clustered")[case.index % 3]
    placement = "pmedian_region" if case.index % 2 else "uniform"
    layout = f"{geometry}-{placement}-{depot_bias}"
    base = generate_synthetic(case.size, geometry_seed, config=SyntheticConfig(
        geometry=geometry, station_placement="uniform", density=density,
        tech_pool=("fast", "normal", "slow"), cluster_sigma=max(2.0, span * 0.08),
        depot_bias=depot_bias, layout_family="stage2", region_span=span,
    ))
    if placement == "pmedian_region":
        nodes = list(base.nodes)
        for index, (x, y) in zip(base.stations, pmedian_sites(base, span, rng), strict=True):
            nodes[index] = replace(nodes[index], x=x, y=y)
        distances = tuple(tuple(hypot(a.x - b.x, a.y - b.y) for b in nodes) for a in nodes)
    else:
        nodes = base.nodes
        distances = base.distances_km
    energy_points = tuple(soc * battery for soc in curve_shape)
    curves = {}
    for technology, scale in zip(("fast", "normal", "slow"), (1.0, 0.62, 0.36)):
        times = [0.0]
        for lo, hi, power in zip(energy_points, energy_points[1:], powers):
            times.append(times[-1] + (hi - lo) / (power * scale))
        curves[technology] = ChargingCurve(technology, tuple(times), energy_points)
    return replace(
        base,
        name=case.key,
        nodes=tuple(nodes),
        speed_kmph=speed,
        consumption_wh_per_km=consumption,
        battery_wh=battery,
        max_route_hours=horizon,
        curves=curves,
        distances_km=distances,
        travel_hours=tuple(tuple(distance / speed for distance in row) for row in distances),
        energy_wh=tuple(tuple(distance * consumption for distance in row) for row in distances),
        service_times=tuple(rng.uniform(*service_range) if n.kind == 1 else 0.0 for n in base.nodes),
    ), name, layout


def singleton_witness(instance: Instance, customer: int) -> ConcreteRoute | None:
    depot, capacity, energy = instance.depot, instance.battery_wh, instance.energy_wh
    direct = ((depot, None), (customer, None), (depot, None))
    if check_route(instance, direct, (customer,)).feasible:
        return direct
    # On the return visit, charge only enough to reach the depot.
    for station in instance.stations:
        arrival = capacity - energy[depot][station]
        round_trip = energy[station][customer] + energy[customer][station]
        if min(arrival, capacity - round_trip, capacity - energy[station][depot]) < 0:
            continue
        outbound = max(0.0, round_trip - arrival)
        inbound = max(0.0, energy[station][depot] - (arrival + outbound - round_trip))
        plan = ((depot, None), (station, outbound), (customer, None), (station, inbound), (depot, None))
        if check_route(instance, plan, (customer,)).feasible:
            return plan
    return None


def materialize(case: Case, max_attempts: int) -> tuple[Instance, dict, list[dict]]:
    attempts = []
    for attempt in range(1 if case.split == "dev_stress" else max_attempts):
        instance, profile, layout = make_instance(case, attempt)
        unresolved = [customer for customer in instance.customers if singleton_witness(instance, customer) is None]
        entry = {
            "instance_id": case.key, "split": case.split, "size": case.size, "regime": case.regime,
            "seed": case.seed, "geometry_seed": (case.seed << 5) + attempt, "index": case.index,
            "attempt": attempt, "family": case.family, "profile": profile, "layout_family": layout,
            "status": "WITNESSED" if not unresolved else "UNKNOWN", "missing_singletons": unresolved,
            "instance_sha256": fingerprint(instance),
            "geometry_sha256": digest([(n.kind, n.x, n.y) for n in instance.nodes]),
            "charging_profile_sha256": digest([(key, curve.times, curve.energies)
                                                for key, curve in sorted(instance.curves.items())]),
        }
        attempts.append(entry)
        if not unresolved:
            break
    return instance, entry, attempts


def geographic_instance(case_id: str, coordinates, battery: float, consumption: float, speed: float,
                        horizon: float, service: float, curves: dict, territory: str) -> Instance:
    """Project source coordinates into a static Euclidean metric instance."""
    nodes = tuple(Node(i, row[0], row[1], row[2], row[3]) for i, row in enumerate(coordinates))
    distances = tuple(tuple(hypot(a.x - b.x, a.y - b.y) for b in nodes) for a in nodes)
    return Instance(
        name=case_id, path=Path(f"<geo:{territory}>"), nodes=nodes, depot=0,
        customers=tuple(node.id for node in nodes if node.kind == 1),
        stations=tuple(node.id for node in nodes if node.kind == 2),
        service_times=tuple(service if node.kind == 1 else 0.0 for node in nodes),
        speed_kmph=speed, consumption_wh_per_km=consumption, battery_wh=battery,
        max_route_hours=horizon, decimals=14, curves=curves, distances_km=distances,
        travel_hours=tuple(tuple(d / speed for d in row) for row in distances),
        energy_wh=tuple(tuple(d * consumption for d in row) for row in distances),
    )
