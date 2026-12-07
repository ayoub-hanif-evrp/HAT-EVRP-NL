"""Seeded v3 input generation and constructive singleton certificates."""

from dataclasses import dataclass
from math import fsum, hypot
import random

from .instance import Curve, Euclidean, Instance, Kind, Node
from .validate import InvalidPlan, Stop, validate_route


@dataclass(frozen=True, slots=True)
class Case:
    split: str
    size: int
    regime: str
    index: int
    seed: int
    profile: str
    locked: bool

    @property
    def name(self):
        return f"v3-{self.split}-{self.size}-{self.regime}-{self.seed}"


def cases(config):
    for split, policy in config["splits"].items():
        for si, size in enumerate(policy["sizes"]):
            for ri, regime in enumerate(config["regimes"]):
                count = policy.get("high80", policy["per_cell"]) if (size, regime) == (80, "high") else policy["per_cell"]
                for i in range(count):
                    yield Case(split, size, regime, i, policy["namespace"] + 10000 * si + 1000 * ri + i,
                               policy["profiles"][i % len(policy["profiles"])], policy["locked"])


def _curve(profile, battery, power, rng, technology):
    knots = [0.0] + [t + rng.uniform(-0.016, 0.016) for t in profile["knots"][1:-1]] + [1.0]
    energy = tuple(battery * t for t in knots)
    if technology == "early":
        fractions = [f * (1.03 - 0.58 * i / (len(energy) - 2))
                     for i, f in enumerate(profile["power_fractions"])]
    else:
        fractions = [f * (0.76 + 0.17 * i / (len(energy) - 2))
                     for i, f in enumerate(profile["power_fractions"])]
    times = [0.0]
    jitter = rng.uniform(0.75, 1.0)
    for a, b, fraction in zip(energy, energy[1:], fractions):
        times.append(times[-1] + (b - a) / (power * min(1.0, fraction) * jitter))
    return Curve(energy, tuple(times))


def materialize(case, attempt, config):
    # Separate, invertible seed namespace for individual layout attempts.
    geometry_seed = case.seed * 32 + attempt
    rng = random.Random(geometry_seed)
    profile = config["profiles"][case.profile]
    scenario = config["regimes"][case.regime]
    draw = lambda name: rng.uniform(*profile[name])
    battery = draw("battery_kwh")
    consumption = draw("kwh_per_km")
    speed = draw("speed_kmph")
    payload = round(draw("payload_kg") * (0.68 if case.index % 2 else 1), 2)
    power = draw("max_kw")
    nominal_range = battery / consumption
    span = nominal_range * rng.uniform(*scenario["span_to_range"])
    stress = case.split == "stress"
    if stress and case.regime == "high":
        span *= rng.uniform(1.04, 1.56)
    horizon = rng.uniform(0.72, 0.90) * nominal_range / speed if case.regime == "no_charge" else rng.uniform(7.5, 9.5)
    if stress:
        horizon *= rng.uniform(0.58, 1.0)
    dx = span * scenario["depot_offset"]
    nodes = [Node(Kind.DEPOT, rng.uniform(-dx, dx), rng.uniform(-dx, dx))]
    cluster = case.index % 3 != 0
    centers = [(rng.uniform(-span / 3, span / 3), rng.uniform(-span / 3, span / 3)) for _ in range(4)]
    for i in range(case.size):
        if cluster:
            x, y = centers[i % len(centers)]
            x = max(-span / 2, min(span / 2, rng.gauss(x, 0.11 * span)))
            y = max(-span / 2, min(span / 2, rng.gauss(y, 0.11 * span)))
        else:
            x, y = rng.uniform(-span / 2, span / 2), rng.uniform(-span / 2, span / 2)
        demand = rng.triangular(12, 145 if case.index % 2 else 100, 42)
        if stress and case.index % 5 == 0:
            demand *= rng.uniform(2, 5)
        service = 0.04 + 0.00046 * demand + rng.uniform(0, 0.035)
        nodes.append(Node(Kind.CUSTOMER, x, y, round(demand, 3), service))
    station_count = max(3, round(case.size * rng.uniform(*scenario["stations_per_customer"])))
    for i in range(station_count):
        if i % 2:
            anchor = nodes[1 + rng.randrange(case.size)]
            x, y = anchor.x_km + rng.uniform(-span / 10, span / 10), anchor.y_km + rng.uniform(-span / 10, span / 10)
        else:
            x, y = rng.uniform(-span / 2, span / 2), rng.uniform(-span / 2, span / 2)
        nodes.append(Node(Kind.STATION, x, y, curve=_curve(profile, battery, power, rng, "early" if i % 2 else "late")))
    instance = Instance.from_points(case.name, nodes, physics=Euclidean(speed, consumption),
                                    battery_kwh=battery, payload_kg=payload, horizon_h=horizon,
                                    vehicle_cost_h=config["vehicle_cost_h"])
    if case.regime == "no_charge" and not instance.charging_unnecessary_under_horizon():
        raise ValueError(f"Invalid no-charge control: {case.name}")
    return instance, geometry_seed


def _checked_route(instance, candidate):
    try:
        validate_route(instance, candidate)
    except InvalidPlan:
        return None
    return candidate


def singleton(instance, customer):
    """Direct or one repeated station. Failure is unresolved, not a certificate."""
    if instance.nodes[customer].demand_kg > instance.payload_kg:
        return None
    e = instance.energy_kwh
    if e[0][customer] + e[customer][0] <= instance.battery_kwh:
        direct = _checked_route(instance, (Stop(0), Stop(customer), Stop(0)))
        if direct is not None:
            return direct
    for station in sorted(instance.stations, key=lambda s: (instance.travel_h[customer][s], s)):
        start_soc = instance.battery_kwh - e[0][station]
        loop = e[station][customer] + e[customer][station]
        if min(start_soc, instance.battery_kwh - max(loop, e[station][0])) < 0:
            continue
        first = max(0, loop - start_soc)
        second = max(0, e[station][0] - max(0, start_soc + first - loop))
        route = _checked_route(instance, (Stop(0), Stop(station, first), Stop(customer),
                                           Stop(station, second), Stop(0)))
        if route is not None:
            return route
    return None


def capacity_tightness(instance):
    customers = instance.customers
    return fsum(instance.nodes[c].demand_kg for c in customers) / (len(customers) * instance.payload_kg)


def geometry_span_km(instance):
    xs, ys = [n.x_km for n in instance.nodes], [n.y_km for n in instance.nodes]
    return hypot(max(xs) - min(xs), max(ys) - min(ys))
