"""Immutable CEVRP-NL inputs in kg, kWh, km, and hours."""

from bisect import bisect_right
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
import json
from math import hypot, isclose, isfinite
from struct import Struct

import numpy as np


class Kind(StrEnum):
    DEPOT = "depot"
    CUSTOMER = "customer"
    STATION = "station"


@dataclass(frozen=True, slots=True)
class Curve:
    energy_kwh: tuple[float, ...]
    cumulative_h: tuple[float, ...]

    def __post_init__(self):
        energy = tuple(self.energy_kwh)
        time = tuple(self.cumulative_h)
        object.__setattr__(self, "energy_kwh", energy)
        object.__setattr__(self, "cumulative_h", time)
        if len(energy) != len(time) or len(energy) < 2 or energy[0] != 0 or time[0] != 0:
            raise ValueError("Charging curve must start at (0, 0) and have at least two paired knots")
        if not all(map(isfinite, energy + time)):
            raise ValueError("Charging curve must be finite")
        if any(b <= a for knots in (energy, time) for a, b in zip(knots, knots[1:])):
            raise ValueError("Charging knots must be strictly increasing")
        slopes = [(v - u) / (b - a) for a, b, u, v in zip(energy, energy[1:], time, time[1:])]
        if any(not isfinite(m) or m <= 0 or not isfinite(1 / m) for m in slopes):
            raise ValueError("Charging slopes must be positive and finite")
        if any(b < a and not isclose(a, b, rel_tol=1e-12) for a, b in zip(slopes, slopes[1:])):
            raise ValueError("Cumulative charging time must be convex")

    def time_at(self, energy_kwh):
        if not isfinite(energy_kwh) or not 0 <= energy_kwh <= self.energy_kwh[-1]:
            raise ValueError("Charge state lies outside the curve")
        right = min(bisect_right(self.energy_kwh, energy_kwh), len(self.energy_kwh) - 1)
        a, b = self.energy_kwh[right - 1:right + 1]
        u, v = self.cumulative_h[right - 1:right + 1]
        return u + (v - u) * ((energy_kwh - a) / (b - a))


@dataclass(frozen=True, slots=True)
class Node:
    kind: Kind
    x_km: float
    y_km: float
    demand_kg: float = 0.0
    service_h: float = 0.0
    curve: Curve | None = None
    window_h: tuple[float, float] | None = None

    def __post_init__(self):
        object.__setattr__(self, "kind", Kind(self.kind))
        if not all(map(isfinite, (self.x_km, self.y_km, self.demand_kg, self.service_h))):
            raise ValueError("Node coordinates, demand and service must be finite")
        if self.demand_kg < 0 or self.service_h < 0:
            raise ValueError("Demand and service must be nonnegative")
        if self.kind != Kind.CUSTOMER and (self.demand_kg or self.service_h):
            raise ValueError("Demand and service belong to customers")
        if (self.kind == Kind.STATION) != isinstance(self.curve, Curve):
            raise ValueError("A charging curve is required exactly at a station")
        if self.window_h is not None:
            bounds = tuple(self.window_h)
            if self.kind != Kind.CUSTOMER or len(bounds) != 2:
                raise ValueError("Only customers may have a pair of service-start bounds")
            a, b = bounds
            if not isfinite(a) or not isfinite(b) or not 0 <= a <= b:
                raise ValueError("A service-start window must satisfy 0 <= earliest <= latest")
            object.__setattr__(self, "window_h", bounds)


@dataclass(frozen=True, slots=True)
class Euclidean:
    speed_kmph: float
    energy_kwh_per_km: float

    def __post_init__(self):
        if any(not isfinite(v) or v <= 0 for v in (self.speed_kmph, self.energy_kwh_per_km)):
            raise ValueError("Euclidean speed and consumption must be positive and finite")

    def matrices(self, nodes):
        distances = tuple(tuple(hypot(a.x_km - b.x_km, a.y_km - b.y_km) for b in nodes) for a in nodes)
        return (tuple(tuple(d / self.speed_kmph for d in row) for row in distances),
                tuple(tuple(d * self.energy_kwh_per_km for d in row) for row in distances))


def _matrix(values, count, *, positive):
    result = tuple(tuple(map(float, row)) for row in values)
    if len(result) != count or any(len(row) != count for row in result):
        raise ValueError("Arc matrix is not square with the node count")
    for i, row in enumerate(result):
        if row[i] != 0 or any(not isfinite(v) or v < 0 for v in row):
            raise ValueError("Arc matrix must be finite and nonnegative with zero diagonal")
        if positive and any(v == 0 and i != j for j, v in enumerate(row)):
            raise ValueError("Travel time must be positive between distinct nodes")
    return result


def _directed_metric(matrix):
    values = np.asarray(matrix)
    # Check every intermediary, including customers. Avoid a cubic temporary.
    for k in range(len(matrix)):
        if np.any(values > values[:, k, None] + values[k, None, :]):
            raise ValueError("Arc matrix violates the full directed triangle inequalities")


@dataclass(frozen=True, slots=True)
class Instance:
    name: str
    nodes: tuple[Node, ...]
    travel_h: tuple[tuple[float, ...], ...]
    energy_kwh: tuple[tuple[float, ...], ...]
    battery_kwh: float
    payload_kg: float
    horizon_h: float
    vehicle_cost_h: float
    mode: str
    euclidean: Euclidean | None = None
    fleet_limit: int | None = None
    customers: tuple[int, ...] = field(init=False)
    stations: tuple[int, ...] = field(init=False)

    def __post_init__(self):
        nodes = tuple(self.nodes)
        object.__setattr__(self, "nodes", nodes)
        if tuple(i for i, n in enumerate(nodes) if n.kind == Kind.DEPOT) != (0,):
            raise ValueError("Node 0 must be the only depot")
        if not self.name or any(not isfinite(v) or v <= 0
                                for v in (self.battery_kwh, self.payload_kg, self.horizon_h)):
            raise ValueError("Instance name and positive finite battery, capacity and horizon are required")
        if not isfinite(self.vehicle_cost_h) or self.vehicle_cost_h < 0:
            raise ValueError("Vehicle cost must be finite and nonnegative")
        customers = tuple(i for i, n in enumerate(nodes) if n.kind == Kind.CUSTOMER)
        stations = tuple(i for i, n in enumerate(nodes) if n.kind == Kind.STATION)
        if not customers:
            raise ValueError("At least one customer is required")
        if self.fleet_limit is not None and (type(self.fleet_limit) is not int or self.fleet_limit < 1):
            raise ValueError("A fleet limit must be a positive integer")
        if any(nodes[i].curve.energy_kwh[-1] != self.battery_kwh for i in stations):
            raise ValueError("Every curve must span exactly to battery capacity")
        if self.mode == "montoya" and (self.vehicle_cost_h or self.fleet_limit is not None or
                                        any(nodes[i].demand_kg or nodes[i].window_h for i in customers)):
            raise ValueError("Original Montoya mode requires its unlimited fleet and zero demands and vehicle cost")
        object.__setattr__(self, "customers", customers)
        object.__setattr__(self, "stations", stations)
        travel = _matrix(self.travel_h, len(nodes), positive=True)
        energy = _matrix(self.energy_kwh, len(nodes), positive=False)
        object.__setattr__(self, "travel_h", travel)
        object.__setattr__(self, "energy_kwh", energy)
        if self.euclidean is None:
            _directed_metric(travel)
            _directed_metric(energy)
        else:
            # Original XML computes Wh first. The explicitly converted matrix
            # can differ from geometric kWh by ordinary floating-point rounding.
            expected_travel, expected_energy = self.euclidean.matrices(nodes)
            if travel != expected_travel or any(
                not isclose(a, b, rel_tol=5e-16, abs_tol=0)
                for row, expected in zip(energy, expected_energy, strict=True)
                for a, b in zip(row, expected, strict=True)
            ):
                raise ValueError("Arc matrices disagree with the stated Euclidean construction")

    @classmethod
    def from_points(cls, name, nodes, *, physics, battery_kwh, payload_kg, horizon_h,
                    vehicle_cost_h=0.5, mode="synthetic", fleet_limit=None):
        nodes = tuple(nodes)
        travel, energy = physics.matrices(nodes)
        return cls(name, nodes, travel, energy, battery_kwh, payload_kg, horizon_h,
                   vehicle_cost_h, mode, physics, fleet_limit)

    def fingerprint(self):
        """Hash physical and economic inputs independently of file paths and case names."""
        metadata = [self.battery_kwh, self.payload_kg, self.horizon_h, self.vehicle_cost_h,
                    [(n.kind, n.x_km, n.y_km, n.demand_kg, n.service_h,
                      None if n.curve is None else (n.curve.energy_kwh, n.curve.cumulative_h)) for n in self.nodes]]
        windows = [n.window_h for n in self.nodes]
        if self.fleet_limit is not None or any(windows):
            metadata.append([self.fleet_limit, windows])
        checksum = sha256(json.dumps(metadata, separators=(",", ":"), allow_nan=False).encode())
        pack = Struct(f"!{len(self.nodes)}d").pack
        for matrix in (self.travel_h, self.energy_kwh):
            for row in matrix:
                checksum.update(pack(*row))
        return checksum.hexdigest()

    def charging_unnecessary_under_horizon(self):
        limit = max(e / t for i, (energy, travel) in enumerate(zip(self.energy_kwh, self.travel_h, strict=True))
                    for j, (e, t) in enumerate(zip(energy, travel, strict=True)) if i != j)
        return limit * self.horizon_h < self.battery_kwh
