"""Lower bounds and analytical rank scores for the audited physical model."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import fsum, inf, nextafter

from .charging import FixedRouteOracle, ROUTE_TOLERANCE


@dataclass(frozen=True)
class RouteBound:
    travel_h: float
    service_h: float
    energy_wh: float
    deficit_wh: float
    lower_h: float
    station_detour_h: float


class Bounds:
    """Derive bounds from the same validated instance snapshot as the oracle."""

    def __init__(self, oracle: FixedRouteOracle):
        self.instance = oracle.instance
        instance = self.instance
        self.power_by_station = {}
        for station in instance.stations:
            curve = instance.curves[instance.nodes[station].station_type]
            self.power_by_station[station] = max(
                (q1 - q0) / (t1 - t0)
                for q0, q1, t0, t1 in zip(curve.energies, curve.energies[1:],
                                          curve.times, curve.times[1:])
            )
        self.max_power = max(self.power_by_station.values(), default=0.0)
        self.measure = lru_cache(maxsize=32768)(self._measure)
        self.station_access = lru_cache(maxsize=32768)(self._station_access)

    def _measure(self, route: tuple[int, ...], with_access: bool = False) -> RouteBound:
        instance = self.instance
        nodes = (instance.depot, *route, instance.depot)
        arcs = tuple(zip(nodes, nodes[1:]))
        travel = fsum(instance.travel_hours[i][j] for i, j in arcs)
        energy = fsum(instance.energy_wh[i][j] for i, j in arcs)
        service = fsum(instance.service_times[i] for i in route)
        deficit = max(0.0, energy - instance.battery_wh)
        if self.max_power:
            lower = nextafter(travel + service + deficit / self.max_power, -inf)
        elif deficit > ROUTE_TOLERANCE:
            lower = inf
        else:
            lower = nextafter(travel + service, -inf)
        access = 0.0
        if with_access and deficit > ROUTE_TOLERANCE:
            access = min((self.station_access(i, j) for i, j in arcs), default=inf)
        return RouteBound(travel, service, energy, deficit, lower, access)

    def _station_access(self, i: int, j: int) -> float:
        """Heuristic single-station detour and relative-speed penalty in hours."""
        instance = self.instance
        time = instance.travel_hours
        energy = instance.energy_wh
        return min((
            max(0.0, time[i][s] + time[s][j] - time[i][j])
            + 0.1 * (1 - self.power_by_station[s] / self.max_power)
            for s in instance.stations
            if max(energy[i][s], energy[s][j]) <= instance.battery_wh
        ), default=inf)

    def impossible(self, metrics: tuple[RouteBound, ...]) -> bool:
        return any(bound.lower_h > self.instance.max_route_hours + ROUTE_TOLERANCE
                   for bound in metrics)

    @staticmethod
    def cannot_improve(metrics: tuple[RouteBound, ...], old_cost: float, improvement: float) -> bool:
        margin = ROUTE_TOLERANCE * (len(metrics) + 1)
        return fsum(bound.lower_h for bound in metrics) > old_cost - improvement + margin

    def charging_priority(self, metrics: tuple[RouteBound, ...], old_cost: float) -> float:
        return fsum(bound.lower_h + min(1.0, bound.station_detour_h) for bound in metrics) - old_cost
