"""Fixed-order reference boundary. Active callers use kWh and hours."""

from dataclasses import dataclass
from enum import StrEnum
from math import fsum, hypot, isclose
from pathlib import Path

from ._legacy.charging import FixedRouteOracle, OracleStatus
from ._legacy.data import ChargingCurve, Instance as WhInstance, Node as WhNode
from .instance import Instance, Kind
from .validate import InvalidPlan, Stop, TIME_TOL_H, validate_route


class Status(StrEnum):
    FEASIBLE = "FEASIBLE"
    PROVEN_INFEASIBLE = "PROVEN_INFEASIBLE"
    UNKNOWN = "UNKNOWN"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"


@dataclass(frozen=True, slots=True)
class FixedOrderResult:
    status: Status
    stops: tuple[Stop, ...] | None = None
    duration_h: float | None = None
    reason: str = ""


def legacy_view(instance):
    kinds = {Kind.DEPOT: 0, Kind.CUSTOMER: 1, Kind.STATION: 2}
    stations = {}
    curves = {}
    for i in instance.stations:
        curve = instance.nodes[i].curve
        # Merge identical physical curves by equality, even if they belong to different stations.
        stations[i] = curves.setdefault(curve, f"curve-{len(curves)}")
    nodes = tuple(WhNode(i, kinds[n.kind], n.x_km, n.y_km, stations.get(i))
                  for i, n in enumerate(instance.nodes))
    distances = tuple(tuple(hypot(a.x - b.x, a.y - b.y) for b in nodes) for a in nodes)
    speed = instance.euclidean.speed_kmph if instance.euclidean else 1.0
    wh_per_km = instance.euclidean.energy_kwh_per_km * 1000 if instance.euclidean else 1.0
    if instance.euclidean:
        # Retain the original reference's distance-times-Wh construction.
        energy = tuple(tuple(d * wh_per_km for d in row) for row in distances)
    else:
        energy = tuple(tuple(v * 1000 for v in row) for row in instance.energy_kwh)
    curve_map = {key: ChargingCurve(key, curve.cumulative_h, tuple(q * 1000 for q in curve.energy_kwh))
                 for curve, key in curves.items()}
    return WhInstance(instance.name, Path(instance.name), nodes, 0, instance.customers, instance.stations,
                      tuple(node.service_h for node in instance.nodes), speed, wh_per_km,
                      instance.battery_kwh * 1000, instance.horizon_h, 12,
                      curve_map, distances, instance.travel_h, energy)


class FixedOrderReference:
    def __init__(self, instance: Instance, *, fast_path=True, prepared=False, cache_misses=True):
        if any(instance.nodes[j].window_h is not None for j in instance.customers):
            raise ValueError("The legacy fixed-order evaluator requires a no-window instance")
        self.instance = instance
        self._oracle = FixedRouteOracle(legacy_view(instance), fast_path=fast_path,prepared=prepared,
                                       cache_misses=cache_misses)

    def solve(self, order, *, deadline=None):
        order = tuple(order)
        if not order or len(order) != len(set(order)) or not set(order) <= set(self.instance.customers):
            return FixedOrderResult(Status.ERROR, reason="Expected distinct valid customers")
        if fsum(self.instance.nodes[c].demand_kg for c in order) > self.instance.payload_kg:
            return FixedOrderResult(Status.PROVEN_INFEASIBLE, reason="Payload capacity exceeded")
        result = self._oracle.solve(order, deadline=deadline)
        if not result.feasible:
            # The legacy kernel's search does not supply a v3 open-frontier
            # certificate. Until its supported domain is audited, keep misses unresolved.
            status = Status.TIMEOUT if result.status == OracleStatus.TIMEOUT else (
                Status.ERROR if result.status == OracleStatus.ERROR else Status.UNKNOWN)
            return FixedOrderResult(status, reason=result.reason)
        stops = tuple(Stop(node, max(0.0, (charge or 0.0) / 1000)) for node, charge in result.stops)
        try:
            checked = validate_route(self.instance, stops, order=order)
        except InvalidPlan as error:
            return FixedOrderResult(Status.ERROR, reason=str(error))
        if not isclose(checked.duration_h, result.duration_hours, rel_tol=0, abs_tol=TIME_TOL_H):
            return FixedOrderResult(Status.ERROR, reason="Legacy route duration and independent simulator disagree")
        return FixedOrderResult(Status.FEASIBLE, stops, checked.duration_h)
