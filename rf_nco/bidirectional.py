"""Nonlinear suffix compatibility via a reflected view of the exact station relaxation."""

from collections import OrderedDict
from dataclasses import dataclass
from math import fsum, inf
from time import perf_counter

from .charging import FixedOrderResult, Status
from .frontier import FrontierEngine
from .instance import Curve, Instance, Kind
from .validate import TIME_TOL_H


@dataclass(frozen=True, slots=True)
class ReflectedCurve:
    original: Curve
    battery: float
    energy_kwh: tuple[float, ...]

    def time_at(self, q):
        return self.original.cumulative_h[-1]-self.original.time_at(self.battery-q)


@dataclass(frozen=True, slots=True)
class ReverseNode:
    kind: Kind
    demand_kg: float
    service_h: float
    window_h: tuple[float, float] | None
    curve: ReflectedCurve | None


class ReverseView:
    """Private complemented coordinates, for which a station curve can be concave."""

    def __init__(self, original: Instance):
        self.original = original
        self.battery_kwh = original.battery_kwh
        self.horizon_h = original.horizon_h
        self.payload_kg = original.payload_kg
        self.customers = original.customers
        self.stations = original.stations
        self.travel_h = tuple(zip(*original.travel_h, strict=True))
        self.energy_kwh = tuple(zip(*original.energy_kwh, strict=True))
        H, B = self.horizon_h, self.battery_kwh
        nodes = []
        for node in original.nodes:
            window = None
            if node.kind == Kind.CUSTOMER:
                a, b = node.window_h or (0.0, H)
                window = (max(0.0, H-b-node.service_h), H-a-node.service_h)
            curve = ReflectedCurve(node.curve, B, tuple(B-q for q in reversed(node.curve.energy_kwh))) if node.curve else None
            nodes.append(ReverseNode(node.kind, node.demand_kg, node.service_h, window, curve))
        self.nodes = tuple(nodes)

    def fingerprint(self):
        return "reverse:"+self.original.fingerprint()


@dataclass(frozen=True, slots=True)
class Join:
    status: Status
    slack_h: float | None = None
    junction_kwh: float | None = None
    forward_pieces: int = 0
    backward_pieces: int = 0
    reason: str = ""


def _minimum_merge(forward, reflected, battery):
    best = (inf, None)
    for x in forward:
        for y in reflected:
            lo, hi = max(x.lo,battery-y.hi), min(x.hi,battery-y.lo)
            if lo > hi:
                continue
            for q in (lo, hi):
                u = min(y.hi,max(y.lo,battery-q))
                value = x.at(q)+y.at(u)
                if value < best[0]:
                    best = value,q
    return best


class Bidirectional:
    def __init__(self, instance, *, forward=None, guard_h=4*TIME_TOL_H):
        self.i = instance
        self.forward = forward or FrontierEngine(instance, cache_capacity=1024)
        self.reverse = FrontierEngine(ReverseView(instance), cache_capacity=1024)
        self.guard_h = guard_h
        self._cache_gap = OrderedDict()

    def backward_pieces(self, suffix, junction, *, deadline=None):
        if deadline is not None and perf_counter() >= deadline:
            return Status.TIMEOUT, (), "Backward budget exhausted"
        key = tuple(suffix), junction
        if key in self._cache_gap:
            self._cache_gap.move_to_end(key)
            return self._cache_gap[key]
        result = self._backward_uncached(*key, deadline)
        if result[0] in (Status.FEASIBLE, Status.PROVEN_INFEASIBLE):
            self._cache_gap[key] = result
            if len(self._cache_gap) > 2048:
                self._cache_gap.popitem(last=False)
        return result

    def _backward_uncached(self, suffix, junction, deadline=None):
        frontier = self.reverse.initial_frontier()
        for customer in reversed(suffix):
            step = self.reverse.extend(frontier, customer, deadline=deadline)
            if step.status != Status.FEASIBLE:
                return step.status, (), step.reason
            frontier = step.frontier
        # Junction is the forward departure from j, before crossing j's reversed service.
        pieces, _, timeout = self.reverse._gap(frontier, junction, deadline, arrival_only=True)
        if timeout:
            return Status.TIMEOUT, (), "Backward station-relaxation budget"
        return Status.FEASIBLE if pieces else Status.PROVEN_INFEASIBLE, pieces, ""

    def forward_prefix(self, prefix, *, deadline=None):
        frontier = self.forward.initial_frontier()
        for customer in prefix:
            step = self.forward.extend(frontier, customer, deadline=deadline)
            if step.status != Status.FEASIBLE:
                return step.status, None, step.reason
            frontier = step.frontier
        return Status.FEASIBLE, frontier, ""

    def compatibility(self, prefix, customer, suffix, *, deadline=None):
        route = (*prefix, customer, *suffix)
        if len(set(route)) != len(route) or not set(route) <= set(self.i.customers):
            return Join(Status.ERROR, reason="Insertion expects distinct valid customers")
        if fsum(self.i.nodes[j].demand_kg for j in route) > self.i.payload_kg:
            return Join(Status.PROVEN_INFEASIBLE, reason="Payload capacity exceeded")
        if deadline is not None and perf_counter() >= deadline:
            return Join(Status.TIMEOUT, reason="Insertion budget exhausted")
        status, front, detail = self.forward_prefix((*prefix, customer), deadline=deadline)
        if status != Status.FEASIBLE:
            return Join(status, reason=detail)
        status, back, detail = self.backward_pieces(suffix, customer, deadline=deadline)
        if status != Status.FEASIBLE:
            return Join(status, forward_pieces=len(front.pieces), reason=detail)
        value, energy = _minimum_merge(front.pieces, back, self.i.battery_kwh)
        # A touching SOC domain can be separated by ulps under opposite arc additions.
        if energy is None:
            gap = self.i.battery_kwh-max(p.hi for p in front.pieces)-max(p.hi for p in back)
            status = Status.PROVEN_INFEASIBLE if gap > 1e-9 else Status.UNKNOWN
            return Join(status, forward_pieces=len(front.pieces), backward_pieces=len(back), reason="Disjoint SOC domains")
        slack = self.i.horizon_h-value
        if slack > self.guard_h:
            status = Status.FEASIBLE
        elif slack < -self.guard_h:
            status = Status.PROVEN_INFEASIBLE
        else:
            status = Status.UNKNOWN
        return Join(status, slack, energy, len(front.pieces), len(back))

    def evaluate(self, prefix, customer, suffix, *, deadline=None):
        """Price the inserted route. The suffix join bounds feasibility only."""
        check = self.compatibility(prefix, customer, suffix, deadline=deadline)
        if check.status in (Status.PROVEN_INFEASIBLE, Status.TIMEOUT, Status.ERROR):
            return check, FixedOrderResult(check.status, reason=check.reason)
        return check, self.forward.solve((*prefix, customer, *suffix), deadline=deadline)

    def delta_hours(self, prefix, customer, suffix, *, deadline=None):
        old = (*prefix, *suffix)
        before = self.forward.solve(old, deadline=deadline) if old else None
        if before is not None and before.status != Status.FEASIBLE:
            return Join(before.status, reason=before.reason), before, None
        check, after = self.evaluate(prefix, customer, suffix, deadline=deadline)
        delta = None
        if after.status == Status.FEASIBLE:
            delta = after.duration_h-before.duration_h if before else after.duration_h+self.i.vehicle_cost_h
        return check, after, delta
