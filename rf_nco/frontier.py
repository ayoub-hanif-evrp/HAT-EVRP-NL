"""Continuous at-least-energy frontiers with reconstructible charging plans."""

from collections import OrderedDict, deque
from dataclasses import dataclass
from math import fsum, inf
from time import perf_counter

from . import _pwl
from ._pwl import Piece
from .charging import FixedOrderResult, Status
from .validate import ENERGY_TOL_KWH, TIME_TOL_H, InvalidPlan, Stop, validate_prefix, validate_route


@dataclass(frozen=True, slots=True)
class _Origin:
    battery: float


@dataclass(frozen=True, slots=True)
class _Travel:
    parent: Piece
    energy: float
    node: int


@dataclass(frozen=True, slots=True)
class _Charge:
    parent: Piece
    arrival_threshold: float


@dataclass(frozen=True, slots=True)
class Frontier:
    fingerprint: str
    order: tuple[int, ...]
    pieces: tuple[Piece, ...]

    def minimum_time(self, energy_kwh):
        piece = _pwl.at(self.pieces, energy_kwh)
        return inf if piece is None else piece.at(energy_kwh)

    def witness(self, energy_kwh):
        piece = _pwl.at(self.pieces, energy_kwh)
        if piece is None:
            return None
        return _reconstruct(piece, energy_kwh)


@dataclass(frozen=True, slots=True)
class FrontierCounters:
    relaxations: int = 0
    station_updates: int = 0
    peak_pieces: int = 0
    cache_hit: bool = False


@dataclass(frozen=True, slots=True)
class FrontierResult:
    status: Status
    frontier: Frontier | None = None
    counters: FrontierCounters = FrontierCounters()
    reason: str = ""


def _reconstruct(piece, energy):
    reverse = []
    trace = piece.trace
    while not isinstance(trace, _Origin):
        reverse.append((trace, energy))
        if isinstance(trace, _Travel):
            # Inverting a rounded subtraction can overshoot an endpoint by one ulp.
            energy = min(trace.parent.hi, max(trace.parent.lo, energy + trace.energy))
        else:
            energy = trace.arrival_threshold
        trace = trace.parent.trace
    soc = trace.battery
    stops = [Stop(0)]
    for step, requested in reversed(reverse):
        if isinstance(step, _Travel):
            soc = max(0.0, soc - step.energy)
            stops.append(Stop(step.node))
        else:
            amount = max(0.0, requested - soc)
            soc += amount
            stop = stops[-1]
            stops[-1] = Stop(stop.node, stop.charge_kwh + amount)
    return tuple(stops), soc


def _travel(pieces, energy, duration, node, horizon):
    arrivals = []
    for piece in pieces:
        if piece.hi < energy:
            continue
        lo = max(piece.lo, energy)
        shifted = Piece(lo - energy, piece.hi - energy, piece.at(lo) + duration,
                        piece.time_hi + duration, _Travel(piece, energy, node)).within(horizon)
        if shifted is not None:
            arrivals.append(shifted)
    return tuple(arrivals)


def _service(pieces, earliest, service):
    """Map an already deadline-filtered arrival envelope through waiting and service."""
    result = []
    for p in pieces:
        if p.time_lo < earliest < p.time_hi:
            cross = p.lo + (p.hi - p.lo) * ((earliest - p.time_lo) / (p.time_hi - p.time_lo))
            if p.lo < cross < p.hi:
                result.append(Piece(p.lo, cross, earliest + service, earliest + service, p.trace))
                result.append(Piece(cross, p.hi, earliest + service, p.time_hi + service, p.trace))
                continue
        result.append(Piece(p.lo, p.hi, max(earliest, p.time_lo) + service,
                            max(earliest, p.time_hi) + service, p.trace))
    return tuple(result)


def _charge(pieces, curve, horizon):
    # On an affine interval of V(x)-F(x) its minimum over x<=y is at
    # a fixed endpoint or x=y. The latter is already one of the input pieces.
    endpoints = {}
    for piece in pieces:
        points = (piece.lo, *(x for x in curve.energy_kwh if piece.lo < x < piece.hi), piece.hi)
        for x in points:
            offset = piece.at(x) - curve.time_at(x)
            if x not in endpoints or offset < endpoints[x][0]:
                endpoints[x] = offset, piece
    improved = []
    best = inf
    for x, (offset, piece) in sorted(endpoints.items()):
        if offset < best:
            improved.append((x, offset, _Charge(piece, x)))
            best = offset
    generated = []
    for index, (start, offset, trace) in enumerate(improved):
        end = improved[index + 1][0] if index + 1 < len(improved) else curve.energy_kwh[-1]
        points = (start, *(k for k in curve.energy_kwh if start < k < end), end)
        for lo, hi in zip(points, points[1:]):
            charged = Piece(lo, hi, curve.time_at(lo) + offset, curve.time_at(hi) + offset, trace).within(horizon)
            if charged is not None:
                generated.append(charged)
    return _pwl.overlay(pieces, tuple(generated))[0]


class FrontierEngine:
    """FIFO station relaxations and per-instance immutable prefix reuse."""

    def __init__(self, instance, *, cache_capacity=128):
        if cache_capacity < 0:
            raise ValueError("Cache size must be nonnegative")
        self.instance = instance
        self.fingerprint = instance.fingerprint()
        self.cache_capacity = cache_capacity
        self._cache = OrderedDict()
        self._closed = OrderedDict()
        # Keep clipped TW endpoint witnesses a rounding margin inside the independent validator.
        self._clock_slack = TIME_TOL_H - (1e-11 if any(n.window_h is not None for n in instance.nodes) else 0.0)
        self._horizon = instance.horizon_h + self._clock_slack
        self._station_arcs = tuple(tuple(s for s in instance.stations if s != i
                                         and instance.energy_kwh[i][s] <= instance.battery_kwh
                                         and instance.travel_h[i][s] <= self._horizon)
                                   for i in range(len(instance.nodes)))

    def initial_frontier(self):
        battery = self.instance.battery_kwh
        return Frontier(self.fingerprint, (), (Piece(0.0, battery, 0.0, 0.0, _Origin(battery)),))

    def _belongs(self, frontier):
        return isinstance(frontier, Frontier) and frontier.fingerprint == self.fingerprint

    def extend(self, frontier, customer, *, deadline=None):
        if not self._belongs(frontier) or customer not in self.instance.customers or customer in frontier.order:
            return FrontierResult(Status.ERROR, reason="Invalid instance or next customer")
        order = (*frontier.order, customer)
        if fsum(self.instance.nodes[c].demand_kg for c in order) > self.instance.payload_kg:
            return FrontierResult(Status.PROVEN_INFEASIBLE, reason="Payload capacity exceeded")
        if order in self._cache:
            result = self._cache[order]
            self._cache.move_to_end(order)
            return FrontierResult(Status.FEASIBLE, result, FrontierCounters(cache_hit=True))
        pieces, counters, timed_out = self._gap(frontier, customer, deadline)
        if timed_out:
            return FrontierResult(Status.TIMEOUT, counters=counters, reason="Station relaxation deadline")
        if not pieces:
            return FrontierResult(Status.PROVEN_INFEASIBLE, counters=counters, reason="No reachable open state")
        result = Frontier(self.fingerprint, order, pieces)
        try:
            plan, _ = result.witness(0.0)
            self._verify_open(plan, result.minimum_time(0.0), 0.0, order=order)
        except (InvalidPlan, TypeError) as error:
            return FrontierResult(Status.ERROR, counters=counters, reason=str(error))
        if self.cache_capacity:
            self._cache[order] = result
            if len(self._cache) > self.cache_capacity:
                self._cache.popitem(last=False)
        return FrontierResult(Status.FEASIBLE, result, counters)

    def close(self, frontier, *, deadline=None):
        if not self._belongs(frontier) or not frontier.order:
            return FixedOrderResult(Status.ERROR, reason="Closing requires a nonempty compatible prefix")
        if deadline is not None and perf_counter() >= deadline:
            return FixedOrderResult(Status.TIMEOUT, reason="Closure deadline")
        if frontier.order in self._closed:
            self._closed.move_to_end(frontier.order)
            return self._closed[frontier.order]
        result = self._close(frontier, deadline)
        self._remember_closed(frontier.order, result)
        return result

    def _close(self, frontier, deadline):
        pieces, _, timed_out = self._gap(frontier, 0, deadline)
        if timed_out:
            return FixedOrderResult(Status.TIMEOUT, reason="Station relaxation deadline")
        winner = _pwl.at(pieces, 0.0)
        if winner is None:
            return FixedOrderResult(Status.PROVEN_INFEASIBLE, reason="No feasible return to depot")
        stops, _ = _reconstruct(winner, 0.0)
        try:
            checked = validate_route(self.instance, stops, order=frontier.order)
        except InvalidPlan as error:
            return FixedOrderResult(Status.ERROR, reason=str(error))
        if abs(checked.duration_h - winner.at(0.0)) > TIME_TOL_H:
            return FixedOrderResult(Status.ERROR, reason="Frontier duration and independent simulator disagree")
        return FixedOrderResult(Status.FEASIBLE, stops, checked.duration_h)

    def solve(self, order, *, deadline=None):
        """Find minimum-duration closure for a fixed customer order."""
        order = tuple(order)
        i = self.instance
        if not order or len(order) != len(set(order)) or not set(order) <= set(i.customers):
            return FixedOrderResult(Status.ERROR, reason="Expected distinct valid customers")
        if deadline is not None and perf_counter() >= deadline:
            return FixedOrderResult(Status.TIMEOUT, reason="Fixed-order deadline")
        if order in self._closed:
            self._closed.move_to_end(order)
            return self._closed[order]
        result = self._solve(order, deadline)
        self._remember_closed(order, result)
        return result

    def _remember_closed(self, order, result):
        if self.cache_capacity and result.status in (Status.FEASIBLE, Status.PROVEN_INFEASIBLE):
            self._closed[order] = result
            self._closed.move_to_end(order)
            if len(self._closed) > self.cache_capacity:
                self._closed.popitem(last=False)

    def lower_bound(self, order):
        """Earliest direct schedule, ignoring battery and retaining hard windows."""
        i = self.instance
        elapsed = 0.0
        source = 0
        for target in (*order, 0):
            node = i.nodes[target]
            elapsed += i.travel_h[source][target]
            if node.window_h is not None:
                a, b = node.window_h
                if elapsed > b + TIME_TOL_H:
                    return inf
                elapsed = max(a, elapsed)
            elapsed += node.service_h
            source = target
        return elapsed

    def _solve(self, order, deadline):
        i = self.instance
        if fsum(i.nodes[j].demand_kg for j in order) > i.payload_kg or self.lower_bound(order) > self._horizon:
            return FixedOrderResult(Status.PROVEN_INFEASIBLE, reason="Capacity or direct clock bound")
        direct = (0, *order, 0)
        if fsum(i.energy_kwh[a][b] for a, b in zip(direct, direct[1:])) <= i.battery_kwh:
            stops = tuple(Stop(j) for j in direct)
            try:
                check = validate_route(i, stops, order=order)
            except InvalidPlan:
                pass
            else:
                return FixedOrderResult(Status.FEASIBLE, stops, check.duration_h)
        frontier = self.initial_frontier()
        for customer in order:
            appended = self.extend(frontier, customer, deadline=deadline)
            if appended.status != Status.FEASIBLE:
                return FixedOrderResult(appended.status, reason=appended.reason)
            frontier = appended.frontier
        return self.close(frontier, deadline=deadline)

    def _verify_open(self, stops, elapsed, threshold, *, order=None):
        checked = validate_prefix(self.instance, stops, order=order)
        if abs(checked.duration_h - elapsed) > TIME_TOL_H or checked.departure_kwh[-1] + ENERGY_TOL_KWH < threshold:
            raise InvalidPlan("Open witness disagrees with its time or SOC")

    def _gap(self, frontier, target, deadline, *, arrival_only=False):
        instance = self.instance
        source = frontier.order[-1] if frontier.order else 0
        if deadline is not None and perf_counter() >= deadline:
            return (), FrontierCounters(), True

        node = instance.nodes[target]
        target_window = None if arrival_only else node.window_h
        target_service = 0.0 if arrival_only else node.service_h
        opening, latest = target_window if target_window is not None else (0.0, self._horizon)
        arrival_bound = min(latest + self._clock_slack, self._horizon - target_service)

        def travel(pieces, a, b, horizon=None):
            energy, time = instance.energy_kwh[a][b], instance.travel_h[a][b]
            if b == target and target_window is not None:
                return _service(_travel(pieces, energy, time, b, arrival_bound), opening, target_service)
            return _travel(pieces, energy, time + (target_service if b == target else instance.nodes[b].service_h),
                           b, self._horizon if horizon is None else horizon)

        result = travel(frontier.pieces, source, target)
        relaxations, updates, peak = 1, 0, len(result)
        arrival = frontier.minimum_time(0.0) + instance.travel_h[source][target]
        earliest = max(opening, arrival) + target_service
        if arrival > arrival_bound or earliest > self._horizon:
            return (), FrontierCounters(relaxations, updates, peak), False
        if target == 0 and result and _pwl.at(result, 0.0).at(0.0) == earliest:
            return result, FrontierCounters(relaxations, updates, peak), False
        arrivals = {}
        queued = set()
        work = deque()

        def relax(pieces, origin):
            nonlocal relaxations, updates, peak
            for station in self._station_arcs[origin]:
                relaxations += 1
                remaining_h = arrival_bound - instance.travel_h[station][target]
                incoming = travel(pieces, origin, station, remaining_h)
                combined, changed = _pwl.overlay(arrivals.get(station, ()), incoming)
                if changed:
                    arrivals[station] = combined
                    peak = max(peak, len(combined))
                    updates += 1
                    if station not in queued:
                        work.append(station)
                        queued.add(station)

        relax(frontier.pieces, source)
        while work:
            if deadline is not None and perf_counter() >= deadline:
                return (), FrontierCounters(relaxations, updates, peak), True
            station = work.popleft()
            queued.remove(station)
            departures = _charge(arrivals[station], instance.nodes[station].curve, self._horizon)
            peak = max(peak, len(departures))
            relaxations += 1
            result, _ = _pwl.overlay(result, travel(departures, station, target))
            peak = max(peak, len(result))
            relax(departures, station)
        if deadline is not None and perf_counter() >= deadline:
            return (), FrontierCounters(relaxations, updates, peak), True
        return result, FrontierCounters(relaxations, updates, peak), False
