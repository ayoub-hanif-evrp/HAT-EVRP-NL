"""Exact benchmark charging interpolation, fixed-route oracle, and checker."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter, OrderedDict
from dataclasses import dataclass, replace
from enum import StrEnum
from hashlib import sha256
from importlib.metadata import version
import json
import math
from struct import Struct
from time import perf_counter
from types import MappingProxyType

from .data import ChargingCurve, Instance, validate_charging_curve


ConcreteRoute = tuple[tuple[int, float | None], ...]
FRVCPY_VERSION = "0.1.1"
ROUTE_TOLERANCE = 1e-7


class OracleStatus(StrEnum):
    FEASIBLE = "FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    TIMEOUT = "TIMEOUT"
    ERROR = "ERROR"


def total_customer_service_hours(instance: Instance) -> float:
    """Constant total service time over all customers (Montoya instances: 0.5 h each)."""
    return float(sum(instance.service_times[customer] for customer in instance.customers))


def literature_compatible_objective_hours(
    instance: Instance, full_duration_hours: float
) -> float:
    """Travel + charging duration for literature BKS comparison.

    Montoya et al. (2017) minimize travel + charging time in the objective, while
    including service time only in the route-duration constraint. Our simulator
    reports full duration (travel + service + charging). Subtracting the constant
    total customer service time yields the literature-compatible objective when
    every customer is served exactly once.
    """
    return float(full_duration_hours) - total_customer_service_hours(instance)


def route_sequence_fingerprint(
    sequences: list[tuple[int, ...]] | tuple[tuple[int, ...], ...]
) -> str:
    """Canonical fingerprint of customer sequences.

    Vehicle-route order is ignored (sorted), but customer order within each
    route is preserved. Empty solutions fingerprint as \"\".
    """
    parts = ["-".join(str(c) for c in seq) for seq in sequences if seq]
    parts.sort()
    return "|".join(parts)


def decompose_route(
    instance: Instance, stops: ConcreteRoute, tolerance: float = 1e-7
) -> dict:
    """Break one concrete route into travel / service / nonlinear charging hours.

    Travel, service, and charging are computed independently from the stop list.
    ``identity_ok`` is True iff travel + service + charging matches the
    independently simulated full duration within ``tolerance``.
    """
    check = check_route(instance, stops)
    if not check.feasible or stops is None:
        return {
            "feasible": False,
            "travel_h": float("nan"),
            "service_h": float("nan"),
            "charging_h": float("nan"),
            "full_h": float("nan"),
            "energy_charged_wh": float("nan"),
            "n_charges": 0,
            "station_types": (),
            "reason": check.reason,
            "identity_ok": False,
        }
    service_h = 0.0
    travel_h = 0.0
    for index, (node, _amount) in enumerate(stops):
        kind = instance.nodes[node].kind
        if kind == 1:
            service_h += instance.service_times[node]
        if index + 1 < len(stops):
            nxt = stops[index + 1][0]
            travel_h += instance.travel_hours[node][nxt]

    soc = instance.battery_wh
    charging_h = 0.0
    energy_wh = 0.0
    station_types: list[str] = []
    n_charges = 0
    for index, (node, amount) in enumerate(stops):
        kind = instance.nodes[node].kind
        if amount is not None:
            if not math.isfinite(float(amount)):
                return {
                    "feasible": False,
                    "travel_h": float("nan"),
                    "service_h": float("nan"),
                    "charging_h": float("nan"),
                    "full_h": float("nan"),
                    "energy_charged_wh": float("nan"),
                    "n_charges": 0,
                    "station_types": (),
                    "reason": f"nonfinite charging quantity at node {node}",
                    "identity_ok": False,
                }
            added = max(float(amount), 0.0)
            if added > tolerance and kind == 2:
                curve = instance.curves[instance.nodes[node].station_type]
                q_out = min(soc + added, instance.battery_wh)
                charging_h += charging_time(curve, soc, q_out)
                energy_wh += q_out - soc
                station_types.append(str(instance.nodes[node].station_type))
                n_charges += 1
                soc = q_out
        if index + 1 < len(stops):
            nxt = stops[index + 1][0]
            soc = max(0.0, soc - instance.energy_wh[node][nxt])

    full_h = float(check.duration_hours)
    identity_ok = abs((travel_h + service_h + charging_h) - full_h) <= tolerance
    return {
        "feasible": True,
        "travel_h": travel_h,
        "service_h": service_h,
        "charging_h": charging_h,
        "full_h": full_h,
        "energy_charged_wh": energy_wh,
        "n_charges": n_charges,
        "station_types": tuple(station_types),
        "reason": "" if identity_ok else "travel+service+charging != simulated full",
        "identity_ok": identity_ok,
    }


def decompose_solution(instance: Instance, plans: list[RoutePlan]) -> dict:
    """Aggregate travel/service/nonlinear-charging over a multi-route solution."""
    valid, reason = check_solution(instance, plans)
    if not valid:
        return {
            "feasible": False,
            "travel_h": float("nan"),
            "service_h": float("nan"),
            "charging_h": float("nan"),
            "full_h": float("nan"),
            "lit_h": float("nan"),
            "energy_charged_wh": float("nan"),
            "n_routes": 0,
            "n_charges": 0,
            "charging_share": float("nan"),
            "station_types": (),
            "reason": reason,
            "identity_ok": False,
        }
    travel = service = charging = energy = 0.0
    n_charges = 0
    types: list[str] = []
    route_identity = True
    for plan in plans:
        part = decompose_route(instance, plan.stops)
        if not part.get("identity_ok", False):
            route_identity = False
        travel += part["travel_h"]
        service += part["service_h"]
        charging += part["charging_h"]
        energy += part["energy_charged_wh"]
        n_charges += part["n_charges"]
        types.extend(part["station_types"])
    full = travel + service + charging
    expected_full = sum(p.duration_hours for p in plans)
    lit = literature_compatible_objective_hours(instance, expected_full)
    identity_ok = (
        route_identity
        and abs(full - expected_full) <= 1e-6
        and abs(lit - (expected_full - total_customer_service_hours(instance))) <= 1e-6
    )
    return {
        "feasible": True,
        "travel_h": travel,
        "service_h": service,
        "charging_h": charging,
        "full_h": expected_full,
        "lit_h": lit,
        "energy_charged_wh": energy,
        "n_routes": len(plans),
        "n_charges": n_charges,
        "charging_share": charging / expected_full if expected_full > 0 else 0.0,
        "station_types": tuple(types),
        "reason": "" if identity_ok else "decomposition identity failed",
        "identity_ok": identity_ok,
    }

@dataclass(frozen=True)
class RoutePlan:
    feasible: bool
    duration_hours: float
    stops: ConcreteRoute | None
    reason: str = ""
    failure_status: OracleStatus = OracleStatus.INFEASIBLE

    @property
    def status(self) -> OracleStatus:
        return OracleStatus.FEASIBLE if self.feasible else self.failure_status


@dataclass(frozen=True)
class RouteCheck:
    feasible: bool
    duration_hours: float
    charging_hours: float
    end_soc_wh: float
    customers: tuple[int, ...]
    charging_stops: int
    reason: str = ""


def cumulative_charging_time(curve: ChargingCurve, energy_wh: float) -> float:
    """C_s(q): empty-to-energy charging time by piecewise-linear interpolation."""
    tolerance = 1e-8
    if not math.isfinite(energy_wh) or energy_wh < -tolerance or energy_wh > curve.energies[-1] + tolerance:
        raise ValueError(f"Energy {energy_wh} outside charging curve")
    energy_wh = min(max(energy_wh, curve.energies[0]), curve.energies[-1])
    if energy_wh == curve.energies[-1]:
        return curve.times[-1]
    segment = bisect_right(curve.energies, energy_wh) - 1
    e0, e1 = curve.energies[segment], curve.energies[segment + 1]
    t0, t1 = curve.times[segment], curve.times[segment + 1]
    return t0 + (energy_wh - e0) * (t1 - t0) / (e1 - e0)


def charging_time(curve: ChargingCurve, q_in: float, q_out: float) -> float:
    if q_out + 1e-8 < q_in:
        raise ValueError("Charging cannot decrease battery energy")
    return cumulative_charging_time(curve, q_out) - cumulative_charging_time(
        curve, q_in
    )


def to_frvcpy(instance: Instance) -> dict:
    """Build solver input with an inaccessible helper for the terminal depot.

    frvcpy requires every fixed-route node (including the destination depot) to
    have a reachable CS after it. Its stock translator makes the depot a normal
    CS, which also permits mid-route depot charging. The helper below is a depot
    copy used only for lower bounds; FixedRouteOracle removes it from the
    insertable-CS list before solving.
    """
    helper = len(instance.nodes)
    time_matrix = [
        [*row, instance.travel_hours[node][instance.depot]]
        for node, row in enumerate(instance.travel_hours)
    ]
    time_matrix.append([*instance.travel_hours[instance.depot], 0.0])
    energy_matrix = [
        [*row, instance.energy_wh[node][instance.depot]]
        for node, row in enumerate(instance.energy_wh)
    ]
    energy_matrix.append([*instance.energy_wh[instance.depot], 0.0])
    fastest_type = max(
        instance.curves,
        key=lambda station_type: (
            instance.curves[station_type].energies[1]
            - instance.curves[station_type].energies[0]
        )
        / (
            instance.curves[station_type].times[1]
            - instance.curves[station_type].times[0]
        ),
    )
    return {
        "max_q": instance.battery_wh,
        "t_max": instance.max_route_hours,
        "css": [
            {
                "node_id": station,
                "cs_type": instance.nodes[station].station_type,
            }
            for station in instance.stations
        ]
        + [{"node_id": helper, "cs_type": fastest_type}],
        "process_times": [*instance.service_times, 0.0],
        "breakpoints_by_type": [
            {
                "cs_type": station_type,
                "time": list(curve.times),
                "charge": list(curve.energies),
            }
            for station_type, curve in instance.curves.items()
        ],
        "energy_matrix": energy_matrix,
        "time_matrix": time_matrix,
    }


def _validate_oracle_physics(instance: Instance) -> None:
    """Prove the Euclidean case by construction and check other metrics once."""
    nodes = instance.nodes
    n = len(nodes)
    if (
        tuple(node.id for node in nodes) != tuple(range(n))
        or tuple(node.id for node in nodes if node.kind == 0) != (instance.depot,)
        or {node.id for node in nodes if node.kind == 1} != set(instance.customers)
        or {node.id for node in nodes if node.kind == 2} != set(instance.stations)
        or len(instance.customers) != len(set(instance.customers))
        or len(instance.stations) != len(set(instance.stations))
        or any(node.kind not in (0, 1, 2) or not all(map(math.isfinite, (node.x, node.y)))
               for node in nodes)
    ):
        raise ValueError("Invalid instance nodes or depot/customer/station partition")
    scales = (instance.battery_wh, instance.max_route_hours, instance.speed_kmph,
              instance.consumption_wh_per_km)
    if any(not math.isfinite(v) or v <= 0 for v in scales):
        raise ValueError("Capacity, duration, speed and consumption must be finite and positive")
    if len(instance.service_times) != n or any(
        not math.isfinite(v) or v < 0 or (nodes[i].kind != 1 and v != 0)
        for i, v in enumerate(instance.service_times)
    ):
        raise ValueError("Invalid service times")
    for key, curve in instance.curves.items():
        if curve.station_type != key:
            raise ValueError("Charging curve and its lookup key disagree")
        validate_charging_curve(curve, instance.battery_wh)
    if any(nodes[s].station_type not in instance.curves for s in instance.stations):
        raise ValueError("Charging station without a curve")

    travel, energy = instance.travel_hours, instance.energy_wh
    for matrix in (instance.distances_km, travel, energy):
        if len(matrix) != n or any(len(row) != n for row in matrix):
            raise ValueError("Invalid distance, travel or energy matrix dimensions")
        if any(row[i] != 0 or any(not math.isfinite(v) or v < 0 for v in row)
               for i, row in enumerate(matrix)):
            raise ValueError("Distance, travel and energy must be finite and nonnegative with zero diagonal")

    euclidean = True
    for i, source in enumerate(nodes):
        for j, target in enumerate(nodes):
            distance = math.hypot(source.x - target.x, source.y - target.y)
            if (travel[i][j] != distance / instance.speed_kmph
                    or energy[i][j] != distance * instance.consumption_wh_per_km):
                euclidean = False
                break
        if not euclidean:
            break
    if euclidean:
        return
    for matrix in (travel, energy):
        for i in range(n):
            for k in instance.stations:
                if any(matrix[i][j] > matrix[i][k] + matrix[k][j] for j in range(n)):
                    raise ValueError("Travel and energy must satisfy triangle inequalities via every station")


class _FrvcpyAdapter:
    """The private terminal mutation is confined to the audited package version."""

    def __init__(self, instance: Instance, *, prepared=False):
        if version("frvcpy") != FRVCPY_VERSION:
            raise RuntimeError(f"The terminal adapter requires frvcpy=={FRVCPY_VERSION}")
        from frvcpy.core import NodeType
        from frvcpy.solver import Solver

        self.solver_class = Solver
        self.customer_node_type = NodeType.CUSTOMER
        self.input = to_frvcpy(instance)
        self.terminal_helper = len(instance.nodes)
        self.capacity = instance.battery_wh
        self.prepared = None
        if prepared:
            from .prepared_frvc import PreparedInstance
            self.prepared = PreparedInstance(self.input,self.terminal_helper)

    def solve(self, route, deadline=None):
        if self.prepared is not None:
            from .prepared_frvc import PreparedSolve
            return PreparedSolve(self.prepared,route,self.capacity).solve(math.inf if deadline is None else deadline)
        frvcp_solver = self.solver_class(self.input, route, self.capacity, multi_insert=True)
        # Retain the helper in cs_id_to_type for get_min_energy_to_cs(), but
        # prevent it from becoming an actual charging stop in graph G'.
        frvcp_solver.instance.cs_details = [
            cs
            for cs in frvcp_solver.instance.cs_details
            if cs["node_id"] != self.terminal_helper
        ]
        frvcp_solver.instance.n_cs = len(frvcp_solver.instance.cs_details)
        frvcp_solver.instance.nodes_g[
            self.terminal_helper
        ].type = self.customer_node_type
        return frvcp_solver.solve()


class FixedRouteOracle:
    """Instance-local exact route evaluations and optional timing measurements."""

    def __init__(
        self, instance: Instance, *, fast_path: bool = True, cache_size: int = 32768,
        measure: bool = False, prepared: bool = False, cache_misses: bool = True,
    ):
        if cache_size < 0:
            raise ValueError("Cache capacity must be nonnegative")
        _validate_oracle_physics(instance)
        self.instance = replace(instance, curves=MappingProxyType(dict(instance.curves)))
        self._adapter = _FrvcpyAdapter(self.instance,prepared=prepared) if instance.stations else None
        self._prepared = prepared
        self._customers = frozenset(instance.customers)
        physics = (
            [(n.id, n.kind, n.x, n.y, n.station_type) for n in instance.nodes],
            instance.depot, instance.customers, instance.stations, instance.service_times,
            instance.speed_kmph, instance.consumption_wh_per_km, instance.battery_wh,
            instance.max_route_hours, instance.decimals,
            [(key, c.times, c.energies) for key, c in sorted(instance.curves.items())],
        )
        digest = sha256(json.dumps(physics, allow_nan=False).encode())
        pack = Struct(f"!{len(instance.nodes)}d").pack
        for matrix in (instance.distances_km, instance.travel_hours, instance.energy_wh):
            for row in matrix:
                digest.update(pack(*row))
        self.instance_fingerprint = digest.hexdigest()
        self.fingerprint = sha256(json.dumps(
            (self.instance_fingerprint, FRVCPY_VERSION, "terminal-prepared-v1" if prepared else "terminal-v1", True,
             ROUTE_TOLERANCE, fast_path, cache_size)
        ).encode()).hexdigest()
        # A route tuple is scoped by this oracle's instance and configuration.
        self._cache: OrderedDict[tuple[int, ...], RoutePlan] = OrderedDict()
        self._cache_size = cache_size
        self._cache_misses = cache_misses
        self._fast_path = fast_path
        self._clock = perf_counter if measure else _zero
        self.latencies_s: list[float] | None = [] if measure else None
        self.times_s: Counter[str] = Counter()
        self.status_counts: Counter[OracleStatus] = Counter()
        self.route_lengths: Counter[int] = Counter()
        self.calls = self.requests = self.cache_hits = 0
        self.cheap_exact_checks = self.cheap_exact_bypasses = 0
        self.cheap_duration_rejections = 0

    @property
    def solver_executions(self) -> int:
        return self.calls

    def stats(self) -> dict:
        return {
            "oracle_requests": self.requests,
            "oracle_cache_hits": self.cache_hits,
            "oracle_solver_executions": self.calls,
            "oracle_cheap_exact_checks": self.cheap_exact_checks,
            "oracle_cheap_exact_bypasses": self.cheap_exact_bypasses,
            "oracle_cheap_duration_rejections": self.cheap_duration_rejections,
        }

    def solve(self, customers: tuple[int, ...] | list[int], *, deadline: float | None = None) -> RoutePlan:
        clock = self._clock
        started = clock()
        sequence = tuple(customers)
        self.requests += 1
        self.route_lengths[len(sequence)] += 1
        if deadline is not None and perf_counter() >= deadline:
            plan = RoutePlan(False, math.inf, None, "deadline expired", OracleStatus.TIMEOUT)
        elif not sequence or len(set(sequence)) != len(sequence) or not self._customers.issuperset(sequence):
            plan = RoutePlan(False, math.inf, None, "invalid customer sequence", OracleStatus.ERROR)
        else:
            cache_started = clock()
            plan = self._cache.get(sequence)
            if plan is not None:
                self.cache_hits += 1
                self._cache.move_to_end(sequence)
            self.times_s["cache"] += clock() - cache_started
            if plan is None:
                plan = self._evaluate(sequence, deadline)
                if self._cache_size and (plan.feasible or self._cache_misses and plan.status == OracleStatus.INFEASIBLE):
                    cache_started = clock()
                    self._cache[sequence] = plan
                    if len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
                    self.times_s["cache"] += clock() - cache_started
        self.status_counts[plan.status] += 1
        self.times_s["request"] += clock() - started
        return plan

    def _evaluate(self, sequence, deadline):
        instance, clock = self.instance, self._clock
        route = [instance.depot, *sequence, instance.depot]
        if self._fast_path or self._adapter is None:
            started = clock()
            self.cheap_exact_checks += 1
            direct_time = sum(instance.travel_hours[i][j] for i, j in zip(route, route[1:]))
            direct_time += sum(instance.service_times[i] for i in sequence)
            if direct_time > instance.max_route_hours + ROUTE_TOLERANCE:
                self.times_s["fast_path"] += clock() - started
                self.cheap_exact_bypasses += 1
                self.cheap_duration_rejections += 1
                return RoutePlan(False, math.inf, None, "direct travel and service exceed route duration")
            energy = sum(instance.energy_wh[i][j] for i, j in zip(route, route[1:]))
            direct_feasible = energy <= instance.battery_wh
            self.times_s["fast_path"] += clock() - started
            if direct_feasible:
                concrete = tuple((node, None) for node in route)
                check = self._validate(concrete, sequence)
                self.cheap_exact_bypasses += 1
                if check.feasible:
                    return RoutePlan(True, check.duration_hours, concrete)
                return RoutePlan(False, math.inf, concrete, check.reason, OracleStatus.ERROR)
            if self._adapter is None:
                self.cheap_exact_bypasses += 1
                return RoutePlan(False, math.inf, None, "insufficient energy and no charging stations")

        started = clock()
        self.calls += 1
        try:
            if self._prepared:
                duration, stops = self._adapter.solve(route,deadline)
            else:
                duration, stops = self._adapter.solve(route)
        except TimeoutError as exc:
            return RoutePlan(False, math.inf, None, str(exc), OracleStatus.TIMEOUT)
        except Exception as exc:
            return RoutePlan(False, math.inf, None, f"{type(exc).__name__}: {exc}", OracleStatus.ERROR)
        finally:
            elapsed = clock() - started
            self.times_s["solver"] += elapsed
            if self.latencies_s is not None:
                self.latencies_s.append(elapsed)

        if deadline is not None and perf_counter() >= deadline:
            return RoutePlan(False, math.inf, None, "solver finished after deadline", OracleStatus.TIMEOUT)
        if stops is None and duration == math.inf:
            return RoutePlan(False, math.inf, None, "frvcpy found no feasible plan")
        if stops is None or not math.isfinite(duration):
            return RoutePlan(False, math.inf, None, "inconsistent frvcpy result", OracleStatus.ERROR)
        concrete = tuple((node, None if amount is None else float(amount)) for node, amount in stops)
        check = self._validate(concrete, sequence)
        if not check.feasible:
            return RoutePlan(False, math.inf, concrete, check.reason, OracleStatus.ERROR)
        objective_error = abs(check.duration_hours - duration)
        if objective_error > ROUTE_TOLERANCE:
            return RoutePlan(False, math.inf, concrete,
                             f"oracle/checker duration mismatch {objective_error:.3g} h",
                             OracleStatus.ERROR)
        return RoutePlan(True, check.duration_hours, concrete)

    def _validate(self, concrete, sequence):
        started = self._clock()
        try:
            return check_route(self.instance, concrete, sequence)
        finally:
            self.times_s["validation"] += self._clock() - started


def _zero() -> float:
    return 0.0


def check_route(
    instance: Instance,
    stops: ConcreteRoute,
    expected_customers: tuple[int, ...] | None = None,
    tolerance: float = ROUTE_TOLERANCE,
) -> RouteCheck:
    """Independently forward-simulate one concrete route."""

    def fail(reason: str) -> RouteCheck:
        return RouteCheck(False, duration, charge_duration, soc, tuple(seen), n_charges, reason)

    duration = 0.0
    charge_duration = 0.0
    soc = instance.battery_wh
    seen: list[int] = []
    n_charges = 0
    if not math.isfinite(soc) or soc <= 0 or not math.isfinite(instance.max_route_hours) or instance.max_route_hours <= 0:
        return fail("invalid battery capacity or route horizon")
    if len(stops) < 2:
        return fail("route has fewer than two stops")
    if stops[0][0] != instance.depot or stops[-1][0] != instance.depot:
        return fail("route does not start and end at depot")

    n_nodes = len(instance.nodes)
    for index, (node, amount) in enumerate(stops):
        if node < 0 or node >= n_nodes:
            return fail(f"unknown node {node}")
        kind = instance.nodes[node].kind
        # Depot may only appear at the endpoints (start/end).
        if kind == 0 and index not in (0, len(stops) - 1):
            return fail(f"interior depot visit at stop {index}")
        if kind == 1:
            seen.append(node)
            service = instance.service_times[node]
            if not math.isfinite(service) or service < 0:
                return fail(f"invalid service time at customer {node}")
            duration += service

        if amount is not None:
            if not math.isfinite(float(amount)):
                return fail(f"nonfinite charging quantity at station {node}")
            if kind != 2:
                return fail(f"charging specified at non-station {node}")
            if amount < -tolerance:
                return fail(f"negative charge at station {node}")
            q_out = soc + max(amount, 0.0)
            if q_out > instance.battery_wh + tolerance:
                return fail(f"battery exceeds capacity at station {node}")
            curve = instance.curves[instance.nodes[node].station_type]
            try:
                added_time = charging_time(curve, soc, min(q_out, instance.battery_wh))
            except (ValueError, ZeroDivisionError):
                return fail(f"invalid charging curve or energy at station {node}")
            if not math.isfinite(added_time) or added_time < 0:
                return fail(f"invalid charging time at station {node}")
            duration += added_time
            charge_duration += added_time
            soc = min(q_out, instance.battery_wh)
            if amount > tolerance:
                n_charges += 1

        if index + 1 < len(stops):
            next_node = stops[index + 1][0]
            if next_node < 0 or next_node >= n_nodes:
                return fail(f"unknown successor node {next_node}")
            required = instance.energy_wh[node][next_node]
            if not math.isfinite(required) or required < 0:
                return fail(f"invalid energy on arc {node}->{next_node}")
            if required > soc + tolerance:
                return fail(f"negative SOC on arc {node}->{next_node}")
            soc = max(0.0, soc - required)
            hop = instance.travel_hours[node][next_node]
            if not math.isfinite(hop) or hop < 0:
                return fail(f"invalid travel time on arc {node}->{next_node}")
            duration += hop

    if not math.isfinite(duration):
        return fail("nonfinite route duration")
    expected = tuple(expected_customers) if expected_customers is not None else None
    if expected is not None and tuple(seen) != expected:
        return fail(f"customer order {tuple(seen)} != expected {expected}")
    if len(seen) != len(set(seen)):
        return fail("customer repeated within route")
    # Empty depot→depot with no customers is not a valid service route.
    if not seen:
        return fail("empty depot-to-depot route")
    if duration > instance.max_route_hours + tolerance:
        return fail(
            f"route duration {duration:.9f} exceeds {instance.max_route_hours:.9f}"
        )
    return RouteCheck(
        True, duration, charge_duration, soc, tuple(seen), n_charges
    )


def check_solution(
    instance: Instance,
    plans: list[RoutePlan],
    tolerance: float = 1e-7,
) -> tuple[bool, str]:
    """Validate multi-route coverage and stored-duration consistency."""
    all_customers: list[int] = []
    for route_number, plan in enumerate(plans):
        if not plan.feasible or plan.stops is None:
            return False, f"route {route_number} has no feasible plan"
        if not math.isfinite(plan.duration_hours):
            return False, f"route {route_number}: nonfinite stored duration"
        check = check_route(instance, plan.stops)
        if not check.feasible:
            return False, f"route {route_number}: {check.reason}"
        if abs(check.duration_hours - float(plan.duration_hours)) > tolerance:
            return (
                False,
                f"route {route_number}: stored duration "
                f"{plan.duration_hours:.9f} != simulated {check.duration_hours:.9f}",
            )
        all_customers.extend(check.customers)
    if len(all_customers) != len(set(all_customers)):
        return False, "a customer appears on multiple routes"
    if set(all_customers) != set(instance.customers):
        missing = sorted(set(instance.customers) - set(all_customers))
        extra = sorted(set(all_customers) - set(instance.customers))
        return False, f"coverage mismatch; missing={missing}, extra={extra}"
    return True, ""
