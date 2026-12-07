"""Independent continuous FRVCP references on a finite, explicitly bounded domain."""

from dataclasses import replace
import math
import unittest
from unittest.mock import patch
import random
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

from rf_nco._legacy.charging import FixedRouteOracle, OracleStatus, check_route, check_solution
from rf_nco._legacy.data import ChargingCurve, Instance, Node
from rf_nco._legacy.export import export_solution_xml


def line_instance(customers, chargers, *, horizon=4.0, battery=10.0):
    nodes = [Node(0, 0, 0.0, 0.0)]
    nodes.extend(Node(i, 1, x, 0.0) for i, x in enumerate(customers, 1))
    curves = {}
    for x, times in chargers:
        key = str(len(nodes))
        nodes.append(Node(len(nodes), 2, x, 0.0, key))
        curves[key] = ChargingCurve(key, times, (0.0, 0.8 * battery, battery))
    energy = tuple(tuple(abs(a.x - b.x) for b in nodes) for a in nodes)
    travel = tuple(tuple(e / 10 for e in row) for row in energy)
    return Instance(
        "analytical", Path("<fixture>"), tuple(nodes), 0,
        tuple(n.id for n in nodes if n.kind == 1), tuple(n.id for n in nodes if n.kind == 2),
        tuple(0.25 if n.kind == 1 else 0 for n in nodes),
        10.0, 1.0, battery, horizon, 12, curves, energy, travel, energy,
    )


def _time_at(curve, energy):
    for i in range(1, len(curve.energies)):
        lo, hi = curve.energies[i - 1:i + 1]
        if energy <= hi + 1e-10:
            return curve.times[i - 1] + (curve.times[i] - curve.times[i - 1]) * (energy - lo) / (hi - lo)
    raise ValueError("reference SOC outside curve")


def _continuous_charge(instance, visits, total_energy):
    """Optimize cumulative charges by enumerating all possible vertex coordinates."""
    q = instance.battery_wh
    if not visits:
        return 0.0 if total_energy <= q else math.inf
    knots = {0.0, max(0.0, total_energy - q)}
    for energy, curve in visits:
        knots.update(e + energy - q for e in curve.energies)
    knots = sorted(k for k in knots if k >= 0)
    costs = {0.0: 0.0}
    for index, (energy, curve) in enumerate(visits):
        next_energy = visits[index + 1][0] if index + 1 < len(visits) else total_energy
        following = {}
        for before, previous_cost in costs.items():
            arrival = q - energy + before
            if not -1e-10 <= arrival <= q + 1e-10:
                continue
            for after in knots:
                if after + 1e-10 < max(before, next_energy - q) or after > energy + 1e-10:
                    continue
                duration = _time_at(curve, q - energy + after) - _time_at(curve, arrival)
                following[after] = min(following.get(after, math.inf), previous_cost + duration)
        costs = following
    return min(costs.values(), default=math.inf)


def enumerate_station_sequences(instance, customers):
    """Enumerate every ordered interleaving within the travel-derived visit bound."""
    depot, q = instance.depot, instance.battery_wh
    service = sum(instance.service_times[c] for c in customers)
    max_travel = instance.max_route_hours - service
    # Consecutive visits to the same station are equivalent to a single visit
    # by telescoping cumulative charging time. Distinct nodes must have positive travel.
    minimum_arc = min(t for i, row in enumerate(instance.travel_hours) for j, t in enumerate(row) if i != j)
    if minimum_arc <= 0:
        raise ValueError("reference fixtures require positive travel between distinct nodes")
    arc_limit = max(0, math.floor((max_travel + 1e-10) / minimum_arc))
    best = math.inf
    completed = 0

    def visit(node, required, travel, energy, last_charge_position, stations, arc_count):
        nonlocal best, completed
        if arc_count == arc_limit:
            return
        for following in (required[0], *instance.stations):
            if following == node:
                continue
            arrival = travel + instance.travel_hours[node][following]
            travelled_energy = energy + instance.energy_wh[node][following]
            if arrival > max_travel + 1e-10 or travelled_energy - last_charge_position > q + 1e-10:
                continue
            if following == depot:
                completed += 1
                charging = _continuous_charge(instance, stations, travelled_energy)
                duration = arrival + service + charging
                if duration <= instance.max_route_hours + 1e-10:
                    best = min(best, duration)
            elif following == required[0]:
                visit(following, required[1:], arrival, travelled_energy,
                      last_charge_position, stations, arc_count + 1)
            else:
                curve = instance.curves[instance.nodes[following].station_type]
                visit(following, required, arrival, travelled_energy,
                      travelled_energy, (*stations, (travelled_energy, curve)), arc_count + 1)

    visit(depot, (*customers, depot), 0.0, 0.0, 0.0, (), 0)
    return best, completed, arc_limit


def fixture_cases():
    return {
        "no_charge": (line_instance([2], [(4, (0, 0.4, 0.8))]), 0.65),
        "one_charge": (line_instance([5.5], [(4, (0, 0.4, 0.8))]), 1.40),
        "repeat_breakpoint": (line_instance([8], [(4, (0, 0.4, 0.8))]), 2.15),
        "two_technologies": (line_instance([15], [(6, (0, 0.4, 0.8)), (12, (0, 0.8, 1.6))],
                                           horizon=5.0), None),
        "crossing_technologies": (line_instance([15], [(6, (0, 0.4, 1.8)), (12, (0, 0.6, 1.0))],
                                                horizon=5.0), None),
        "unreachable": (line_instance([11], [(1, (0, 0.4, 0.8))]), math.inf),
        "exact_capacity": (line_instance([5], [(4, (0, 0.4, 0.8))]), 1.25),
        "full_charge": (line_instance([9], [(4, (0, 0.4, 0.8))]), 2.75),
        "near_zero_charge": (line_instance([5.000001], [(4, (0, 0.4, 0.8))]), 1.2500003),
        "horizon_equality": (line_instance([8], [(4, (0, 0.4, 0.8))], horizon=2.15), 2.15),
        "over_horizon": (line_instance([8], [(4, (0, 0.4, 0.8))], horizon=2.14999), math.inf),
    }


def stress_fixtures():
    rng = random.Random(721004199)
    for index in range(24):
        coordinates = rng.sample(range(2, 18, 3), 4)
        customers, stations = coordinates[:2], coordinates[2:]
        curves = [(x, (0, early, early + late))
                  for x, (early, late) in zip(stations, ((0.4, 0.9), (0.6, 0.4)))]
        instance = line_instance(customers, curves, horizon=4.5)
        yield f"stress_{index:02}", instance


class StageOneOracleTests(unittest.TestCase):
    def test_continuous_reference(self):
        for label, (instance, analytical) in fixture_cases().items():
            with self.subTest(label=label):
                reference, _, _ = enumerate_station_sequences(instance, instance.customers)
                if analytical is not None:
                    self.assertAlmostEqual(reference, analytical, delta=1e-8)
                for fast_path in (False, True):
                    oracle = FixedRouteOracle(instance, fast_path=fast_path)
                    result = oracle.solve(instance.customers)
                    expected = OracleStatus.FEASIBLE if math.isfinite(reference) else OracleStatus.INFEASIBLE
                    self.assertEqual(result.status, expected, result.reason)
                    self.assertAlmostEqual(result.duration_hours, reference, delta=1e-8)
                    if result.feasible:
                        self.assertTrue(check_solution(instance, [result])[0])

    def test_bounded_reference_stress(self):
        for label, instance in stress_fixtures():
            with self.subTest(label=label):
                reference, _, _ = enumerate_station_sequences(instance, instance.customers)
                result = FixedRouteOracle(instance, fast_path=False).solve(instance.customers)
                expected = OracleStatus.FEASIBLE if math.isfinite(reference) else OracleStatus.INFEASIBLE
                self.assertEqual(result.status, expected, result.reason)
                self.assertAlmostEqual(result.duration_hours, reference, delta=1e-8)

    def test_failures_are_not_cached(self):
        instance, _ = fixture_cases()["one_charge"]
        oracle = FixedRouteOracle(instance)
        with patch.object(oracle._adapter, "solve", side_effect=[TimeoutError("test"), ValueError("test")]):
            self.assertEqual(oracle.solve(instance.customers).status, OracleStatus.TIMEOUT)
            self.assertEqual(oracle.solve(instance.customers).status, OracleStatus.ERROR)
        self.assertEqual(oracle.solve(instance.customers, deadline=0).status, OracleStatus.TIMEOUT)
        self.assertEqual(oracle.solve(instance.customers).status, OracleStatus.FEASIBLE)
        self.assertEqual(oracle.solve(instance.customers).status, OracleStatus.FEASIBLE)
        self.assertEqual((oracle.requests, oracle.calls, oracle.cache_hits), (5, 3, 1))

    def test_invalid_physics(self):
        instance, _ = fixture_cases()["one_charge"]
        key, curve = next(iter(instance.curves.items()))
        for times in [(0, 0, 1), (0, math.nan, 1), (0, 0.5, math.inf), (0, 0.5, 0.55)]:
            with self.subTest(times=times), self.assertRaises(ValueError):
                FixedRouteOracle(replace(instance, curves={key: replace(curve, times=times)}))
        for bad in (-1, math.nan, math.inf):
            rows = [list(row) for row in instance.energy_wh]
            rows[0][1] = bad
            altered = replace(instance, energy_wh=tuple(map(tuple, rows)))
            with self.assertRaises(ValueError):
                FixedRouteOracle(altered)
            self.assertFalse(check_route(altered, ((0, None), (1, None), (0, None))).feasible)
        # A detour faster than the direct leg invalidates the metric certificate.
        rows = [list(row) for row in instance.travel_hours]
        rows[0][1] = 10
        with self.assertRaises(ValueError):
            FixedRouteOracle(replace(instance, travel_hours=tuple(map(tuple, rows))))

    def test_fast_path_and_fingerprints(self):
        instance, _ = fixture_cases()["no_charge"]
        fast = FixedRouteOracle(instance)
        slow = FixedRouteOracle(instance, fast_path=False)
        self.assertEqual(fast.instance_fingerprint, slow.instance_fingerprint)
        self.assertNotEqual(fast.fingerprint, slow.fingerprint)
        self.assertNotEqual(fast.instance_fingerprint,
                            FixedRouteOracle(replace(instance, max_route_hours=5)).instance_fingerprint)
        plan = fast.solve(instance.customers)
        self.assertEqual(plan.duration_hours, slow.solve(instance.customers).duration_hours)
        self.assertEqual((fast.calls, fast.cheap_exact_bypasses, slow.calls), (0, 1, 1))
        self.assertEqual(fast.solve((1, 1)).status, OracleStatus.ERROR)
        self.assertFalse(check_solution(instance, [plan, plan])[0])
        self.assertFalse(check_solution(instance, [])[0])
        self.assertFalse(check_route(instance, ((0, None), (1, None), (0, None), (0, None))).feasible)

    def test_dimacs_export_requires_metadata_and_preserves_existing_file(self):
        instance, _ = fixture_cases()["one_charge"]
        plan = FixedRouteOracle(instance).solve(instance.customers)
        metadata = dict(cpu_time_ms=17, cpu_ghz=2.0, cores=1, ram_gb=4.0, operating_system="test")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "solution.xml"
            export_solution_xml(instance, [plan], "fixture", path, **metadata)
            original = path.read_bytes()
            root = ET.fromstring(original)
            self.assertEqual(root.findtext("./runtime/cputime"), "17")
            self.assertEqual({node.tag for node in root.find("./runtime/machine")},
                             {"cpu", "cores", "ram", "language", "os"})
            self.assertIsNotNone(root.find("./route/station/charge"))
            with self.assertRaises(FileExistsError):
                export_solution_xml(instance, [plan], "fixture", path, **metadata)
            self.assertEqual(path.read_bytes(), original)
