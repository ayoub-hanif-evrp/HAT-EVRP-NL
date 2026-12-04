"""Safety and shared search contracts for Stage 2."""

from collections import Counter
from dataclasses import replace
from pathlib import Path
import json
import math
import unittest
from unittest.mock import patch

from charging import FixedRouteOracle, check_solution
from evrp_v2.bounds import Bounds
from evrp_v2.classical import IMPROVEMENT_H, METHODS, Search, State
from evrp_v2.instances import Case, fingerprint, materialize
from evrp_v2.moves import Move, moves
from tests.test_stage1_oracle import enumerate_station_sequences, fixture_cases, line_instance

POLICY = json.loads((Path(__file__).resolve().parents[1] / "configs/v2/protocol_dev.yaml").read_text())["pilot"]


class StageTwoBoundsTests(unittest.TestCase):
    def test_bound_under_independent_continuous_reference(self):
        for key, (instance, _) in fixture_cases().items():
            with self.subTest(key=key):
                bounds = Bounds(FixedRouteOracle(instance))
                metric = bounds.measure(instance.customers, True)
                optimum, _, _ = enumerate_station_sequences(instance, instance.customers)
                self.assertLessEqual(metric.lower_h, optimum + 1e-9)
                if math.isfinite(optimum):
                    self.assertFalse(bounds.impossible((metric,)))

    def test_threshold_no_stations_and_invalid_inputs(self):
        instance = line_instance([5, 9], [], battery=10)
        oracle = FixedRouteOracle(instance)
        bounds = Bounds(oracle)
        self.assertAlmostEqual(bounds.measure((1,)).lower_h, 1.25)
        self.assertTrue(bounds.impossible((bounds.measure((2,)),)))
        fixed = replace(instance, max_route_hours=1.25 - 5e-8)
        verified = Bounds(FixedRouteOracle(fixed))
        self.assertFalse(verified.impossible((verified.measure((1,)),)))
        with self.assertRaises(ValueError):
            FixedRouteOracle(replace(instance, consumption_wh_per_km=-1))

    def test_directed_metric_and_two_route_gain(self):
        instance = line_instance([1, 2, 3, 4], [(5, (0, .4, .8))])
        potential = (0, 1, 2, 3, 4, 5)
        travel = tuple(tuple((int(10 * t) * 16 + potential[j] - potential[i]) / 128 for j, t in enumerate(row))
                       for i, row in enumerate(instance.travel_hours))
        directed = replace(instance, travel_hours=travel)
        engine = Search(directed, METHODS["B4"], seed=7, policy=POLICY, wall_limit=5)
        old_routes = ((1, 3), (2, 4))
        old = State.build(old_routes, [engine.oracle.solve(route) for route in old_routes])
        move = Move.build("eliminate", (0, 1), ((1, 2, 3, 4),))
        prepared = engine.prepare(old, move, "charging", True)
        self.assertIsNotNone(prepared)
        candidate = old.replace(move, engine.evaluate(prepared))
        self.assertTrue(check_solution(directed, list(candidate.plans))[0])
        self.assertLess(candidate.objective_h, old.objective_h - IMPROVEMENT_H)


class StageTwoSearchTests(unittest.TestCase):
    def test_canonical_moves_keep_coverage(self):
        state = ((1, 4, 5, 8), (2, 3, 6), (7,))
        candidates = list(moves(state))
        self.assertEqual(len(candidates), len({move.key for move in candidates}))
        self.assertEqual(candidates, list(moves(state)))
        self.assertTrue({"split", "eliminate", "intra_swap", "inter_swap", "inter_two_opt"}
                        .issubset({move.kind for move in candidates}))
        for move in candidates:
            updated = [route for i, route in enumerate(state) if i not in move.affected] + list(move.routes)
            self.assertEqual(Counter(c for r in updated for c in r), Counter(range(1, 9)))

    def test_every_arm_has_shared_validated_start(self):
        instance = line_instance([1, 2, 3, 4, 5, 6], [(4.5, (0, .4, .8))])
        starts = []
        for name, method in METHODS.items():
            with self.subTest(method=name):
                search = Search(instance, method, seed=8, policy=POLICY, wall_limit=5)
                best = search.run()
                self.assertEqual(search.status, "FEASIBLE", search.reason)
                self.assertTrue(check_solution(instance, list(best.plans))[0])
                starts.append(search.start_state.routes)
                if method.ils:
                    self.assertGreater(search.counters["accepted_perturbations"], 0)
        self.assertTrue(all(start == starts[0] for start in starts))

    def test_partial_move_never_commits_when_budget_expires(self):
        instance = line_instance([1, 2, 3, 4], [(5, (0, .4, .8))])
        search = Search(instance, METHODS["B1"], seed=7, policy=POLICY, wall_limit=5, execution_limit=3)
        base = ((1, 3), (2, 4))
        state = State.build(base, [search.oracle.solve(route) for route in base])
        search.best = state
        move = Move.build("inter_swap", (0, 1), ((1, 2), (3, 4)))
        self.assertIsNone(search.evaluate(search.prepare(state, move, "none", False)))
        self.assertEqual(search.oracle.calls, 3)
        self.assertEqual(search.counters["budget_deferred_moves"], 1)
        self.assertEqual(search.best, state)

    def test_independent_deterministic_witness_generation(self):
        case = Case("dev_bounds", 20, "high", 722404960, "diverse", 0)
        first, meta, _ = materialize(case, 12)
        second, repeat, _ = materialize(case, 12)
        self.assertEqual(meta, repeat)
        self.assertEqual(fingerprint(first), fingerprint(second))
        self.assertEqual(meta["status"], "WITNESSED")
