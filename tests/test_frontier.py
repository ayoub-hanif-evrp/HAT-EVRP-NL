"""Continuous envelope boundaries and a charge-dependent continuation."""

import unittest
from dataclasses import replace
from math import inf
from time import perf_counter

from experiments.continuous_reference import solve
from rf_nco import _pwl
from rf_nco._pwl import Piece
from rf_nco.charging import Status
from rf_nco.frontier import FrontierEngine
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node
from rf_nco.validate import Stop, validate_route


def valuable_extension():
    return Instance.from_points(
        "valuable-extension",
        (Node(Kind.DEPOT, 0, 0), Node(Kind.CUSTOMER, 8, 0, 30), Node(Kind.CUSTOMER, 14, 0, 20),
         Node(Kind.STATION, 4, 0, curve=Curve((0, 6, 12), (0, 0.2, 0.8))),
         Node(Kind.STATION, 16, 0, curve=Curve((0, 6, 12), (0, 0.12, 0.42)))),
        physics=Euclidean(20, 1), battery_kwh=12, payload_kg=100, horizon_h=2.65,
    )


class FrontierTests(unittest.TestCase):
    def test_envelope_crossing_tie_gap_and_isolated_point(self):
        a = Piece(0, 4, 1, 9, "a")
        b = Piece(0, 4, 2, 6, "b")
        c = Piece(5, 6, 9, 10, "c")
        z = Piece(2, 2, 3, 3, "isolated")
        pieces, changed = _pwl.overlay((a,), (b, z, c))
        self.assertTrue(changed)
        self.assertEqual(_pwl.at(pieces, 0.5).trace, "a")
        self.assertEqual(_pwl.at(pieces, 0.5).at(0.5), 2)
        self.assertEqual(_pwl.at(pieces, 1).trace, "a")
        self.assertEqual(_pwl.at(pieces, 1.25).trace, "b")
        self.assertEqual(_pwl.at(pieces, 2).trace, "isolated")
        self.assertEqual(_pwl.at(pieces, 4).at(4), 6)
        self.assertIsNone(_pwl.at(pieces, 4.5))
        self.assertEqual(_pwl.overlay(pieces, (b,)), (pieces, False))

    def test_real_witness_and_closed_optimum(self):
        i = valuable_extension()
        engine = FrontierEngine(i)
        prefix = engine.extend(engine.initial_frontier(), 1).frontier
        earliest = prefix.witness(0)
        self.assertEqual(earliest, ((Stop(0), Stop(1)), 4))
        self.assertLess(earliest[1], i.energy_kwh[1][2])
        self.assertEqual(prefix.minimum_time(0), 0.4)
        self.assertAlmostEqual(prefix.minimum_time(8), 0.8, delta=1e-12)
        self.assertEqual(prefix.minimum_time(8.5), inf)
        for q in (0, 4, 6, 7, 7.99, 8, 8.5):
            expected = solve(i, (1,), threshold=q, exact_rational=True)
            self.assertTrue(expected.complete)
            self.assertAlmostEqual(prefix.minimum_time(q), expected.duration_h, delta=1e-12)
            if witness := prefix.witness(q):
                engine._verify_open(witness[0], expected.duration_h, q)
        first_closed = engine.close(prefix)
        first_checked = validate_route(i, first_closed.stops)
        serviced = next(j for j, stop in enumerate(first_closed.stops) if stop.node == 1)
        self.assertAlmostEqual(first_checked.departure_kwh[serviced], earliest[1], delta=1e-12)
        both = engine.extend(prefix, 2).frontier
        closed = engine.close(both)
        expected = solve(i, (1, 2), close=True, exact_rational=True)
        self.assertEqual(closed.status, Status.FEASIBLE)
        self.assertAlmostEqual(closed.duration_h, expected.duration_h, delta=1e-12)
        self.assertLess(closed.duration_h, i.horizon_h)
        self.assertEqual(closed.stops[1].node, 3)
        self.assertGreater(closed.stops[1].charge_kwh, 0)
        self.assertEqual(validate_route(i, closed.stops).customers, (1, 2))

    def test_control_and_cache_isolation(self):
        i = replace(valuable_extension(), horizon_h=0.5)
        self.assertTrue(i.charging_unnecessary_under_horizon())
        engine = FrontierEngine(i, cache_capacity=1)
        root = engine.initial_frontier()
        first = engine.extend(root, 1)
        self.assertEqual(first.status, Status.FEASIBLE)
        self.assertEqual(first.counters.station_updates, 0)
        self.assertEqual(len(first.frontier.pieces), 1)
        self.assertEqual(first.frontier.minimum_time(4.1), inf)
        self.assertEqual(engine.close(first.frontier).status, Status.PROVEN_INFEASIBLE)
        self.assertTrue(engine.extend(root, 1).counters.cache_hit)
        self.assertEqual(engine.extend(root, 2, deadline=perf_counter()-1).status, Status.TIMEOUT)
        other = FrontierEngine(valuable_extension())
        self.assertEqual(other.extend(root, 2).status, Status.ERROR)


if __name__ == "__main__":
    unittest.main()
