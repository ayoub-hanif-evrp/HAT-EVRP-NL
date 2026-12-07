import unittest

from rf_nco.frontier import FrontierEngine
from rf_nco.insertion import Insertion
from rf_nco.instance import Euclidean, Instance, Kind, Node


class InsertionTests(unittest.TestCase):
    def test_interior_can_fit_after_tail_is_excluded(self):
        i = Instance.from_points("early", (Node(Kind.DEPOT, 0, 0),
            Node(Kind.CUSTOMER, 1, 0, 1, window_h=(0, .25)),
            Node(Kind.CUSTOMER, 5, 0, 1, window_h=(0, .9))), physics=Euclidean(10, 1),
            battery_kwh=15, payload_kg=5, horizon_h=2, fleet_limit=1)
        for rule in ("cheapest", "regret"):
            tail = Insertion(i).solve(space="route_tails", rule=rule, initial=((2,),), wall_s=1)
            full = Insertion(i).solve(space="insertion", rule=rule, initial=((2,),), wall_s=1)
            self.assertEqual(tail["status"], "NO_PLACEMENT")
            self.assertEqual(full["status"], "FEASIBLE")
            self.assertEqual(full["orders"], [(1, 2)])

    def test_cheapest_placement_matches_exhaustive_route_prices(self):
        i = Instance.from_points("cost", (Node(Kind.DEPOT, 0, 0), Node(Kind.CUSTOMER, 2, 1, 1),
            Node(Kind.CUSTOMER, 2, -1, 1), Node(Kind.CUSTOMER, 7, 1, 1)), physics=Euclidean(10, 1),
            battery_kwh=20, payload_kg=5, horizon_h=2, fleet_limit=1)
        routes = [(3, 1, 2), (1, 3, 2), (1, 2, 3)]
        reference = FrontierEngine(i)
        value = min(reference.solve(order).duration_h for order in routes)+i.vehicle_cost_h
        full = Insertion(i).solve(space="insertion", rule="cheapest", initial=((1, 2),), wall_s=1)
        self.assertAlmostEqual(full["objective_h"], value)
