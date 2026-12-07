from dataclasses import replace
from math import isclose
from pathlib import Path
import unittest

from rf_nco.charging import FixedOrderReference, Status
from rf_nco.cli import smoke, smoke_instance
from rf_nco.data import augment_montoya, parse_montoya
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node
from rf_nco.validate import InvalidPlan, Stop, validate_route, validate_solution


class CevrpContractTests(unittest.TestCase):
    def test_partial_charge_with_repeat_and_exact_component_recomposition(self):
        data = smoke(False)
        self.assertEqual(data["routes"][0]["payload_kg"], 180)
        self.assertEqual([s["node"] for s in data["plan"]].count(3), 2)
        self.assertAlmostEqual(data["objective_h"], 113 / 60)
        self.assertAlmostEqual(data["charge_h"], 1 / 3)
        self.assertIsNone(data["literature_h"])

    def test_payload_independent_of_physical_arc_values(self):
        instance = replace(smoke_instance(), payload_kg=180.0)
        result = FixedOrderReference(instance).solve((1, 2))
        self.assertEqual(result.status, Status.FEASIBLE)
        smaller = replace(instance, payload_kg=179.999)
        self.assertEqual(instance.energy_kwh, smaller.energy_kwh)
        self.assertEqual(FixedOrderReference(smaller).solve((1, 2)).status, Status.PROVEN_INFEASIBLE)
        with self.assertRaisesRegex(InvalidPlan, "Payload"):
            validate_route(smaller, result.stops)

    def test_checker_rejects_bad_soc_charge_and_coverage(self):
        i = smoke_instance()
        valid = FixedOrderReference(i).solve((1, 2)).stops
        with self.assertRaisesRegex(InvalidPlan, "Negative arrival"):
            validate_route(i, (Stop(0), Stop(1), Stop(2), Stop(0)))
        with self.assertRaisesRegex(InvalidPlan, "Charging"):
            validate_route(i, (Stop(0, 1), *valid[1:]))
        with self.assertRaisesRegex(InvalidPlan, "nonnegative"):
            validate_route(i, (valid[0], Stop(3, -0.1), *valid[2:]))
        with self.assertRaisesRegex(InvalidPlan, "over capacity"):
            validate_route(i, (valid[0], Stop(3, 13), *valid[2:]))
        with self.assertRaisesRegex(InvalidPlan, "Interior depot"):
            validate_route(i, (valid[0], Stop(0), *valid[1:]))
        with self.assertRaisesRegex(InvalidPlan, "order"):
            validate_route(i, valid, order=(2, 1))
        with self.assertRaisesRegex(InvalidPlan, "exactly once"):
            validate_solution(i, (valid, valid))

    def test_directed_metric_checks_customer_intermediaries(self):
        nodes = (Node(Kind.DEPOT, 0, 0), Node(Kind.CUSTOMER, 1, 0), Node(Kind.CUSTOMER, 2, 0))
        valid = ((0, 2, 3), (4, 0, 1), (3, 5, 0))
        original = Instance("directed", nodes, valid, valid, 10, 20, 8, 0.5, "fixture")
        self.assertEqual(original.travel_h[1][0], 4)
        invalid = ((0, 2, 5), (4, 0, 1), (3, 5, 0))
        with self.assertRaisesRegex(ValueError, "full directed"):
            replace(original, energy_kwh=invalid)

    def test_co_location_is_rejected_and_remaining_inputs_are_immutable(self):
        nodes = [Node(Kind.DEPOT, 0, 0), Node(Kind.CUSTOMER, 1, 0)]
        args = dict(physics=Euclidean(10, 1), battery_kwh=10, payload_kg=8, horizon_h=0.5)
        instance = Instance.from_points("control", nodes, **args)
        token = instance.fingerprint()
        nodes[1] = Node(Kind.CUSTOMER, 0, 0)
        self.assertEqual(instance.fingerprint(), token)
        self.assertTrue(instance.charging_unnecessary_under_horizon())
        with self.assertRaisesRegex(ValueError, "Travel time must be positive"):
            Instance.from_points("duplicate", nodes, **args)

    def test_scientific_variants_preserve_units_and_references(self):
        path = Path(__file__).resolve().parents[1] / "dataset/montoya-et-al-2017/tc0c10s2cf1.xml"
        legacy = parse_montoya(path)
        derived = augment_montoya(legacy, 834000001)
        self.assertEqual(legacy.battery_kwh, 16)
        self.assertEqual(legacy.vehicle_cost_h, 0)
        self.assertEqual(derived.vehicle_cost_h, 0.5)
        self.assertEqual(legacy.energy_kwh, derived.energy_kwh)
        self.assertEqual(legacy.travel_h, derived.travel_h)
        self.assertTrue(all(derived.nodes[c].demand_kg > 0 for c in derived.customers))
        r1, r2 = (FixedOrderReference(i).solve((1,)) for i in (legacy, derived))
        self.assertEqual(r1.status, Status.FEASIBLE)
        self.assertEqual(r2.status, Status.FEASIBLE)
        self.assertTrue(isclose(r1.duration_h, r2.duration_h, rel_tol=0, abs_tol=1e-7))

    def test_pwl_knots_and_invalid_curves(self):
        curve = Curve((0, 2, 4), (0, 1, 4))
        self.assertEqual([curve.time_at(q) for q in [0, 1, 2, 3, 4]], [0, 0.5, 1, 2.5, 4])
        for invalid in [((0, 2, 2), (0, 1, 4)), ((0, 2, 4), (0, 3, 4)), ((0, 2), (0, float("nan")))]:
            with self.assertRaises(ValueError):
                Curve(*invalid)


if __name__ == "__main__":
    unittest.main()
