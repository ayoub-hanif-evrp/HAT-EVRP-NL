import itertools
import unittest
from importlib.util import find_spec
from time import perf_counter

from rf_nco.charging import Status
from rf_nco.coordinated_repair import ExactRepair, checked_plan
from rf_nco.frontier import FrontierEngine
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node
from rf_nco.repair_neighbors import best_local
from rf_nco.validate import validate_solution


class CoordinatedRepairTests(unittest.TestCase):
    def test_relocate_can_open_an_unused_vehicle(self):
        curve = Curve((0, 4, 8), (0, 1, 3))
        instance = Instance.from_points(
            'spare-vehicle',
            (Node(Kind.DEPOT, 0, 0), Node(Kind.CUSTOMER, 3, 0, 1), Node(Kind.CUSTOMER, -3, 0, 1),
             Node(Kind.STATION, 2, 0, curve=curve), Node(Kind.STATION, -2, 0, curve=curve)),
            physics=Euclidean(10, 1), battery_kwh=8, payload_kg=10, horizon_h=6,
            fleet_limit=2, vehicle_cost_h=.1,
        )
        route = FrontierEngine(instance).solve((1, 2))
        initial = checked_plan(instance, ((1, 2),), (route.stops,))
        best, counts = best_local(instance, initial, perf_counter()+3)
        self.assertTrue(counts['exhausted_neighborhood'])
        self.assertEqual(set(best.orders), {(1,), (2,)})
        self.assertLess(best.objective_h, initial.objective_h)

    def test_reassignment_count_excludes_previously_unserved(self):
        instance = Instance.from_points(
            'capacity-ejection',
            (Node(Kind.DEPOT, 0, 0), Node(Kind.CUSTOMER, 1, 0, 4),
             Node(Kind.CUSTOMER, -1, 0, 4), Node(Kind.CUSTOMER, 0, 1, 7)),
            physics=Euclidean(10, 1), battery_kwh=12, payload_kg=10, horizon_h=2, fleet_limit=2,
        )
        partial = ((1,), (2,))
        repair = ExactRepair(instance)
        blocked, exhausted, _ = repair.solve(partial, (3,), deadline=perf_counter()+3)
        self.assertIsNone(blocked)
        self.assertTrue(exhausted)
        for result, plan in (repair.minimum(partial, maximum=1, wall_s=3),
                             repair.ejection_minimum(partial, lower=0, maximum=1, wall_s=3)):
            self.assertEqual(result['minimum'], 1)
            reassigned = {j for route, customers in enumerate(partial) for j in customers
                          if j not in plan.orders[route]}
            self.assertEqual(reassigned, set(result['moved']))
            self.assertEqual(plan.objective_h, validate_solution(instance, plan.paths).objective_h)
        if find_spec('scipy') is not None:
            from experiments.coordinated_repair import plan_record
            from experiments.coordinated_repair_assignment import separate

            result = separate(instance, partial, 0, 1, plan_record(plan),
                              {'wall_s_per_unrestricted_audit': 3, 'numerical_mip_bound_margin': 1e-6})
            self.assertTrue(result['exact'])
            self.assertEqual(result['lower_bound'], 1)

    @unittest.skipUnless(find_spec('scipy') is not None, 'The route-conflict audit uses optional SciPy')
    def test_route_conflict_is_infeasible_in_every_order(self):
        from experiments.coordinated_repair_assignment import RouteConflicts

        instance = Instance.from_points(
            'service-conflict',
            (Node(Kind.DEPOT, 0, 0), *[Node(Kind.CUSTOMER, x, 0, 1, service_h=.3) for x in (1, 2, 3)]),
            physics=Euclidean(100, 1), battery_kwh=20, payload_kg=10, horizon_h=.8, fleet_limit=2,
        )
        deadline = perf_counter()+3
        oracle = RouteConflicts(instance)
        group = instance.customers
        self.assertIsNone(oracle.route(group, deadline))
        self.assertEqual(oracle.minimal_conflict(group, deadline), set(group))
        for pair in itertools.combinations(group, 2):
            self.assertIsNotNone(oracle.route(pair, deadline))

    def test_pruned_objective_agrees_with_exhaustive_permutation(self):
        instance = Instance.from_points(
            'charged-permutation',
            (Node(Kind.DEPOT, 0, 0), Node(Kind.CUSTOMER, 2, 0, 1),
             Node(Kind.CUSTOMER, 5, 0, 1, window_h=(0.4, 0.8)),
             Node(Kind.CUSTOMER, 7, 0, 1), Node(Kind.CUSTOMER, -2, 0, 1),
             Node(Kind.STATION, 4, 0, curve=Curve((0, 4, 8), (0, 0.1, 0.4)))),
            physics=Euclidean(10, 1), battery_kwh=8, payload_kg=3, horizon_h=3, fleet_limit=2,
        )
        direct = FrontierEngine(instance)
        objectives = []
        for sequence in itertools.permutations(instance.customers):
            for split in range(1, len(sequence)):
                left, right = sequence[:split], sequence[split:]
                if tuple(j for j in left if j in (1, 2)) != (1, 2):
                    continue
                routes = [direct.solve(order) for order in (left, right)]
                if all(route.status == Status.FEASIBLE for route in routes):
                    objectives.append(validate_solution(instance, [r.stops for r in routes]).objective_h)
        repair = ExactRepair(instance)
        retained, pending = ((1, 2), ()), (3, 4)
        plan, exhausted, _ = repair.solve(retained, pending, deadline=perf_counter()+3)
        self.assertTrue(exhausted)
        self.assertAlmostEqual(plan.objective_h, min(objectives))
        self.assertTrue(any(stop.charge_kwh > 0 for path in plan.paths for stop in path))
        saved, exhausted, _ = repair.solve(retained, pending, deadline=perf_counter(), incumbent=plan)
        self.assertIs(saved, plan)
        self.assertFalse(exhausted)
