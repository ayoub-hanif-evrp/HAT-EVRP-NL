import itertools
import unittest
from pathlib import Path
from time import perf_counter

from rf_nco.charging import FixedOrderReference, Status
from rf_nco.data import parse_montoya
from rf_nco.frontier import FrontierEngine
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node
from rf_nco.montoya_pricing import MontoyaPricing
from rf_nco.montoya_search import MontoyaSearch
from rf_nco.validate import validate_solution


class MontoyaSearchTests(unittest.TestCase):
    def test_gap_bound_is_between_linear_relaxation_and_physical_price(self):
        curve=Curve((0,3,7),(0,.1,.5))
        instance=Instance.from_points(
            'separated-charging-gaps',
            (Node(Kind.DEPOT,0,0),Node(Kind.CUSTOMER,3,0,service_h=.2),
             Node(Kind.CUSTOMER,8,0,service_h=.2),Node(Kind.CUSTOMER,11,0,service_h=.2),
             Node(Kind.STATION,4,1,curve=curve),Node(Kind.STATION,9,1,curve=curve)),
            physics=Euclidean(20,1),battery_kwh=7,payload_kg=1,horizon_h=6,vehicle_cost_h=0.,mode='montoya')
        screened=MontoyaPricing(instance)
        scalar=MontoyaPricing(instance,resource=False)
        physical=FrontierEngine(instance)
        stock=FixedOrderReference(instance)
        prepared=FixedOrderReference(instance,prepared=True)
        strict=0
        for order in itertools.permutations(instance.customers):
            baseline=scalar.lower(order)
            bound=screened.lower(order)
            self.assertGreaterEqual(bound+1e-9,baseline)
            result=physical.solve(order)
            original,accelerated=stock.solve(order),prepared.solve(order)
            self.assertEqual(original.status,accelerated.status)
            if accelerated.status==Status.FEASIBLE:
                self.assertAlmostEqual(original.duration_h,accelerated.duration_h,places=9)
            if result.status==Status.FEASIBLE:
                strict+=bound>baseline+1e-8
                self.assertLessEqual(bound,result.duration_h-.6+1e-7)
        self.assertGreater(strict,0)

    def test_timed_solver_yields_independently_validated_native_schedule(self):
        folder=Path(__file__).resolve().parents[1]/'dataset/montoya-et-al-2017'
        instance=parse_montoya(folder/'tc0c10s3cf1.xml')
        engine=MontoyaSearch(instance,314159)
        result=engine.solve((.18,.28))
        self.assertIsNotNone(result.objective_h)
        for cutoff, chosen, _ in result.checkpoints:
            self.assertIsNotNone(chosen)
            elapsed,objective,routes=chosen
            self.assertLess(elapsed,cutoff)
            self.assertAlmostEqual(validate_solution(instance,[r.stops for r in routes]).literature_h,objective)

    def test_truncated_split_preserves_customer_coverage(self):
        folder=Path(__file__).resolve().parents[1]/'dataset/montoya-et-al-2017'
        instance=parse_montoya(folder/'tc0c10s3cf1.xml')
        engine=MontoyaSearch(instance,314159)
        engine.initialize()
        deadline=perf_counter()+1.
        engine.singletons={j:engine.price((j,),deadline,recover=True) for j in instance.customers}
        result=engine.split(instance.customers,perf_counter())
        self.assertEqual(tuple(j for r in result for j in r.order),instance.customers)
