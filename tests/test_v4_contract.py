from dataclasses import replace
from math import inf
from time import perf_counter
import unittest

from rf_nco.charging import Status
from rf_nco.environment import CLOSE, Environment
from rf_nco.frontier import FrontierEngine
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node
from rf_nco.validate import InvalidPlan, Stop, validate_route, validate_solution


def mechanism():
    return Instance.from_points("v4-middle-state", (
        Node(Kind.DEPOT,0,0), Node(Kind.CUSTOMER,6,0,20,window_h=(0,0.75)),
        Node(Kind.CUSTOMER,11,0,30,window_h=(0,0.79)),
        Node(Kind.STATION,3,0,curve=Curve((0,6,12),(0,.2,.8))),
        Node(Kind.STATION,14,0,curve=Curve((0,6,12),(0,.12,.42)))),
        physics=Euclidean(20,1),battery_kwh=12,payload_kg=80,horizon_h=2.4,fleet_limit=1)


class TemporalFleetTests(unittest.TestCase):
    def test_window_bounds_apply_to_service_start(self):
        i = Instance.from_points("v4-start",(Node(Kind.DEPOT,0,0), Node(Kind.CUSTOMER,1,0,1,.2,window_h=(.5,.5))),
                                 physics=Euclidean(10,1),battery_kwh=12,payload_kg=10,horizon_h=.8,fleet_limit=1)
        checked=validate_route(i,(Stop(0),Stop(1),Stop(0)))
        self.assertAlmostEqual(checked.wait_h,.4)
        self.assertAlmostEqual(checked.departure_h[1],.7)
        self.assertAlmostEqual(FrontierEngine(i).solve((1,)).duration_h,.8)
        later=replace(i,nodes=(i.nodes[0],replace(i.nodes[1],window_h=(0,.09))))
        self.assertEqual(FrontierEngine(later).solve((1,)).status,Status.PROVEN_INFEASIBLE)
        with self.assertRaises(InvalidPlan):
            validate_route(later,(Stop(0),Stop(1),Stop(0)))

    def test_middle_frontier_preserves_a_charge_dependent_deadline(self):
        i = mechanism()
        engine=FrontierEngine(i)
        frontier=engine.extend(engine.initial_frontier(),1).frontier
        self.assertAlmostEqual(frontier.minimum_time(0),.3)
        self.assertAlmostEqual(frontier.witness(0)[1],6)
        self.assertAlmostEqual(frontier.minimum_time(8),.5)
        self.assertAlmostEqual(frontier.minimum_time(9)+i.travel_h[1][2],.85)
        self.assertEqual(frontier.minimum_time(9.1),inf)
        both=engine.solve((1,2))
        self.assertEqual(both.status,Status.FEASIBLE)
        self.assertGreater(validate_solution(i,(both.stops,)).charge_h,0)
        k=next(j for j,s in enumerate(both.stops) if s.node==1)
        check=validate_route(i,both.stops)
        self.assertGreaterEqual(check.departure_kwh[k],8-1e-9)
        self.assertLess(check.departure_kwh[k],9)
        self.assertGreaterEqual(sum(s.node==3 for s in both.stops),2)

    def test_wait_can_absorb_precharge_time(self):
        i=mechanism()
        i=replace(i,nodes=(i.nodes[0],replace(i.nodes[1],window_h=(.52,.75)),*i.nodes[2:]))
        engine=FrontierEngine(i)
        prefix=engine.extend(engine.initial_frontier(),1).frontier
        self.assertAlmostEqual(prefix.minimum_time(0),.52)
        self.assertAlmostEqual(prefix.minimum_time(8),.52)
        self.assertGreaterEqual(prefix.witness(8)[1],8)

    def test_local_dead_end_with_one_vehicle_and_no_automatic_rescue(self):
        i=Instance.from_points("v4-dead-end",(Node(Kind.DEPOT,0,0),
                         Node(Kind.CUSTOMER,1,0,3,.15,window_h=(0,.9)),Node(Kind.CUSTOMER,3,0,3,window_h=(0,.4))),
                         physics=Euclidean(10,1),battery_kwh=12,payload_kg=10,horizon_h=1,fleet_limit=1)
        env=Environment(i)
        root=env.initial()
        self.assertEqual(env.transition(root,1,deadline=perf_counter()-1).status,Status.TIMEOUT)
        first=env.transition(root,1).state
        self.assertFalse(env.actions(first))
        self.assertFalse(env.deadline_load_allows_completion(first))
        self.assertEqual(env.transition(first,CLOSE).status,Status.PROVEN_INFEASIBLE)
        second=env.transition(root,2).state
        self.assertTrue(env.deadline_load_allows_completion(second))
        both=env.transition(second,1).state
        self.assertTrue(env.transition(both,CLOSE).state.terminal)
        with self.assertRaisesRegex(InvalidPlan,"Fleet limit"):
            validate_solution(i,((Stop(0),Stop(1),Stop(0)),(Stop(0),Stop(2),Stop(0))))
        with self.assertRaisesRegex(InvalidPlan,"Interior depot"):
            validate_route(i,(Stop(0),Stop(1),Stop(0),Stop(2),Stop(0)))
        self.assertEqual(FrontierEngine(replace(i,payload_kg=2)).solve((1,)).status,Status.PROVEN_INFEASIBLE)

    def test_deadline_load_requires_enough_capacity_on_later_routes(self):
        i = Instance.from_points("v4-residual-load", (Node(Kind.DEPOT,0,0),
            Node(Kind.CUSTOMER,1,0,1,.3,window_h=(0,.5)),
            Node(Kind.CUSTOMER,2,0,6,window_h=(0,.3)),
            Node(Kind.CUSTOMER,3,0,6,window_h=(0,.35))),
            physics=Euclidean(10,1),battery_kwh=12,payload_kg=10,horizon_h=1.5,fleet_limit=2)
        env = Environment(i)
        root = env.initial()
        impossible = env.transition(root,1).state
        self.assertFalse(env.deadline_load_allows_completion(impossible))
        promising = env.transition(root,2).state
        self.assertTrue(env.deadline_load_allows_completion(promising))


if __name__=="__main__":
    unittest.main()
