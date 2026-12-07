import unittest

from rf_nco.bidirectional import Bidirectional
from rf_nco.charging import Status
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node


class BidirectionalTests(unittest.TestCase):
    def test_clock_boundary_falls_back_to_forward_pricing(self):
        i = Instance.from_points("brf-boundary", (Node(Kind.DEPOT,0,0), Node(Kind.CUSTOMER,5,0,1)),
                                 physics=Euclidean(10,1), battery_kwh=20, payload_kg=4, horizon_h=1, fleet_limit=1)
        b = Bidirectional(i)
        join, price, delta = b.delta_hours((),1,())
        self.assertEqual(join.status, Status.UNKNOWN)
        self.assertEqual(price.status, Status.FEASIBLE)
        self.assertAlmostEqual(delta, 1.0+i.vehicle_cost_h)

    def test_reflected_charge_supports_nonlinear_deadline(self):
        i = Instance.from_points("brf-middle", (Node(Kind.DEPOT,0,0),
            Node(Kind.CUSTOMER,6,0,20,window_h=(0,.75)), Node(Kind.CUSTOMER,11,0,30,window_h=(0,.79)),
            Node(Kind.STATION,3,0,curve=Curve((0,6,12),(0,.2,.8))),
            Node(Kind.STATION,14,0,curve=Curve((0,6,12),(0,.12,.42)))),
            physics=Euclidean(20,1),battery_kwh=12,payload_kg=80,horizon_h=2.4,fleet_limit=1)
        b = Bidirectional(i)
        first = b.delta_hours((),1,(2,))
        second = b.delta_hours((1,),2,())
        self.assertEqual(first[0].status, Status.FEASIBLE)
        self.assertEqual(second[0].status, Status.FEASIBLE)
        self.assertAlmostEqual(first[1].duration_h,second[1].duration_h)
        self.assertGreater(sum(s.charge_kwh for s in first[1].stops),0.0)
