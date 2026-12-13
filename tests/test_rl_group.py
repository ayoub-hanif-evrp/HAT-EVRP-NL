from collections import Counter
from importlib.util import find_spec
from math import fsum
from random import Random
from time import perf_counter
from types import SimpleNamespace
import unittest

import numpy as np

from rf_nco.charging import FixedOrderResult, Status
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node
from rf_nco.montoya_pricing import MontoyaPricing
from rf_nco.rl_env import NativeDraw, classical_choice, generated
from rf_nco.rl_group import GroupFeatures, GroupSearch, legal_group_cap, legal_next
from rf_nco.validate import Stop, validate_solution


class NoAssembly:
    def solve(self,*args):
        return None


class SharedTransition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.instance = generated(NativeDraw(91221,12,'no_charge','uniform'))

    def initial(self):
        search = GroupSearch(self.instance,1981)
        search.initialize()
        search.singletons = {j:search.p.constructive((j,)) for j in search.i.customers}
        return search,tuple(search.singletons.values())

    def test_legal_cap_and_nonlocal_selection(self):
        lengths = (22,22,50)
        cap = legal_group_cap(lengths)
        self.assertEqual(cap,44)
        self.assertEqual(legal_next(lengths,cap,()),((0,1),False))
        self.assertEqual(legal_next(lengths,cap,(1,0)),((),True))

    def test_rebuild_reduces_route_count_and_preserves_frozen_routes(self):
        search,routes = self.initial()
        rebuilt = search.rebuild(routes,(0,1,2),perf_counter()+1.,NoAssembly())
        self.assertIsNotNone(rebuilt)
        self.assertEqual(rebuilt[:9],routes[3:])
        self.assertLess(len(rebuilt),len(routes))
        check = validate_solution(search.i,[r.stops for r in rebuilt])
        self.assertAlmostEqual(check.literature_h,fsum(r.cost for r in rebuilt))
        self.assertGreater(search.counts['regional_new_columns'],0)
        self.assertIsNone(search.rebuild(routes,(0,1),perf_counter()-1.,NoAssembly()))
        with self.assertRaises(ValueError):
            search.rebuild(routes,(0,0),perf_counter()+1.,NoAssembly())

    def test_shared_features_are_equivariant_and_actions_legal(self):
        search,routes = self.initial()
        features = GroupFeatures(search)
        def observe(rs):
            return features.build(rs,Counter(),{},Counter(),0,2.,5.,10.,10.)
        normal = observe(routes)
        order = np.arange(len(routes))[::-1]
        reversed_order = observe(routes[::-1])
        np.testing.assert_allclose(normal[0][order],reversed_order[0])
        np.testing.assert_allclose(normal[1][order][:,order],reversed_order[1])
        for arm in ('B1','B2','B3'):
            chosen = classical_choice(normal,arm,Random(11))
            self.assertIn(len(chosen),range(2,5))
            self.assertEqual(len(chosen),len(set(chosen)))

    def test_unresolved_price_retries_and_repeated_station_is_checked(self):
        curve = Curve((0,3,5),(0,.2,.45))
        instance = Instance.from_points('repeated-station',
            (Node(Kind.DEPOT,0,0),Node(Kind.CUSTOMER,4,0),Node(Kind.STATION,2,0,curve=curve)),
            physics=Euclidean(10,1),battery_kwh=5,payload_kg=1,horizon_h=3,vehicle_cost_h=0.,mode='montoya')
        stops = (Stop(0),Stop(2,1),Stop(1),Stop(2,2),Stop(0))
        responses = iter((FixedOrderResult(Status.UNKNOWN),FixedOrderResult(Status.FEASIBLE,stops)))
        pricing = MontoyaPricing(instance,strict_status=True)
        pricing.reference = SimpleNamespace(solve=lambda *args,**kwargs:next(responses))
        self.assertIsNone(pricing.price((1,),perf_counter()+1.))
        self.assertNotIn((1,),pricing.cache)
        recovered = pricing.price((1,),perf_counter()+1.)
        self.assertEqual(recovered.stops,stops)
        self.assertAlmostEqual(recovered.cost,validate_solution(instance,(stops,)).literature_h)
        self.assertIs(pricing.price((1,),perf_counter()+1.),recovered)


@unittest.skipUnless(find_spec('torch'),'PPO tests require the RL dependency')
class ActorCritic(unittest.TestCase):
    def test_path_probability_masks_and_permutation(self):
        import torch
        from rf_nco.rl_policy import RoutePolicy, batch

        torch.set_num_threads(1)
        torch.manual_seed(17)
        policy = RoutePolicy()
        rng = np.random.default_rng(517)
        routes = rng.normal(size=(4,22)).astype(np.float32)
        edges = rng.normal(size=(4,4,11)).astype(np.float32)
        context = np.zeros(5,dtype=np.float32)
        lengths = (6,10,18,40)
        observation = (routes,edges,context,lengths)
        actions,ll,_,value = policy(batch((observation,)),generator=torch.Generator().manual_seed(11))
        _,replay,_,_ = policy(batch((observation,)),actions)
        torch.testing.assert_close(ll,replay)
        self.assertNotIn(3,actions[0].tolist())
        permutation = np.asarray([2,0,3,1])
        inverse = np.argsort(permutation)
        obs_new = (routes[permutation],edges[permutation][:,permutation],context,tuple(lengths[j] for j in permutation))
        moved = torch.as_tensor([[inverse[a] if a>=0 else -1 for a in actions[0].tolist()]])
        _,transformed,_,value_new = policy(batch((obs_new,)),moved)
        torch.testing.assert_close(ll,transformed)
        torch.testing.assert_close(value,value_new)

    def test_termination_and_truncation(self):
        from experiments.rl_train import generalized_advantage

        values, successors = [3.,4.],[4.,10.]
        np.testing.assert_allclose(generalized_advantage([2.,5.],values,successors,[False,True],1.,1.),[4.,1.])
        np.testing.assert_allclose(generalized_advantage([2.,5.],values,successors,[False,False],1.,1.),[14.,11.])
        np.testing.assert_allclose(generalized_advantage([2.,5.],values,successors,[False,True],0.,.95),[-1.,1.])
