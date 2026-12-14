from importlib.util import find_spec
from time import perf_counter
from unittest import TestCase, mock, skipUnless

from rf_nco.instance import Euclidean, Instance, Kind, Node
from rf_nco.montoya_pricing import Route
from rf_nco.rl_v2.chains import Chain, Move, commit
from rf_nco.rl_v2.master_worker import InterventionWorker
from rf_nco.rl_v2.state import BridgeSearch, SearchState


class InterventionTests(TestCase):
    def setup_chain(self):
        points = ((0, 0), (10, 0), (10, 1), (-5, 8), (-6, 8), (-5, -8), (-6, -8))
        instance = Instance.from_points(
            'three-crossed-routes',
            tuple(Node(Kind.DEPOT if j == 0 else Kind.CUSTOMER, x, y)
                  for j, (x, y) in enumerate(points)),
            physics=Euclidean(20., 1.), battery_kwh=100., payload_kg=1., horizon_h=10.,
            vehicle_cost_h=0., mode='montoya',
        )
        search = BridgeSearch(instance, 123, strict_status=True)
        state = SearchState(search, (3.,))
        search.initialize()
        state.ready = True
        state.current = tuple(search.p.constructive(order) for order in ((1, 3), (4, 5), (6, 2)))
        for route in state.current:
            search.pool.add(route)
        state.save(state.current, state.end)
        return state

    def test_chain_rolls_back_until_closed_then_changes_three_routes(self):
        state = self.setup_chain()
        cost = state.value
        routes = state.current
        pool = state.search.pool.columns.copy()
        chain = Chain.open(routes, 0, 3)
        step = chain.move(Move(1, 0, 5))
        self.assertEqual(step.pending, 5)
        self.assertEqual(commit(state, step, state.end), 'incomplete')
        self.assertEqual(state.current, routes)
        self.assertEqual(state.search.pool.columns, pool)
        with self.assertRaises(ValueError):
            step.move(Move(1, 0, 3))
        closed = step.move(Move(2, 0, 2)).move(Move(0, 1))
        self.assertEqual(commit(state, closed, perf_counter()), 'late')
        self.assertEqual(state.search.pool.columns, pool)
        self.assertEqual(commit(state, closed, state.end), 'incumbent')
        self.assertLess(state.value, cost)
        self.assertEqual({tuple(sorted(r.order)) for r in state.best}, {(1, 2), (3, 4), (5, 6)})
        self.assertEqual(list(state.search.pool.origins.values()).count('ejection_chain'), 3)

    @skipUnless(find_spec('scipy'), 'Install the optimization extra to run the restricted-master LP test')
    def test_master_dual_sign_and_complementary_slackness(self):
        from rf_nco.rl_v2.dual import lp_duals, reduced_cost

        routes = (Route((1,), 2., ()), Route((2,), 2., ()), Route((1, 2), 3., ()))
        result = lp_duals((1, 2), routes, perf_counter() + 2.)
        self.assertIsNotNone(result)
        prices = result.amounts()
        self.assertAlmostEqual(result.objective_h, 3.)
        self.assertAlmostEqual(sum(prices.values()), result.objective_h)
        self.assertAlmostEqual(reduced_cost((1, 2), 3., prices), 0.)
        self.assertLess(reduced_cost((1, 2), 2.9, prices), 0.)
        with self.assertRaises(ValueError):
            reduced_cost((1, 1), 3., prices)

    def test_cold_master_never_sends_work_into_unready_pipe(self):
        worker = InterventionWorker()
        worker.process = mock.Mock()
        worker.channel = mock.Mock()
        worker.channel.poll.return_value = False
        self.assertIsNone(worker.solve(1, [1.], [0], [0], perf_counter() + 1.))
        worker.channel.send.assert_not_called()
