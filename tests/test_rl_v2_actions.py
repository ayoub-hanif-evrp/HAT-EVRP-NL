from importlib.util import find_spec
from math import expm1, fsum
from time import perf_counter
from types import SimpleNamespace
from unittest import TestCase, mock, skipUnless

from rf_nco.instance import Euclidean, Instance, Kind, Node
from rf_nco.montoya_pricing import Route
from rf_nco.rl_v2.chains import Chain, Move, commit
from rf_nco.rl_v2.closure import SegmentDraft, SegmentMove, closure_proposals, diverse_roots
from rf_nco.rl_v2.environment import CLOSURE_SECONDS
from rf_nco.rl_v2.features import OPERATORS, macro_menu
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

    def test_segment_exchange_conserves_customers_until_transactional_commit(self):
        state = self.setup_chain()
        routes = state.current
        draft = SegmentDraft.open(routes, (0, (1, 3)), 3)
        with self.assertRaises(ValueError):
            draft.move(SegmentMove(0, 0, None))
        transferred = draft.move(SegmentMove(1, 0, (4, 5), reverse=True))
        self.assertEqual(transferred.orders[1], (3, 1))
        self.assertEqual(commit(state, transferred, state.end), 'incomplete')
        self.assertEqual(state.current, routes)
        closed = transferred.move(SegmentMove(2, 0, (2,))).move(SegmentMove(0, 0, None))
        self.assertIsNone(closed.pending)
        self.assertEqual(len(closed.changed), 3)
        self.assertEqual(sorted(j for order in closed.orders for j in order), list(range(1, 7)))

    def test_screened_proposals_use_the_same_joint_bound(self):
        state = self.setup_chain()
        roots = diverse_roots(state.search, state.current, limit=4, mixed_lengths=True)
        self.assertTrue(any(len(segment) == 1 for _, segment in roots))
        self.assertTrue(any(len(segment) > 1 for _, segment in roots))
        draft = SegmentDraft.open(state.current, roots[0], 4)
        for mode in (False, True):
            proposals = closure_proposals(state.search, draft, state.end, screened=mode)
            self.assertTrue(proposals)
            for offer in proposals:
                child = draft.move(offer.move)
                reference = fsum(state.search.p.lower(child.orders[j])-state.current[j].cost
                                 for j in child.changed)
                self.assertAlmostEqual(offer.joint_h, reference)

    def test_fragment_partition_conservation_and_exact_objective(self):
        from random import Random
        from rf_nco.rl_v2.fragments import partitions, intervene

        state = self.setup_chain()
        group, candidates = partitions(state, Random(7))
        self.assertGreater(len(candidates), 1)
        source = sorted(j for i in group for j in state.best[i].order)
        snapshot = state.snapshot()
        for p in candidates:
            self.assertEqual(sorted(j for route in p['orders'] for j in route), source)
            fork = SearchState.restore(snapshot)
            status, residual = intervene(fork,group,p,fork.end)
            self.assertTrue(all(v >= -1e-7 for v in residual))
            self.assertLessEqual(fork.value,snapshot.value)
            if status == 'incumbent':
                self.assertLess(fork.value,snapshot.value)

    @skipUnless(find_spec('scipy'), 'Install the optimization extra to run dual tests')
    def test_dual_generation_prices_an_earlier_completed_order(self):
        from rf_nco.rl_v2.dual import ColumnMove, sequential_columns

        pool = SimpleNamespace(columns={}, add=mock.Mock())
        state = SimpleNamespace(search=SimpleNamespace(customers=(1,), pool=pool))
        dual = SimpleNamespace(amounts=lambda: {1: 3., 2: 1., 3: 1.})
        early = ColumnMove((1, 2), 2, False, 1., -1., 0., 4.)
        late = ColumnMove((1, 2, 3), 3, False, 1., .4, 0., 5.)
        for retain in (False, True):
            with mock.patch('rf_nco.rl_v2.dual.column_moves', side_effect=[(early,), (late,), ()]), \
                    mock.patch('rf_nco.rl_v2.dual.exact_column') as exact:
                exact.side_effect = lambda search, order, prices, deadline, **settings: (
                    (Route(order, 1., ()), -1.) if order == early.order else None)
                result = sequential_columns(state, dual, perf_counter()+1., lambda order, moves: 0,
                                            retain_intermediate=retain)
                self.assertEqual(result['negative'], int(retain))
                self.assertEqual([call.args[1] for call in exact.call_args_list],
                                 [early.order, late.order] if retain else [late.order])

    def test_residual_effort_menu_masks_options_that_cannot_fit(self):
        state = self.setup_chain()
        with mock.patch('rf_nco.rl_v2.features.perf_counter', return_value=state.end-1.32):
            menu = macro_menu(state, {}, closure_search=True, effort_seconds=CLOSURE_SECONDS,
                              decision_deadline=state.end-1.)
        self.assertAlmostEqual(expm1(6*float(menu.context[1])), .32, places=6)
        self.assertNotIn(OPERATORS.index('dual'), menu.operators)
        self.assertIn(OPERATORS.index('chain'), menu.operators)
        self.assertTrue(all(tuple(mask) == (True, False, False) for mask in menu.efforts))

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
