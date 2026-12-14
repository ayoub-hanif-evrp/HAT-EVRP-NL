from itertools import permutations
from math import inf
from pathlib import Path
from time import perf_counter
from unittest import TestCase, mock

from rf_nco.charging import FixedOrderResult, Status
from rf_nco.data import parse_montoya
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node
from rf_nco.rl_v2.pricing import BridgePricing
from rf_nco.rl_v2.state import BridgeSearch, SearchState
from rf_nco.validate import TIME_TOL_H, validate_solution


class NoAssembly:
    timeouts = 0

    def solve(self, *_):
        return None


def native_fixture():
    return parse_montoya(Path(__file__).resolve().parents[1] /
                         'dataset/montoya-et-al-2017/tc0c10s3cf1.xml')


def charged_fixture():
    curve = Curve((0, 3, 7), (0, .1, .5))
    return Instance.from_points(
        'charged-chain', (Node(Kind.DEPOT, 0, 0),
        Node(Kind.CUSTOMER, 3, 0, service_h=.2), Node(Kind.CUSTOMER, 8, 0, service_h=.2),
        Node(Kind.CUSTOMER, 11, 0, service_h=.2), Node(Kind.STATION, 4, 1, curve=curve),
        Node(Kind.STATION, 9, 1, curve=curve)), physics=Euclidean(20, 1),
        battery_kwh=7, payload_kg=1, horizon_h=6, vehicle_cost_h=0, mode='montoya',
    )


def quadratic_endpoint(order, p):
    p.prepare_gaps()
    walk = (0, *order, 0)
    edges = tuple(zip(walk, walk[1:]))
    prefix = [0.]
    for a, b in edges:
        prefix.append(prefix[-1] + p.matrix[a][b])
    reach = p.range + p.range_slack
    ending = inf
    labels = []

    def endpoint(a, b, allowance):
        return min((max(0., p.matrix[a][s] + p.matrix[s][b] - p.matrix[a][b])
                    for s in p.i.stations if p.matrix[a][s] <= allowance), default=inf)

    for j, (a, b) in enumerate(edges):
        eligible = (value for boundary, value in labels
                    if boundary >= prefix[j] + p.access[a] - reach - 1e-12)
        incoming = min(eligible, default=inf)
        begin = endpoint(a, b, reach - prefix[j])
        tail = endpoint(b, a, reach - prefix[-1] + prefix[j + 1])
        ending = min(ending, incoming + tail, max(begin, tail))
        labels.append((prefix[j + 1] - p.access[b], min(begin, incoming + p.detour[a][b])))
    return ending


class BridgeStateTests(TestCase):
    def test_fixed_trial_equivalence_and_snapshot_replay(self):
        instance = native_fixture()
        old = BridgeSearch(instance, 17489)
        resumed = SearchState(BridgeSearch(instance, 17489), (10.,))
        future = perf_counter() + 500
        stop = RuntimeError('fixed trial limit')

        with mock.patch('rf_nco.montoya_search.perf_counter', return_value=future), \
             mock.patch('rf_nco.rl_v2.state.perf_counter', return_value=future):
            resumed.started, resumed.end, resumed.next_assembly = future, future + 10., future + 1.
            resumed.advance(NoAssembly(), trials=1)
            snapshot = resumed.snapshot()
            first = resumed.restore(snapshot)
            second = resumed.restore(snapshot)
            self.assertEqual(first.snapshot().digest(), snapshot.digest())
            self.assertIsNot(first.search.p.cache, second.search.p.cache)
            self.assertIsNot(first.search.p.endpoint.entries, second.search.p.endpoint.entries)
            self.assertIsNot(first.search.pool.columns, second.search.pool.columns)
            self.assertIsNot(first.search.pool.origins, second.search.pool.origins)
            self.assertIsNot(first.search.random, second.search.random)
            first.advance(NoAssembly(), trials=2)
            self.assertEqual(second.trial, 1)
            second.advance(NoAssembly(), trials=2)
            self.assertEqual(first.snapshot().digest(), second.snapshot().digest())
            with mock.patch.object(old, 'ruin', side_effect=stop):
                with self.assertRaisesRegex(RuntimeError, 'fixed trial limit'):
                    next(old.trajectory((10.,), future, NoAssembly()))

        self.assertEqual(first.trial, 3)
        self.assertEqual(old.pool.columns, first.search.pool.columns)
        self.assertEqual(old.counts, first.search.counts)
        self.assertEqual(old.p.statistics(), first.search.p.statistics())
        self.assertEqual(old.random.getstate(), first.search.random.getstate())
        self.assertAlmostEqual(first.value, validate_solution(instance, [r.stops for r in first.best]).literature_h)

    def test_endpoint_quadratic_and_certified_bound(self):
        for instance in (charged_fixture(), native_fixture()):
            pricing = BridgePricing(instance, endpoint_access=True)
            loose = BridgePricing(instance, endpoint_access=False)
            candidates = permutations(instance.customers) if len(instance.customers) < 4 else (
                tuple(instance.customers[j:j+6]) for j in range(5)
            )
            for order in candidates:
                lower = pricing.lower(order)
                self.assertGreaterEqual(lower + TIME_TOL_H, loose.lower(order))
                if pricing.direct(order)[0] > pricing.range + pricing.range_slack:
                    self.assertAlmostEqual(pricing.station_gaps(order), quadratic_endpoint(order, pricing))
                physical = loose.price(order, perf_counter() + 1)
                if physical is not None:
                    self.assertLessEqual(lower, physical.cost + TIME_TOL_H)

    def test_status_retry_and_prepared_cache_isolation(self):
        instance = charged_fixture()
        order = instance.customers
        p = BridgePricing(instance, strict_status=True, backoff=2)
        p.reference = p.make_reference()
        original = p.reference.solve
        with mock.patch.object(p.reference, 'solve', return_value=FixedOrderResult(Status.UNKNOWN)):
            self.assertIsNone(p.price(order, perf_counter() + 1))
            self.assertNotIn(order, p.cache)
            self.assertIsNone(p.price(order, perf_counter() + 1))
            self.assertEqual(p.counts['unresolved_deferred'], 1)
        self.assertEqual(p.reference.solve, original)
        priced = p.price(order, perf_counter() + 1)
        self.assertEqual(p.counts['unresolved_retries'], 1)
        self.assertIsNotNone(priced)
        branch = p.fork()
        self.assertEqual(branch.cache_record()[7], p.cache_record()[7])
        self.assertIsNot(branch.reference._oracle._cache, p.reference._oracle._cache)
        first = p.reference._oracle._adapter.prepared
        second = branch.reference._oracle._adapter.prepared
        self.assertIsNot(first.pair.entries, second.pair.entries)
        self.assertEqual(tuple(first.pair.entries), tuple(second.pair.entries))
        one, two = next(iter(second.pair.entries.values()))
        self.assertFalse(one.flags.writeable)
        self.assertFalse(two.flags.writeable)

    def test_late_candidate_does_not_change_any_incumbent(self):
        instance = native_fixture()
        state = SearchState(BridgeSearch(instance, 17), (2.,))
        state.advance(NoAssembly(), trials=0)
        before = state.best, state.value, tuple(state.witnesses)
        self.assertFalse(state.save(state.best[:-1], perf_counter()))
        self.assertEqual(before, (state.best, state.value, tuple(state.witnesses)))
