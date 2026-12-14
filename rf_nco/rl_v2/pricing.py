"""Independent pricing branches with separate status, cache and screening controls."""

from collections import OrderedDict
from copy import copy
from time import perf_counter

from ..montoya_pricing import MontoyaPricing

DEPLOYMENT_RETRY_BACKOFF = 2048
LEGACY_RETRY_BACKOFF = 24


class BoundCache:
    """LRU with inspectable contents so snapshots retain cache warmth."""

    def __init__(self, function, capacity, entries=()):
        self.function = function
        self.capacity = capacity
        self.entries = OrderedDict(entries)

    def __call__(self, first, second):
        entries = self.entries
        key = first, second
        value = entries.get(key)
        if value is not None:
            entries.move_to_end(key)
            return value
        value = entries[key] = self.function(first, second)
        if len(entries) > self.capacity:
            entries.popitem(last=False)
        return value


def _pair_cache(graph, entries=()):
    def immutable_pair(first, second):
        one, two = graph._pair(first, second)
        one.setflags(write=False)
        two.setflags(write=False)
        return one, two

    return BoundCache(immutable_pair, 1024, entries)


def _clone_reference(reference):
    target = copy(reference)
    oracle = target._oracle = copy(reference._oracle)
    for name in ('_cache', 'times_s', 'status_counts', 'route_lengths', 'latencies_s'):
        setattr(oracle, name, copy(getattr(oracle, name)))
    if oracle._adapter is not None:
        oracle._adapter = copy(oracle._adapter)
        graph = oracle._adapter.prepared
        if graph is not None:
            # Prepared graph data and the arrays returned by _pair are read-only.
            clone = oracle._adapter.prepared = copy(graph)
            clone.pair = _pair_cache(clone, graph.pair.entries)
    return target


def _clone_frontier(frontier):
    target = copy(frontier)
    target._cache = frontier._cache.copy()
    target._closed = frontier._closed.copy()
    return target


class BridgePricing(MontoyaPricing):
    def __init__(self, instance, *, endpoint_access=True, strict_status=False, backoff=0):
        super().__init__(instance, endpoint_access=endpoint_access,
                         strict_status=strict_status, energy_screen=False)
        self.endpoint = BoundCache(self._endpoint, 8192)
        self.backoff = backoff
        self.retry_queue = OrderedDict()
        self.requests = 0

    def make_reference(self):
        reference = super().make_reference()
        if reference._oracle._adapter is not None:
            graph = reference._oracle._adapter.prepared
            graph.pair = _pair_cache(graph)
        return reference

    def price(self, order, deadline, *, recover=False):
        if not self.strict_status:
            return MontoyaPricing.price(self, order, deadline, recover=recover)
        if perf_counter() >= deadline:
            return super().price(order, deadline, recover=recover)
        self.requests += 1
        retry_at = self.retry_queue.get(order)
        if retry_at is not None:
            if self.requests < retry_at and not recover:
                self.counts['unresolved_deferred'] += 1
                return None
            self.counts['unresolved_retries'] += 1
            del self.retry_queue[order]
        unresolved = self.counts['unknown'] + self.counts['error'] + self.counts['timeout']
        route = super().price(order, deadline, recover=recover)
        if route is not None:
            self.counts['feasible_prices'] += 1
        elif (
            self.counts['unknown'] + self.counts['error'] + self.counts['timeout'] > unresolved
        ):
            self.retry_queue[order] = self.requests + self.backoff
            if len(self.retry_queue) > 4096:
                self.retry_queue.popitem(last=False)
        return route

    def fork(self):
        result = copy(self)
        result.cache = self.cache.copy()
        result.bounds = self.bounds.copy()
        result.counts = self.counts.copy()
        result.retry_queue = self.retry_queue.copy()
        result.endpoint = BoundCache(result._endpoint, self.endpoint.capacity, self.endpoint.entries)
        if self.reference is not None:
            result.reference = _clone_reference(self.reference)
        if self.frontier is not None:
            result.frontier = _clone_frontier(self.frontier)
            result.bidirectional = copy(self.bidirectional)
            result.bidirectional.forward = result.frontier
            result.bidirectional.reverse = _clone_frontier(self.bidirectional.reverse)
            result.bidirectional._cache_gap = self.bidirectional._cache_gap.copy()
        return result

    def cache_record(self):
        reference = self.reference._oracle if self.reference else None
        graph = reference._adapter.prepared if reference and reference._adapter else None
        dual = self.bidirectional
        return (
            tuple(self.cache.items()), tuple(self.bounds.items()), tuple(self.endpoint.entries.items()),
            tuple(self.retry_queue.items()), self.requests, tuple(sorted(self.counts.items())),
            tuple(reference._cache.items()) if reference else (),
            tuple(graph.pair.entries) if graph else (),
            (tuple(dual.forward._cache.items()), tuple(dual.forward._closed.items()),
             tuple(dual.reverse._cache.items()), tuple(dual.reverse._closed.items()),
             tuple(dual._cache_gap.items())) if dual else (),
        )
