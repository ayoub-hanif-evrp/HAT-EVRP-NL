"""Resumable original search schedule and isolated counterfactual snapshots."""

from copy import copy
from dataclasses import dataclass
from hashlib import sha256
from math import fsum, inf
from pickle import dumps
from random import Random
from time import perf_counter

from ..montoya_assembly import AssemblyWorker, optimization_dependencies
from ..montoya_pricing import EPS
from ..montoya_search import MontoyaSearch, RoutePool, SearchResult
from ..validate import TIME_TOL_H, validate_solution
from .pricing import BridgePricing


class TracedPool(RoutePool):
    def __init__(self, customers):
        super().__init__(customers)
        self.origins = {}
        self.origin = 'B0'

    def add(self, route):
        key = sum(1 << j for j in route.order)
        prior = self.columns.get(key)
        if prior is None or prior.cost > route.cost + EPS:
            self.columns[key] = route
            self.origins[key] = self.origin


class BridgeSearch(MontoyaSearch):
    def __init__(self, instance, seed, *, endpoint_access=True, strict_status=False, backoff=0):
        super().__init__(instance, seed, endpoint_access=endpoint_access)
        self.strict_status = strict_status
        self.backoff = backoff

    def make_pricing(self):
        return BridgePricing(self.i, endpoint_access=self.endpoint_access,
                             strict_status=self.strict_status, backoff=self.backoff)

    def initialize(self):
        super().initialize()
        self.pool = TracedPool(self.customers)

    def fork(self):
        branch = copy(self)
        branch.random = Random()
        branch.random.setstate(self.random.getstate())
        branch.p = self.p.fork()
        branch.singletons = self.singletons.copy()
        branch.counts = self.counts.copy()
        branch.neighbors = self.neighbors.copy()
        branch.pool = copy(self.pool)
        branch.pool.columns = self.pool.columns.copy()
        branch.pool.origins = self.pool.origins.copy()
        return branch


@dataclass(frozen=True, slots=True)
class Snapshot:
    search: BridgeSearch
    fingerprint: str
    cuts: tuple
    elapsed: float
    next_assembly_elapsed: float
    current: tuple
    best: tuple
    value: float
    elite: tuple
    trial: int
    history: tuple
    witnesses: tuple
    checkpoints: tuple
    ready: bool

    def digest(self, *, include_clock=True):
        s = self.search
        clock = (self.elapsed, self.next_assembly_elapsed, self.history) if include_clock else ()
        record = (
            self.fingerprint, self.cuts, clock, self.current, self.best, self.value, self.elite, self.trial,
            self.ready, s.endpoint_access, s.strict_status, s.backoff, s.random.getstate(),
            tuple(s.pool.columns.items()), tuple(s.pool.origins.items()), s.pool.origin,
            tuple(s.singletons.items()), tuple(sorted(s.counts.items())), s.p.cache_record(),
            tuple((cut, None if found is None else found[1:], effort)
                  for cut, found, effort in self.checkpoints),
        )
        return sha256(dumps(record, protocol=5)).hexdigest()


class SearchState:
    """One independently validated incumbent and trial cursor, with external worker ownership."""

    def __init__(self, search, cuts, *, started=None):
        if not cuts or cuts[0] <= 0 or tuple(sorted(set(cuts))) != tuple(cuts):
            raise ValueError('Expected increasing positive wall-clock cuts')
        self.search = search
        self.cuts = tuple(cuts)
        self.started = perf_counter() if started is None else started
        self.end = self.started + self.cuts[-1]
        self.next_assembly = self.started + min(1., self.cuts[-1] / 2)
        self.current = self.best = self.elite = ()
        self.value = inf
        self.trial = 0
        self.history, self.witnesses, self.checkpoints = [], [], []
        self.ready = False

    def _checkpoints(self, *, finalize=False):
        while len(self.checkpoints) < len(self.cuts):
            cut = self.cuts[len(self.checkpoints)]
            if not finalize and perf_counter() < self.started + cut:
                break
            chosen = next((item for item in reversed(self.witnesses) if item[0] < cut), None)
            self.checkpoints.append((cut, chosen, self.effort()))

    def effort(self):
        s = self.search
        return s.p.statistics() | dict(s.counts)

    def save(self, routes, deadline):
        if routes is None or perf_counter() >= deadline:
            self._checkpoints()
            return False
        objective = fsum(r.cost for r in routes)
        if objective >= self.value - EPS:
            self._checkpoints()
            return False
        checked = validate_solution(self.search.i, [route.stops for route in routes])
        now = perf_counter()
        if now >= min(self.end, deadline):
            self._checkpoints()
            return False
        if abs(checked.literature_h - objective) > TIME_TOL_H:
            raise ValueError('Search and independent native objective disagree')
        self.best, self.value = tuple(routes), checked.literature_h
        self.history.append((now - self.started, self.value))
        self.witnesses.append((now - self.started, self.value, self.best))
        self._checkpoints()
        return True

    def initialize(self, deadline):
        if self.ready:
            raise RuntimeError('Search already initialized')
        s = self.search
        self.ready = True
        s.initialize()
        for customer in s.i.customers:
            route = s.p.constructive((customer,)) if perf_counter() < deadline else None
            if route is None:
                route = s.price((customer,), deadline, recover=True)
            if route is None:
                return
            s.pool.add(route)
            s.singletons[customer] = route
        self.current = tuple(s.singletons.values())
        self.save(self.current, deadline)
        self.save(s.savings(min(deadline, perf_counter() + max(.13, .0018 * len(s.angular)))), deadline)
        for giant in (s.perturbed_tour(self.current, 2), s.angular, s.angular[::-1]):
            candidate = s.greedy_split(giant, min(deadline, perf_counter() + max(.1, .0015 * len(s.angular))))
            self.save(candidate, deadline)
        self.current = self.best or self.current

    def advance(self, worker, *, until=None, deadline=None, trials=None):
        """Continue B0. Soft breaks preserve trial slices, hard deadlines truncate them."""
        deadline = min(self.end, deadline) if deadline is not None else self.end
        until = min(deadline, until) if until is not None else deadline
        if not self.ready:
            self.initialize(deadline)
        stop_at = self.trial + trials if trials is not None else inf
        while self.current and self.trial < stop_at and perf_counter() < until:
            self._trial(worker, deadline)
        self._checkpoints()

    def _trial(self, worker, deadline):
        self._checkpoints()
        s = self.search
        trial = self.trial
        limit = min(deadline, perf_counter() + (.12 if not trial and len(self.current) <= 40
                                                else .6 if len(self.current) <= 80 else 1.5))
        if trial > 2 and trial % 13 == 0:
            candidate = s.savings(limit, randomized=True)
        elif trial <= 2 or trial % 7 == 0:
            candidate = s.split(s.perturbed_tour(self.best or self.current, trial), limit)
        else:
            base = s.random.choice(self.elite) if self.elite and trial % 11 == 0 else self.current
            candidate = s.ruin(base, trial, limit)
        if candidate is not None:
            self.save(candidate, deadline)
            size = len(s.i.customers)
            limit = min(deadline, perf_counter() + (.15 if size <= 40 else .6 if size <= 80 else 1.3))
            candidate = s.improve(candidate, limit, 4 if size <= 40 else 2, previous=self.current)
            self.save(candidate, deadline)
            attempted = fsum(r.cost for r in candidate)
            if attempted < fsum(r.cost for r in self.current) + EPS or (
                trial % 5 == 0 and attempted <= self.value * 1.035
            ):
                self.current = candidate
            if attempted <= self.value * 1.04 and candidate not in self.elite:
                self.elite = (*self.elite[-7:], candidate)
        now = perf_counter()
        if self.best and self.cuts[-1] >= .5 and self.next_assembly <= now < deadline - .022:
            remaining = self.end - perf_counter()
            slice_s = min(2., max(.015, remaining * .04))
            regional = s.regional and len(s.i.customers) >= 80 and s.counts['assemblies'] % 3 != 0
            region = s.region(self.best) if regional else None
            candidate = s.pool.assemble(self.best, min(deadline, perf_counter() + slice_s),
                                        6000, worker, region=region)
            s.counts['assemblies'] += 1
            s.counts['regional_assemblies'] += int(regional)
            if self.save(candidate, deadline):
                self.current = self.best
                s.counts['assembly_improvements'] += 1
                s.counts['regional_improvements'] += int(regional)
            self.next_assembly = perf_counter() + min(6., .45 + .12 * s.counts['assemblies'])
        self.trial += 1

    def snapshot(self):
        if not self.ready:
            raise RuntimeError('Initialize search before creating a snapshot')
        elapsed = perf_counter() - self.started
        return Snapshot(self.search.fork(), self.search.i.fingerprint(), self.cuts, elapsed,
                        self.next_assembly - self.started, self.current, self.best, self.value,
                        self.elite, self.trial, tuple(self.history), tuple(self.witnesses),
                        tuple(self.checkpoints), self.ready)

    @classmethod
    def restore(cls, snapshot, *, now=None):
        now = perf_counter() if now is None else now
        state = cls(snapshot.search.fork(), snapshot.cuts, started=now - snapshot.elapsed)
        state.next_assembly = state.started + snapshot.next_assembly_elapsed
        state.current, state.best, state.value = snapshot.current, snapshot.best, snapshot.value
        state.elite, state.trial, state.ready = snapshot.elite, snapshot.trial, snapshot.ready
        state.history = list(snapshot.history)
        state.witnesses = list(snapshot.witnesses)
        state.checkpoints = list(snapshot.checkpoints)
        return state

    def result(self, worker):
        self._checkpoints(finalize=True)
        effort = self.effort() | {'columns': len(self.search.pool.columns),
                                  'assembly_timeouts': worker.timeouts}
        return SearchResult(self.best, self.value if self.best else None, tuple(self.history),
                            tuple(self.checkpoints), effort, perf_counter() - self.started)


def run_bridge(instance, seed, cuts, **pricing):
    if cuts[-1] >= .5:
        optimization_dependencies()
    worker = AssemblyWorker()
    state = SearchState(BridgeSearch(instance, seed, **pricing), cuts)
    try:
        if cuts[-1] >= 2.:
            worker.start()
        state.advance(worker)
    finally:
        worker.close()
    return state.result(worker)
