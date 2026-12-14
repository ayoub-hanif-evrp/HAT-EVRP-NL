"""Native Montoya route pricing and an admissible charging-gap bound."""

from bisect import bisect_right
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass
from functools import lru_cache
from math import fsum, inf
from time import perf_counter

import numpy as np

from .bidirectional import Bidirectional
from .charging import FixedOrderReference, Status
from .frontier import FrontierEngine
from .validate import ENERGY_TOL_KWH, TIME_TOL_H, Stop, validate_route


EPS = 1e-8


@dataclass(frozen=True, slots=True)
class Route:
    order: tuple
    cost: float
    stops: tuple


class MontoyaPricing:
    def __init__(self, instance, *, resource=True, prepared=True, endpoint_access=True,
                 strict_status=False, energy_screen=None):
        if instance.mode != 'montoya' or instance.euclidean is None:
            raise ValueError('Expected the original symmetric Montoya model')
        self.i = instance
        self.resource = resource
        self.prepared = prepared
        self.endpoint_access = endpoint_access
        self.strict_status = strict_status
        self.energy_screen = strict_status if energy_screen is None else energy_screen
        self.matrix = instance.travel_h
        self.service = tuple(node.service_h for node in instance.nodes)
        self.rate = instance.euclidean.energy_kwh_per_km * instance.euclidean.speed_kmph
        self.range = instance.battery_kwh / self.rate
        self.range_slack = 4 * ENERGY_TOL_KWH / self.rate + EPS
        self.multiplier = min((self.rate * (v-u)/(b-a) for s in instance.stations
                               for a,b,u,v in zip(instance.nodes[s].curve.energy_kwh,
                                                  instance.nodes[s].curve.energy_kwh[1:],
                                                  instance.nodes[s].curve.cumulative_h,
                                                  instance.nodes[s].curve.cumulative_h[1:])), default=0.)
        self.reference = None
        self.frontier = None
        self.bidirectional = None
        self.cache = OrderedDict()
        self.bounds = OrderedDict()
        self.counts = Counter()
        self.detour = None
        self.endpoint = lru_cache(maxsize=8192)(self._endpoint)

    def prepare_gaps(self):
        if self.detour is None:
            matrix = np.asarray(self.matrix)
            self.access = tuple(matrix[:, self.i.stations].min(axis=1))
            via = np.full(matrix.shape, inf)
            for station in self.i.stations:
                np.minimum(via, matrix[:,station,None] + matrix[station,None,:], out=via)
            self.detour = tuple(map(tuple, np.maximum(0., via-matrix).tolist()))
            if self.endpoint_access:
                self.station_ranks = tuple(tuple(sorted(self.i.stations,key=row.__getitem__)) for row in self.matrix)
                self.station_limits = tuple(tuple(row[s] for s in ranking)
                                            for row,ranking in zip(self.matrix,self.station_ranks,strict=True))

    def _endpoint(self, source, target):
        matrix = self.matrix
        row = matrix[source]
        direct = row[target]
        best = inf
        record = []
        for s in self.station_ranks[source]:
            candidate = row[s]+matrix[s][target]-direct
            if candidate < best:
                best = max(0., candidate)
            record.append(best)
        return tuple(record)

    def admissible_endpoint(self, source, target, allowance):
        at = bisect_right(self.station_limits[source],allowance)
        if not at:
            return inf
        if at==len(self.i.stations):
            return self.detour[source][target]
        return self.endpoint(source,target)[at-1]

    def direct(self, order):
        if not order:
            return 0., 0.
        matrix = self.matrix
        travel = matrix[0][order[0]] + sum(matrix[a][b] for a,b in zip(order,order[1:])) + matrix[order[-1]][0]
        return travel, sum(self.service[j] for j in order)

    def energy_lower(self, order):
        """An energy-balance relaxation without any station-access detour."""
        travel, service = self.direct(order)
        deficit = travel-self.range-self.range_slack
        if deficit>0 and not self.i.stations:
            return inf
        value = travel if deficit<=0 else max(travel,travel+self.multiplier*deficit-EPS)
        return value if value+service<=self.i.horizon_h+TIME_TOL_H else inf

    def lower(self, order, *, direct=None):
        """Return a lower bound on travel and charging hours, or a horizon certificate."""
        if not order:
            return 0.
        cached = self.bounds.get(order)
        if cached is not None:
            self.bounds.move_to_end(order)
            return cached
        travel, service = self.direct(order) if direct is None else direct
        value = travel
        if travel > self.range + self.range_slack:
            if not self.i.stations:
                return inf
            detour = self.station_gaps(order) if self.resource and travel+service <= self.i.horizon_h+TIME_TOL_H else 0.
            distance = travel + detour
            value = max(travel, distance + self.multiplier * max(0., distance-self.range-self.range_slack)-EPS)
        result = inf if value+service > self.i.horizon_h+TIME_TOL_H else value
        self.bounds[order] = result
        if len(self.bounds) > 120_000:
            self.bounds.popitem(last=False)
        return result

    def station_gaps(self, order):
        """Shortest relaxed path through gaps at which a station must be visited."""
        self.counts['gap_bounds'] += 1
        self.prepare_gaps()
        seq = (0,*order,0)
        access, detour, matrix = self.access, self.detour, self.matrix
        prefix = [0.]
        for a,b in zip(seq,seq[1:]):
            prefix.append(prefix[-1] + matrix[a][b])
        reach = self.range+self.range_slack
        end = prefix[-1]
        arrival = deque()
        best = inf
        use_endpoints = self.endpoint_access
        if use_endpoints:
            limits, endpoint = self.station_limits, self.endpoint
            stations = len(self.i.stations)
        for gap,(a,b) in enumerate(zip(seq,seq[1:])):
            first = prefix[gap]+access[a]
            threshold = first-reach
            while arrival and arrival[0][0] < threshold-1e-12:
                arrival.popleft()
            incoming = arrival[0][1] if arrival else inf
            middle = detour[a][b]
            begin = tail = inf
            if first <= reach:
                if use_endpoints:
                    at = bisect_right(limits[a], reach-prefix[gap])
                    if at:
                        begin = middle if at == stations else endpoint(a,b)[at-1]
                else:
                    begin = middle
            if end-prefix[gap+1]+access[b] <= reach:
                if use_endpoints:
                    at = bisect_right(limits[b], reach-end+prefix[gap+1])
                    if at:
                        tail = detour[b][a] if at == stations else endpoint(b,a)[at-1]
                else:
                    tail = middle
            value = min(begin,incoming+middle)
            best = min(best,incoming+tail,max(begin,tail))
            if value < best:
                while arrival and arrival[-1][1] >= value:
                    arrival.pop()
                arrival.append((prefix[gap+1]-access[b],value))
        return best

    def constructive(self, order):
        """A fast physical upper bound with zero or one station, for construction only."""
        self.counts['constructive_prices'] += 1
        walk=(0,*order,0)
        battery=self.i.battery_kwh
        energy=self.i.energy_kwh
        service=sum(self.service[j] for j in order)
        allowed=self.i.horizon_h-service
        prefix=[0.]
        for a,b in zip(walk,walk[1:]):
            prefix.append(prefix[-1]+energy[a][b])
        full=prefix[-1]
        if full<=battery and full/self.rate<=allowed-EPS:
            return Route(order,full/self.rate,tuple(Stop(j) for j in walk))
        if full/self.rate>=allowed:
            return None
        best=allowed
        choice=None
        for index,(a,b) in enumerate(zip(walk,walk[1:])):
            outbound=prefix[index]
            remaining=full-prefix[index+1]
            for station in self.i.stations:
                to_station=outbound+energy[a][station]
                from_station=remaining+energy[station][b]
                if to_station>battery or from_station>battery:
                    continue
                duration=(to_station+from_station)/self.rate
                if duration>=best:
                    continue
                before=battery-to_station
                target=max(before,from_station)
                curve=self.i.nodes[station].curve
                duration+=curve.time_at(target)-curve.time_at(before)
                if duration<best-EPS:
                    best=duration
                    choice=index+1,station,target-before
        if choice is None:
            return None
        at,station,amount=choice
        stops=(*map(Stop,walk[:at]),Stop(station,amount),*map(Stop,walk[at:]))
        checked=validate_route(self.i,stops,order=order)
        return Route(order,fsum((checked.travel_h,checked.charge_h)),stops)

    def make_reference(self):
        return FixedOrderReference(self.i, prepared=self.prepared, cache_misses=not self.strict_status)

    def price(self, order, deadline, *, recover=False):
        if perf_counter() >= deadline:
            self.counts['expired_requests'] += 1
            return None
        self.counts['pricing_requests'] += 1
        if order in self.cache:
            value = self.cache[order]
            self.cache.move_to_end(order)
            if value is not None or not recover:
                self.counts['pricing_hits'] += 1
                return value
        walk = (0,*order,0)
        energy = self.i.energy_kwh
        if fsum(energy[a][b] for a,b in zip(walk,walk[1:])) <= self.i.battery_kwh:
            travel, service = self.direct(order)
            if travel+service<=self.i.horizon_h+TIME_TOL_H-EPS:
                value = Route(order,travel,tuple(Stop(j) for j in walk))
                self.counts['direct_prices'] += 1
                self.remember(order,value)
                return value
        if self.reference is None:
            self.reference = self.make_reference()
        status = self.reference.solve(order, deadline=deadline)
        if status.status in (Status.ERROR, Status.UNKNOWN) and recover and perf_counter() < deadline:
            if self.frontier is None:
                self.frontier = FrontierEngine(self.i,cache_capacity=2048)
                self.bidirectional = Bidirectional(self.i,forward=self.frontier)
            if len(order)>2:
                mid=len(order)//2
                join=self.bidirectional.compatibility(order[:mid],order[mid],order[mid+1:],deadline=deadline)
                self.counts['continuous_joins'] += 1
                if join.status == Status.PROVEN_INFEASIBLE:
                    status=join
            if status.status != Status.PROVEN_INFEASIBLE:
                self.counts['continuous_calls'] += 1
                status = self.frontier.solve(order, deadline=deadline)
        self.counts[status.status.value.lower()] += 1
        if status.status == Status.TIMEOUT or perf_counter() >= deadline:
            return None
        value = None
        if status.status == Status.FEASIBLE:
            checked = validate_route(self.i,status.stops,order=order)
            value = Route(order, fsum((checked.travel_h,checked.charge_h)),status.stops)
        if value is not None or status.status == Status.PROVEN_INFEASIBLE or not self.strict_status:
            self.remember(order,value)
        return value

    def remember(self, order, value):
        self.cache[order] = value
        if len(self.cache) > 65_536:
            self.cache.popitem(last=False)

    def statistics(self):
        reference = self.reference._oracle.stats() if self.reference is not None else {}
        return {**self.counts, **reference}
