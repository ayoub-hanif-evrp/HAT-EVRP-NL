"""Shared native route-group reconstruction and physical interaction features."""

from collections import Counter
from copy import copy
from functools import lru_cache
from math import fsum, isfinite
from time import perf_counter

import numpy as np

from .montoya_pricing import EPS, MontoyaPricing
from .montoya_search import MontoyaSearch, RoutePool
from .validate import TIME_TOL_H, validate_route


ROUTE_GENERIC = 12
ROUTE_WIDTH = 22
EDGE_GENERIC = 4
EDGE_WIDTH = 11
GLOBAL_WIDTH = 5
MAX_ROUTES = 4


def legal_group_cap(lengths):
    return max(34, sum(sorted(lengths)[:2]))


def legal_next(lengths, cap, selected):
    if len(selected) == MAX_ROUTES:
        return (), True
    used = sum(lengths[j] for j in selected)
    allowed = tuple(j for j, length in enumerate(lengths) if j not in selected and used+length<=cap)
    if not selected:
        allowed = tuple(j for j in allowed if any(k!=j and lengths[j]+lengths[k]<=cap for k in allowed))
    return allowed, len(selected)>=2


class GroupSearch(MontoyaSearch):
    def make_pricing(self):
        return MontoyaPricing(self.i, endpoint_access=False, strict_status=True)

    def initialize(self):
        super().initialize()
        self.attempts = []
        self.column_origin = {}
        self.used_columns = set()

    def rebuild(self, incumbent, indices, deadline, worker):
        """Two to four complete routes with all stations and a shared pricing cache."""
        started = perf_counter()
        picked = set(indices)
        lengths = [len(route.order) for route in incumbent]
        if (len(picked)!=len(indices) or not 2<=len(indices)<=MAX_ROUTES
                or any(not 0<=j<len(incumbent) for j in indices)
                or sum(lengths[j] for j in indices)>legal_group_cap(lengths)):
            raise ValueError('Invalid route group')
        original = tuple(sorted((incumbent[j] for j in picked), key=lambda r: r.order))
        customers = frozenset(j for route in original for j in route.order)
        remaining = min(deadline-started-.004, .09+.008*len(customers))
        if remaining<=.012:
            self.counts['group_too_late'] += 1
            return None
        until = started+remaining
        region = copy(self)
        region.customers = tuple(sorted(customers))
        region.angular = tuple(j for j in self.angular if j in customers)
        region.neighbors = {j:tuple(k for k in self.neighbors[j] if k in customers) for j in customers}
        region.pool = RoutePool(region.customers)
        region.counts = Counter()
        for route in original:
            region.pool.add(route)
        best = original
        before = fsum(r.cost for r in original)
        current_cost = before

        def consider(cover):
            nonlocal best, current_cost
            if cover is None or perf_counter()>=until:
                return
            found = [j for r in cover for j in r.order]
            if len(found)!=len(customers) or set(found)!=customers:
                raise ValueError('Regional reconstruction changed customer coverage')
            cost = fsum(r.cost for r in cover)
            if cost>=current_cost-EPS:
                return
            for route in cover:
                checked = validate_route(self.i,route.stops,order=route.order)
                if abs(checked.travel_h+checked.charge_h-route.cost)>TIME_TOL_H:
                    raise ValueError('Regional pricing disagrees with physical replay')
            if perf_counter()<until:
                best,current_cost = cover,cost

        trial = len(self.attempts)
        consider(region.improve(original,min(until,started+.27*remaining),1))
        if trial%2==0:
            order = region.perturbed_tour(original,3+trial%2)
            alternative = region.split(order,min(until,started+.59*remaining))
        else:
            alternative = region.ruin(original,trial,min(until,started+.59*remaining))
        consider(alternative)
        if alternative is not None and perf_counter()<started+.82*remaining:
            consider(region.improve(alternative,started+.82*remaining,1))
        # One restricted master, with incumbent columns always present.
        if len(region.pool.columns)>len(best) and perf_counter()<until-.008:
            consider(region.pool.assemble(best,until,900,worker))

        generated = 0
        for key, route in region.pool.columns.items():
            if perf_counter()>=deadline-.002:
                break
            prior = self.pool.columns.get(key)
            if prior is None or route.cost<prior.cost-EPS:
                self.pool.add(route)
                self.column_origin[route] = trial
                generated += 1
        self.counts['regional_new_columns'] += generated
        self.counts['regional_priced_moves'] += region.counts['local_moves']
        self.counts['regional_time_s'] += perf_counter()-started
        self.attempts.append((len(original),len(customers),before,current_cost,len(best),generated,perf_counter()-started))
        if current_cost>=before-EPS:
            return None
        return (*(r for j,r in enumerate(incumbent) if j not in picked), *best)


class GroupFeatures:
    def __init__(self, search):
        self.search = search
        self.i = search.i
        self.matrix = np.asarray(self.i.travel_h)
        self.coords = np.asarray([(n.x_km,n.y_km) for n in self.i.nodes])
        self.clock = self.i.horizon_h
        dep = self.coords[0]
        self.coords = (self.coords-dep)/(self.clock*self.i.euclidean.speed_kmph)
        self.near = np.argmin(self.matrix[:, self.i.stations],axis=1) if self.i.stations else None
        self.route_static = lru_cache(maxsize=4096)(self._route_static)
        self.pair_static = lru_cache(maxsize=8192)(self._pair_static)
        self.interaction = lru_cache(maxsize=8192)(self._interaction)

    def _route_static(self, route):
        i, p, h = self.i, self.search.p, self.clock
        direct, service = p.direct(route.order)
        nodes = np.asarray(route.order)
        coords = self.coords[nodes]
        center = coords.mean(axis=0)
        checked = validate_route(i,route.stops,order=route.order)
        low = p.lower(route.order)
        station_set = frozenset(self.near[nodes]) if self.near is not None else frozenset()
        access = self.matrix[nodes, np.asarray(i.stations)[self.near[nodes]]] if station_set else np.zeros(len(nodes))
        generic = (
            route.cost/h, direct/h, service/h, (h-checked.duration_h)/h, len(nodes)/20,
            float(np.linalg.norm(coords-center,axis=1).mean()), float(np.linalg.norm(center)),
            float(self.matrix[0,nodes].mean()/h), float(self.matrix[0,nodes].max()/h),
        )
        charge = (
            checked.charge_h/h, (checked.travel_h-direct)/h,
            fsum(stop.charge_kwh for stop in route.stops)/i.battery_kwh,
            min(checked.arrival_kwh)/i.battery_kwh, sum(stop.node in i.stations for stop in route.stops)/5,
            direct/p.range, float(access.mean()/p.range),
            (low-direct)/h if isfinite(low) else 0., (route.cost-low)/h if isfinite(low) else 0., float(isfinite(low)),
        )
        return generic,charge,center,station_set

    def _pair_static(self, a, b):
        _, ca, xa, sa = self.route_static(a)
        _, cb, xb, sb = self.route_static(b)
        distances = self.matrix[np.ix_(a.order,b.order)]/self.clock
        generic = (float(distances.min()), float(distances.mean()), float(np.linalg.norm(xa-xb)),
                   float((distances<.08).mean()))
        physical = (len(sa&sb)/max(1,len(sa|sb)), abs(ca[1]-cb[1]), abs(ca[3]-cb[3]))
        return generic,physical

    def _interaction(self, a, b):
        p = self.search.p
        # Equal-cardinality two-route boundary exchanges. These bounds describe these orders only.
        x, y = a.order, b.order
        ax, by = max(1,len(x)//2), max(1,len(y)//2)
        hypotheses = ((x[:ax]+y[by:],y[:by]+x[ax:]), (x[:ax]+y[:by][::-1],x[ax:][::-1]+y[by:]))
        finite = []
        for orders in hypotheses:
            low = sum(p.lower(o) for o in orders if o)
            if isfinite(low):
                balance = sum(p.energy_lower(o) for o in orders if o)
                finite.append((low,low-balance))
        return (min((lo-a.cost-b.cost for lo,_ in finite),default=0.)/self.clock,
                1-len(finite)/len(hypotheses), min((delta for _,delta in finite),default=0.)/self.clock, 1.)

    def build(self, routes, selection, last_selected, recent, decision, remaining, duration, cost, start_cost):
        n = len(routes)
        route_rows = []
        generic_edges = np.zeros((n,n,EDGE_GENERIC),dtype=np.float32)
        resource_edges = np.zeros((n,n,EDGE_WIDTH-EDGE_GENERIC),dtype=np.float32)
        for r in routes:
            static, charge, _, _ = self.route_static(r)
            dynamic = (min(1.,selection[r.order]/10.), min(1.,(decision-last_selected.get(r.order,-10))/10.), recent[r.order])
            route_rows.append((*static,*dynamic,*charge))
        for j in range(n):
            for k in range(j+1,n):
                a,b = sorted((routes[j],routes[k]),key=lambda r:r.order)
                geo, physical = self.pair_static(a,b)
                generic_edges[j,k]=generic_edges[k,j]=geo
                resource_edges[j,k,:3]=resource_edges[k,j,:3]=physical
        distances = generic_edges[:,:,0]
        thresholds = np.partition(distances,min(6,n-1),axis=1)[:, min(6,n-1)]
        for j in range(n):
            for k in range(j+1,n):
                if distances[j,k]<=max(thresholds[j],thresholds[k]):
                    a,b = sorted((routes[j],routes[k]),key=lambda r:r.order)
                    resource_edges[j,k,3:]=resource_edges[k,j,3:]=self.interaction(a,b)
        context = (max(0.,remaining/duration),duration/60, len(self.i.customers)/320,
                   cost/start_cost, min(1.,len(self.search.pool.columns)/(30*len(self.i.customers))))
        return (np.asarray(route_rows,dtype=np.float32),np.concatenate((generic_edges,resource_edges),axis=-1),
                np.asarray(context,dtype=np.float32),tuple(len(r.order) for r in routes))
