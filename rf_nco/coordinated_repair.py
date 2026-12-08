"""Bounded exact completion of a small set of removed or unserved customers."""

from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from math import fsum, inf
from time import perf_counter

from .charging import Status
from .frontier import FrontierEngine
from .validate import TIME_TOL_H, validate_solution


TOL = 1e-9


class RepairTimeout(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Plan:
    orders: tuple
    paths: tuple
    objective_h: float


def checked_plan(instance, orders, paths):
    paths = tuple(tuple(path) for path in paths)
    result = validate_solution(instance, paths)
    if tuple(route.customers for route in result.routes) != tuple(tuple(o) for o in orders if o):
        raise ValueError("Physical routes disagree with declared customer orders")
    return Plan(tuple(tuple(o) for o in orders), paths, result.objective_h)


class ExactRepair:
    def __init__(self, instance, *, cache_capacity=4096):
        self.i = instance
        self.engine = FrontierEngine(instance, cache_capacity=cache_capacity)
        self.cap = instance.fleet_limit or len(instance.customers)
        self.counts = Counter()

    def price(self, order, deadline):
        if perf_counter() >= deadline:
            raise RepairTimeout
        if not order:
            return None
        self.counts['exact_prices'] += 1
        result = self.engine.solve(order, deadline=deadline)
        if result.status == Status.TIMEOUT or perf_counter() >= deadline:
            raise RepairTimeout
        if result.status == Status.ERROR:
            raise ValueError((self.i.name, order, result.reason))
        return result

    def slot_options(self, orders, loads, customer, allowed):
        demand = self.i.nodes[customer].demand_kg
        empty = False
        for r in allowed:
            route = orders[r]
            if loads[r]+demand > self.i.payload_kg:
                continue
            if not route:
                if empty:
                    continue
                empty = True
            for at in range(len(route)+1):
                trial = (*route[:at], customer, *route[at:])
                bound = self.engine.lower_bound(trial)
                if bound <= self.i.horizon_h+TIME_TOL_H:
                    yield bound, r, trial

    def solve(self, retained, pending, *, deadline, forbidden=None, incumbent=None, first=False):
        """Enumerate all completions that preserve retained order within each labeled slot."""
        self.counts.clear()
        i = self.i
        orders = tuple(tuple(o) for o in retained)
        pending = set(pending)
        if not orders or len(orders) > self.cap:
            raise ValueError("Invalid number of retained vehicle slots")
        already = [j for order in orders for j in order]
        if len(already) != len(set(already)) or set(already)&pending or set(already)|pending != set(i.customers):
            raise ValueError("Retained and pending customers must partition the instance")
        forbidden = forbidden or {}
        allowed = {j: tuple(r for r in range(len(orders)) if r != forbidden.get(j)) for j in pending}
        # Equal empty slots cease to be interchangeable when a customer must change its original slot.
        use_empty_symmetry = not forbidden
        priced = []
        seen = set()
        best = incumbent

        def cost(trial):
            return trial.duration_h+i.vehicle_cost_h if trial is not None else 0.

        def dfs(current, values, loads, missing):
            nonlocal best
            if perf_counter() >= deadline:
                raise RepairTimeout
            if current in seen:
                return False
            seen.add(current)
            self.counts['states'] += 1
            base = fsum(cost(p) for p in values)
            if best is not None and base >= best.objective_h-TOL:
                return False
            if not missing:
                plan = checked_plan(i,current,[p.stops for p in values if p is not None])
                if perf_counter() >= deadline:
                    raise RepairTimeout
                best = plan
                return first
            if fsum(i.nodes[j].demand_kg for j in missing) > fsum(i.payload_kg-load for load in loads)+TOL:
                self.counts['capacity_cuts'] += 1
                return False
            ranked = []
            domains = {}
            for j in sorted(missing):
                opts = list(self.slot_options(current, loads, j, allowed[j])) if use_empty_symmetry else [
                    option for r in allowed[j] for option in self.slot_options(current, loads, j, (r,))]
                if not opts:
                    self.counts['domain_cuts'] += 1
                    return False
                # The empty-slot representative is symmetric only for branching, not for capacity cuts.
                slots = {r for _,r,_ in opts}
                if use_empty_symmetry and any(not current[r] for r in slots):
                    slots.update(r for r in allowed[j] if not current[r])
                mask = sum(1<<r for r in slots)
                domains[mask] = domains.get(mask,0.)+i.nodes[j].demand_kg
                ranked.append((len(slots),len(opts),j,opts))
            for mask in domains:
                needed = fsum(weight for subset,weight in domains.items() if subset&mask == subset)
                available = fsum(i.payload_kg-load for r,load in enumerate(loads) if mask&(1<<r))
                if needed > available+TOL:
                    self.counts['capacity_cuts'] += 1
                    return False
            _,_,j,choices = min(ranked,key=lambda option:option[:3])
            choices = sorted(choices,key=lambda opt:(opt[0]+i.vehicle_cost_h-cost(values[opt[1]]),opt[1],opt[2]))
            for bound,r,trial in choices:
                if best is not None and base-cost(values[r])+bound+i.vehicle_cost_h >= best.objective_h-TOL:
                    continue
                result = self.price(trial,deadline)
                if result.status != Status.FEASIBLE:
                    continue
                nxt = (*current[:r],trial,*current[r+1:])
                new_values = (*values[:r],result,*values[r+1:])
                new_loads = (*loads[:r],fsum(i.nodes[k].demand_kg for k in trial),*loads[r+1:])
                if dfs(nxt,new_values,new_loads,missing-{j}):
                    return True
            return False

        try:
            for order in orders:
                plan = self.price(order,deadline)
                if plan is not None and plan.status != Status.FEASIBLE:
                    return best,True,dict(self.counts)
                priced.append(plan)
            loads = tuple(fsum(i.nodes[j].demand_kg for j in order) for order in orders)
            dfs(orders,tuple(priced),loads,pending)
        except RepairTimeout:
            return best,False,dict(self.counts)
        return best,True,dict(self.counts)

    def minimum(self, partial, *, maximum, wall_s):
        """Find the least number of reassigned served customers, or a certified lower bound."""
        started = perf_counter()
        deadline = started+wall_s
        orders = tuple(tuple(o) for o in partial)
        orders += ((),)*(self.cap-len(orders))
        current = {j:r for r,order in enumerate(orders) for j in order}
        unserved = set(self.i.customers)-current.keys()
        layers = []
        for m in range(maximum+1):
            counts = Counter()
            for subset in combinations(sorted(current),m):
                selected = set(subset)
                retained = tuple(tuple(j for j in order if j not in selected) for order in orders)
                best, complete, work = self.solve(retained,unserved|selected,deadline=deadline,
                                                  forbidden={j:current[j] for j in selected},first=True)
                counts.update(work)
                counts['tested_subsets'] += 1
                if best is not None:
                    return dict(status='OPTIMAL_IN_NEIGHBORHOOD',minimum=m,lower_bound=m,upper_bound=m,
                                moved=list(subset),unserved=sorted(unserved),layers=[*layers,dict(counts)],
                                wall_s=perf_counter()-started),best
                if not complete:
                    return dict(status='CENSORED',minimum=None,lower_bound=m,upper_bound=None,
                                unserved=sorted(unserved),layers=[*layers,dict(counts)],wall_s=perf_counter()-started),None
            layers.append(dict(counts))
        return dict(status='ABOVE_CAP',minimum=None,lower_bound=maximum+1,upper_bound=None,
                    unserved=sorted(unserved),layers=layers,wall_s=perf_counter()-started),None

    def ejection_minimum(self, partial, *, lower, maximum, wall_s):
        """Explore labeled ejections as needed by a pending insertion, in increasing move count."""
        started=perf_counter()
        deadline=started+wall_s
        orders=tuple(tuple(r) for r in partial)+((),)*(self.cap-len(partial))
        origin={j:r for r,order in enumerate(orders) for j in order}
        unserved=frozenset(set(self.i.customers)-origin.keys())
        i=self.i
        initial_loads=tuple(fsum(i.nodes[j].demand_kg for j in o) for o in orders)
        layers=[]

        def explore(current, loads, remaining, moved, limit, memo):
            if perf_counter()>=deadline:
                raise RepairTimeout
            key=current,moved
            if key in memo:
                return None
            memo.add(key)
            self.counts['states']+=1
            if not remaining:
                plans=[self.price(order,deadline) for order in current if order]
                result=checked_plan(i,current,[p.stops for p in plans])
                if perf_counter()>=deadline:
                    raise RepairTimeout
                return result,moved
            free=limit-len(moved)
            if free==0:
                repair=ExactRepair(i)
                repair.engine=self.engine
                plan,complete,counters=repair.solve(current,remaining,deadline=deadline,first=True,
                                                     forbidden={j:origin[j] for j in remaining if j in moved})
                self.counts.update(counters)
                if not complete:
                    raise RepairTimeout
                return (plan,moved) if plan else None
            j=min(remaining,key=lambda c:(sum(any(self.slot_options(current,loads,c,(r,)))
                              for r in range(len(current)) if r!=origin.get(c)),
                              (i.nodes[c].window_h or (0.,i.horizon_h))[1],-i.nodes[c].demand_kg,c))
            demand=i.nodes[j].demand_kg
            options=[]
            for r,route in enumerate(current):
                if r==origin.get(j):
                    continue
                anchors=tuple(k for k in route if origin.get(k)==r and k not in moved)
                weights=sorted((i.nodes[k].demand_kg for k in anchors),reverse=True)
                excess=loads[r]+demand-i.payload_kg
                minimum=next((n for n in range(min(len(anchors),free)+1) if fsum(weights[:n])>=excess),free+1)
                if minimum<=free:
                    near=min((i.travel_h[j][k] for k in route),default=i.travel_h[j][0])
                    options.append((minimum,near,r,anchors))
            for extra in range(free+1):
                for minimum,_,r,anchors in sorted(options):
                    if extra<minimum:
                        continue
                    for group in combinations(anchors,extra):
                        if perf_counter()>=deadline:
                            raise RepairTimeout
                        if loads[r]+demand-fsum(i.nodes[k].demand_kg for k in group)>i.payload_kg:
                            continue
                        kept=tuple(k for k in current[r] if k not in group)
                        ranked=[]
                        for at in range(len(kept)+1):
                            order=(*kept[:at],j,*kept[at:])
                            bound=self.engine.lower_bound(order)
                            if bound<=i.horizon_h+TIME_TOL_H:
                                ranked.append((bound,order))
                        for _,order in sorted(ranked):
                            if self.price(order,deadline).status!=Status.FEASIBLE:
                                continue
                            result=explore((*current[:r],order,*current[r+1:]),
                                           (*loads[:r],fsum(i.nodes[k].demand_kg for k in order),*loads[r+1:]),
                                           (remaining-{j})|set(group),moved|set(group),limit,memo)
                            if result is not None:
                                return result
            return None

        for limit in range(lower,maximum+1):
            self.counts.clear()
            try:
                answer=explore(orders,initial_loads,unserved,frozenset(),limit,set())
            except RepairTimeout:
                layers.append(dict(limit=limit,finished=False,**self.counts))
                return dict(status='CENSORED',minimum=None,lower_bound=limit,upper_bound=None,
                            layers=layers,wall_s=perf_counter()-started),None
            layers.append(dict(limit=limit,finished=True,**self.counts))
            if answer:
                plan,movers=answer
                if len(movers)!=limit:
                    raise ValueError('Ejection witness conflicts with a previously exhausted layer')
                return dict(status='OPTIMAL_IN_NEIGHBORHOOD',minimum=limit,lower_bound=limit,upper_bound=limit,
                            moved=sorted(movers),layers=layers,wall_s=perf_counter()-started),plan
        return dict(status='ABOVE_CAP',minimum=None,lower_bound=maximum+1,upper_bound=None,
                    layers=layers,wall_s=perf_counter()-started),None
