"""Resource-based removal selection and a complete relocate/swap reference."""

from itertools import combinations
from math import fsum, inf
from time import perf_counter

from .charging import Status
from .coordinated_repair import ExactRepair, RepairTimeout, TOL, checked_plan
from .validate import TIME_TOL_H, validate_route


def geographic(instance, orders, size, seed):
    start = sorted(j for order in orders for j in order)[seed % len(instance.customers)]
    return tuple(sorted(sorted(instance.customers,key=lambda j:(instance.travel_h[start][j],j))[:size]))


def resource_group(instance, incumbent, size, deadline):
    """Find cross-route placements unlocked by releasing a competing customer."""
    started = perf_counter()
    engine = ExactRepair(instance).engine
    routes = incumbent.orders
    i = instance
    loads = {r:fsum(i.nodes[j].demand_kg for j in r) for r in routes}
    priced = {order:validate_route(i,path,order=order) for order,path in zip(routes,incumbent.paths,strict=True)}
    by_customer = {j:r for r in routes for j in r}
    node_slack = {}
    for route, path in zip(routes,incumbent.paths,strict=True):
        check = priced[route]
        for index, stop in enumerate(path):
            if stop.node in route:
                j = stop.node
                latest = (i.nodes[j].window_h or (0.,i.horizon_h))[1]
                node_slack[j] = min(latest-(check.departure_h[index]-i.nodes[j].service_h), i.horizon_h-check.duration_h)

    candidates = {}

    def offer(order,j):
        key = order,j
        if key in candidates:
            return candidates[key]
        if perf_counter()>=deadline:
            raise RepairTimeout
        result = (inf,'capacity')
        load = loads[order] if order in loads else fsum(i.nodes[k].demand_kg for k in order)
        if load+i.nodes[j].demand_kg<=i.payload_kg:
            value = inf
            for gap in range(len(order)+1):
                q = (*order[:gap],j,*order[gap:])
                elapsed = engine.lower_bound(q)
                if elapsed<=i.horizon_h+TIME_TOL_H:
                    walk=(0,*q,0)
                    energy=fsum(i.energy_kwh[a][b] for a,b in zip(walk,walk[1:]))
                    # Used to prioritize a group, never to reject route physics.
                    value=min(value,elapsed+.35*max(0.,energy/i.battery_kwh-1.))
            result = (value, 'clock' if value==inf else '')
        candidates[key] = result
        return result

    choice = None
    exhausted = False
    try:
        for a,b in combinations(routes,2):
            for j in a:
                may_j,why_j=offer(b,j)
                for k in b:
                    may_k,why_k=offer(a,k)
                    if may_j!=inf and may_k!=inf:
                        continue
                    down_a = tuple(v for v in a if v!=j)
                    down_b = tuple(v for v in b if v!=k)
                    alt_a,_=offer(down_a,k)
                    alt_b,_=offer(down_b,j)
                    if alt_a==inf or alt_b==inf:
                        continue
                    merit = alt_a+alt_b-priced[a].duration_h-priced[b].duration_h
                    trial = (merit,j,k,why_j,why_k)
                    if choice is None or trial<choice:
                        choice=trial
    except RepairTimeout:
        exhausted = True
    if choice is None:
        first=min(i.customers,key=lambda j:(node_slack[j],i.payload_kg-loads[by_customer[j]],j))
        other=[j for j in i.customers if by_customer[j]!=by_customer[first]]
        pair=first,min(other or [j for j in i.customers if j!=first],key=lambda j:(node_slack[j],j))
    else:
        pair=choice[1:3]
    impacted={by_customer[j] for j in pair}
    target_load=fsum(i.nodes[j].demand_kg for j in pair)/len(pair)
    strength=lambda j:(by_customer[j] not in impacted,
                       max(0.,node_slack[j])/i.horizon_h + abs(i.nodes[j].demand_kg-target_load)/i.payload_kg, j)
    extras=sorted(set(i.customers)-set(pair),key=strength)[:size-len(pair)]
    return tuple(sorted((*pair,*extras))),dict(pair=pair,blocked=list(choice[3:]) if choice else [],
                                                used_fallback=choice is None,selection_censored=exhausted,
                                                offers=len(candidates),elapsed_s=perf_counter()-started)


def relocate_and_swap(orders):
    """Yield single customer relocations and exchanges, including adjacent swaps."""
    seen=set()

    def emit(change):
        affected=tuple(sorted(change))
        key=affected,tuple(sorted(order for order in change.values() if order))
        original=tuple(sorted(orders[r] for r in affected))
        if key[1]!=original and key not in seen:
            seen.add(key)
            yield affected,key[1]

    for r,order in enumerate(orders):
        for at,j in enumerate(order):
            without=order[:at]+order[at+1:]
            for s,target in enumerate(orders):
                base=without if r==s else target
                for gap in range(len(base)+1):
                    yield from emit({r:without,s:(*base[:gap],j,*base[gap:])})
        for a,b in combinations(range(len(order)),2):
            replacement=(*order[:a],order[b],*order[a+1:b],order[a],*order[b+1:])
            yield from emit({r:replacement})
    for r,s in combinations(range(len(orders)),2):
        a,b=orders[r],orders[s]
        for j,first in enumerate(a):
            for k,other in enumerate(b):
                yield from emit({r:(*a[:j],other,*a[j+1:]),s:(*b[:k],first,*b[k+1:])})


def best_local(instance, incumbent, deadline):
    """Price the entire one-move neighborhood, or keep the best in-budget checked plan."""
    engine=ExactRepair(instance)
    orders_with_spare=incumbent.orders
    plans=tuple(validate_route(instance,p,order=r).duration_h+instance.vehicle_cost_h
                for r,p in zip(incumbent.orders,incumbent.paths,strict=True))
    if len(plans)<engine.cap:
        orders_with_spare=(*orders_with_spare,())
        plans=(*plans,0.)
    best=incumbent
    count=0
    complete=True
    try:
        for ids,orders in relocate_and_swap(orders_with_spare):
            if perf_counter()>=deadline:
                raise RepairTimeout
            count+=1
            rest=incumbent.objective_h-fsum(plans[j] for j in ids)
            lower=fsum(engine.engine.lower_bound(o)+instance.vehicle_cost_h for o in orders)
            if rest+lower>=best.objective_h-TOL:
                continue
            priced=[engine.price(o,deadline) for o in orders]
            if all(p.status==Status.FEASIBLE for p in priced):
                if rest+fsum(p.duration_h+instance.vehicle_cost_h for p in priced)>=best.objective_h-TOL:
                    continue
                keep=[r for r in range(len(incumbent.orders)) if r not in ids]
                trial=checked_plan(instance,[*(incumbent.orders[j] for j in keep),*orders],
                                   [*(incumbent.paths[j] for j in keep),*(p.stops for p in priced)])
                if perf_counter()>=deadline:
                    raise RepairTimeout
                if trial.objective_h<best.objective_h-TOL:
                    best=trial
    except RepairTimeout:
        complete=False
    return best,dict(enumerated=count,exhausted_neighborhood=complete,**engine.counts)
