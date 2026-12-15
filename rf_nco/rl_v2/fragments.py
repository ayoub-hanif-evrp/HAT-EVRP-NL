"""Complete partitions from three ordered route fragments and three movable tails."""

from itertools import product
from math import fsum, isfinite
from time import perf_counter

from rf_nco.validate import TIME_TOL_H, validate_route


def route_features(search, order):
    price = search.p
    travel, service = price.direct(order)
    bound = price.lower(order)
    energy = price.energy_lower(order)
    return [travel, service, len(order)/10, travel/price.range,
            min(2*search.i.horizon_h, bound), energy if isfinite(energy) else 2*search.i.horizon_h]


def partitions(state, rng):
    routes, search = state.best, state.search
    donors = [i for i,r in enumerate(routes) if len(r.order) >= 2]
    if len(donors) < 3:
        return (), []
    first = rng.choice(donors)
    travel = search.i.travel_h
    def proximity(i):
        return min(travel[a][b] for a in routes[first].order for b in routes[i].order)
    others = sorted((i for i in donors if i != first), key=proximity)
    group = (first, others[0], rng.choice(others[1:min(5,len(others))]))
    anchors, tails = [], []
    for i in group:
        order = routes[i].order
        cut = max(range(1,len(order)),key=lambda k: travel[order[k-1]][order[k]]*(.5+rng.random()))
        if rng.random() < .18:
            cut = 0
        anchors.append(order[:cut])
        tails.append(order[cut:])
    old = fsum(routes[i].cost for i in group)
    proposals = []
    seen = set()
    for dest in product(range(4), repeat=3):
        bins = [*anchors, ()]
        for tail, recipient in zip(tails,dest):
            bins[recipient] += tail
        orders = tuple(order for order in bins if order)
        key = tuple(sorted(orders))
        if key in seen or key == tuple(sorted(routes[i].order for i in group)):
            continue
        seen.add(key)
        rows = [route_features(search,q) for q in orders]
        bound = fsum(search.p.lower(q) for q in orders)
        features = [sum(r[k] for r in rows) for k in range(6)]
        features += [max(r[1]+r[4] for r in rows), len(orders), old, len(group),
                     sum(a!=b for a,b in enumerate(dest)), float(isfinite(bound))]
        proposals.append(dict(dest=dest, orders=orders, routes=rows, features=features,
                              margin=old-bound if isfinite(bound) else -100.))
    return group, proposals


def intervene(state, group, proposal, deadline):
    keep = [r for i,r in enumerate(state.best) if i not in group]
    original = sorted(j for i in group for j in state.best[i].order)
    if sorted(j for route in proposal['orders'] for j in route) != original:
        raise ValueError('Incomplete partition')
    priced, residuals = [], []
    if proposal['margin'] <= 1e-8:
        return 'bound', residuals
    for order in proposal['orders']:
        route = state.search.p.price(tuple(order), deadline)
        if route is None or perf_counter() >= deadline:
            return 'unresolved', residuals
        replay = validate_route(state.search.i, route.stops, order=route.order)
        if abs(route.cost-replay.travel_h-replay.charge_h) > TIME_TOL_H:
            raise ValueError('Invalid physical price')
        residuals.append(route.cost-state.search.p.lower(route.order))
        priced.append(route)
    if state.save(tuple(keep+priced),deadline):
        state.current = state.best
        for route in priced:
            state.search.pool.add(route)
        return 'incumbent', residuals
    return 'nonimproving', residuals


def inserted_fragments(state,rng):
    """Remove short boundary fragments and reinsert each at its best geometric gap."""
    routes,search = state.best,state.search
    owner = {j:i for i,r in enumerate(routes) for j in r.order}
    # Draw customer boundaries with nearest neighbours on different routes.
    contacts = []
    for j in rng.sample(list(owner),min(40,len(owner))):
        other = next((k for k in search.neighbors[j] if owner[k]!=owner[j]),None)
        if other is None:
            continue
        order = routes[owner[j]].order
        i = order.index(j)
        prev,next_ = (0,*order)[i],(*order,0)[i+1]
        t = search.i.travel_h
        marginal = t[prev][j]+t[j][next_]-t[prev][next_]
        contacts.append((t[j][other]-marginal,j,other))
    if not contacts:
        return partitions(state,rng)
    _,first,second = min(contacts)
    pair = (owner[first],owner[second])
    third = next((k for k in search.neighbors[second] if owner[k] not in pair),None)
    if third is None:
        return partitions(state,rng)
    group = (*pair,owner[third])
    rest,fragments = [],[]
    for i,j in zip(group,(first,second,third)):
        q = routes[i].order
        at = q.index(j)
        length = rng.choice((1,1,2,3))
        fragments.append(q[at:at+length])
        rest.append(q[:at]+q[at+length:])
    lookup = {}
    def insert(order,part):
        key = order,part
        if key not in lookup:
            lookup[key] = min((order[:k]+f+order[k:] for k in range(len(order)+1)
                               for f in {part,part[::-1]}), key=lambda q:(search.p.direct(q)[0],q))
        return lookup[key]
    old = sum(routes[i].cost for i in group)
    proposals,seen = [],set()
    for dest in product(range(4),repeat=3):
        bins = [*rest,()]
        for j,k in enumerate(dest):
            bins[k]=insert(bins[k],fragments[j])
        orders=tuple(q for q in bins if q)
        if tuple(sorted(orders)) in seen:
            continue
        seen.add(tuple(sorted(orders)))
        rows=[route_features(search,q) for q in orders]
        bound=sum(search.p.lower(q) for q in orders)
        features=[sum(r[k] for r in rows) for k in range(6)]
        features += [max(r[1]+r[4] for r in rows),len(orders),old,len(group),
                     sum(a!=b for a,b in enumerate(dest)),float(isfinite(bound))]
        proposals.append(dict(dest=dest,orders=orders,routes=rows,features=features,
                              margin=old-bound if isfinite(bound) else -100.))
    return group,proposals
