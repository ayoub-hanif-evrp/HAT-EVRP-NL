"""Generate complete alternatives around feasible routes in the incumbent's pool."""

from math import isfinite

from .fragments import route_features


def anchored_partitions(state, rng):
    routes, search = state.best, state.search
    owner = {j:i for i,r in enumerate(routes) for j in r.order}
    columns = list(search.pool.columns.values())
    anchors = []
    for r in rng.sample(columns,min(120,len(columns))):
        group = tuple(sorted({owner[j] for j in r.order}))
        if len(group)>3 or (len(group)==1 and r.order==routes[group[0]].order):
            continue
        used = set(r.order)
        remainder = [tuple(j for j in routes[i].order if j not in used) for i in group]
        rest = tuple(q for q in remainder if q)
        old = sum(routes[i].cost for i in group)
        proxy = r.cost+sum(search.p.energy_lower(q) for q in rest)
        anchors.append((proxy-old,group,r.order,rest,old))
    result = []
    for a,(_,group,anchor,rest,old) in enumerate(sorted(anchors)[:4]):
        seen = set()
        for mode in range(3):
            for variant in range(4):
                rest_orders = list(rest)
                if mode and len(rest_orders)>=2:
                    take = sorted(range(len(rest_orders)),key=lambda i:len(rest_orders[i]))[0]
                    piece = rest_orders.pop(take)
                    if variant%2:
                        piece = piece[::-1]
                    target = variant//2%len(rest_orders)
                    original = rest_orders[target]
                    if mode==1:
                        rest_orders[target] = min((original[:k]+piece+original[k:] for k in range(len(original)+1)),
                                                  key=search.p.energy_lower)
                    else:
                        for j in piece:
                            original = min((original[:k]+(j,)+original[k:] for k in range(len(original)+1)),
                                           key=search.p.energy_lower)
                        rest_orders[target] = original
                orders = (anchor,*rest_orders)
                if orders in seen:
                    continue
                seen.add(orders)
                rows = [route_features(search,q) for q in orders]
                bound = sum(search.p.lower(q) for q in orders)
                features = [sum(r[k] for r in rows) for k in range(6)]
                features += [max(r[1]+r[4] for r in rows),len(orders),old,len(group),
                             len(set(anchor).difference(routes[group[0]].order)),float(isfinite(bound))]
                result.append(dict(dest=(a,mode,variant),orders=orders,routes=rows,features=features,
                                   margin=old-bound if isfinite(bound) else -100.,group=group))
    return (),result
