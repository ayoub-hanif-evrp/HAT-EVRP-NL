"""An optional regional intervention that leaves the B0 assembly schedule intact."""

from copy import copy
from time import perf_counter

from ..rl_group import GroupSearch, legal_group_cap


def geographical_group(search, routes):
    if len(routes) < 2:
        return ()
    lengths = [len(r.order) for r in routes]
    cap = legal_group_cap(lengths)
    smallest = sorted(lengths)[:2]
    eligible = [j for j, length in enumerate(lengths)
                if length + (smallest[1] if length == smallest[0] else smallest[0]) <= cap]
    anchor = max(eligible, key=lambda j: routes[j].cost / lengths[j])
    travel = search.i.travel_h
    nearby = sorted((j for j in range(len(routes)) if j != anchor),
                    key=lambda j: (min(travel[a][b] for a in routes[anchor].order
                                       for b in routes[j].order), routes[j].order))
    selected, used = [anchor], lengths[anchor]
    for j in nearby:
        if used + lengths[j] <= cap:
            selected.append(j)
            used += lengths[j]
            if len(selected) == 4:
                break
    return tuple(selected)


def intervene_region(state, selected, deadline, worker):
    if len(selected) < 2 or perf_counter() >= deadline - .006:
        return False
    search = state.search
    view = copy(search)
    attempt_count = search.counts['v2_region_attempts']
    view.attempts = [None] * attempt_count
    view.column_origin = {}
    search.pool.origin = 'region'
    try:
        candidate = GroupSearch.rebuild(view, state.best, selected, deadline, worker)
    finally:
        search.pool.origin = 'B0'
    search.counts['v2_region_attempts'] += 1
    accepted = state.save(candidate, deadline)
    if accepted:
        state.current = state.best
        search.counts['v2_region_improvements'] += 1
    return accepted
