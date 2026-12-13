"""Deferred-repair ejection chains with strict pricing at complete-cover boundaries."""

from dataclasses import dataclass
from math import fsum, isfinite
from time import perf_counter

from ..montoya_pricing import EPS
from ..validate import TIME_TOL_H, validate_solution


@dataclass(frozen=True, slots=True)
class Move:
    recipient: int
    position: int
    ejected: int | None = None


@dataclass(frozen=True, slots=True)
class Chain:
    original: tuple
    orders: tuple
    source: int
    pending: int | None
    moved: tuple
    recipients: tuple = ()
    max_moves: int = 4

    @classmethod
    def open(cls, routes, source, customer, max_moves=4):
        if not 0 <= source < len(routes) or customer not in routes[source].order:
            raise ValueError('Chain root must belong to the outgoing route')
        if not 1 <= max_moves <= 6:
            raise ValueError('Expected one to six chain moves')
        orders = tuple(tuple(j for j in route.order if j != customer) if r == source else route.order
                       for r, route in enumerate(routes))
        return cls(tuple(routes), orders, source, customer, (customer,), (), max_moves)

    def move(self, move):
        r, at, ejected = move.recipient, move.position, move.ejected
        if self.pending is None or not 0 <= r < len(self.orders) or r in self.recipients:
            raise ValueError('Illegal chain recipient or already closed chain')
        if r == self.source and (not self.recipients or ejected is not None):
            raise ValueError('The source is available once, at a later closure')
        if ejected is not None and (ejected not in self.orders[r] or ejected in self.moved
                                     or len(self.recipients) + 1 >= self.max_moves):
            raise ValueError('Illegal ejection or chain depth exceeded')
        kept = tuple(j for j in self.orders[r] if j != ejected)
        if not 0 <= at <= len(kept):
            raise ValueError('Illegal insertion position')
        replacement = (*kept[:at], self.pending, *kept[at:])
        orders = (*self.orders[:r], replacement, *self.orders[r + 1:])
        moved = self.moved if ejected is None else (*self.moved, ejected)
        return Chain(self.original, orders, self.source, ejected, moved,
                     (*self.recipients, r), self.max_moves)

    @property
    def changed(self):
        return tuple(r for r, (old, new) in enumerate(zip(self.original, self.orders, strict=True))
                     if old.order != new)


@dataclass(frozen=True, slots=True)
class Proposal:
    move: Move
    travel_delta_h: float
    lower_delta_h: float
    range_excess_h: float
    horizon_slack_h: float
    old_charge_h: float
    gap_detour_h: float
    customer_distance_h: float
    recipient_size: int


def roots(search, routes, limit=16):
    travel = search.i.travel_h
    ranked = []
    for r, route in enumerate(routes):
        walk = (0, *route.order, 0)
        drive = sum(travel[a][b] for a, b in zip(walk, walk[1:]))
        charge = max(0., route.cost - drive)
        for a, j, b in zip(walk, walk[1:], walk[2:]):
            marginal = travel[a][j] + travel[j][b] - travel[a][b]
            ranked.append((marginal + .6 * charge / len(route.order), j, r))
    return tuple((r, customer) for _, customer, r in sorted(ranked, reverse=True)[:limit])


def proposals(search, chain, deadline, *, recipient_limit=4, per_type=4):
    """A sparse menu. A recipient's resulting order is final for this chain."""
    pending = chain.pending
    if pending is None or perf_counter() >= deadline:
        return ()
    p = search.p
    distance = search.i.travel_h[pending]
    eligible = [j for j in range(len(chain.orders))
                if j not in chain.recipients and j != chain.source]
    candidates = sorted(eligible, key=lambda j: (min(map(distance.__getitem__, chain.orders[j])),
                                                 chain.orders[j]))[:recipient_limit]
    if chain.recipients:
        candidates.append(chain.source)
    result = []
    for r in candidates:
        order = chain.orders[r]
        old = chain.original[r]
        drive_old, _ = p.direct(old.order)
        old_charge = max(0., old.cost - drive_old)
        eject = ()
        matrix = p.matrix
        if r != chain.source and len(chain.recipients) + 1 < chain.max_moves:
            walk = (0, *order, 0)
            marginal = {j: matrix[a][j]+matrix[j][b]-matrix[a][b]
                        for a, j, b in zip(walk, walk[1:], walk[2:])}
            eject = tuple(j for j in sorted(order, key=lambda j: (distance[j] - marginal[j], j))
                          if j not in chain.moved)[:3]
        for out in (None, *eject):
            kept = tuple(j for j in order if j != out)
            edges = tuple(zip((0, *kept), (*kept, 0)))
            insertion = sorted(range(len(edges)), key=lambda j: (
                matrix[edges[j][0]][pending] + matrix[pending][edges[j][1]] - matrix[edges[j][0]][edges[j][1]], j
            ))[:2]
            for at in insertion:
                if perf_counter() >= deadline:
                    return ()
                new = (*kept[:at], pending, *kept[at:])
                drive, service = p.direct(new)
                lower = p.lower(new)
                if not isfinite(lower):
                    continue
                result.append(Proposal(Move(r, at, out), drive - drive_old, lower - old.cost,
                                       (drive - p.range) / p.range,
                                       search.i.horizon_h - service - lower, old_charge,
                                       max(0., lower - p.energy_lower(new)),
                                       min(map(distance.__getitem__, kept), default=0.), len(new)))
    # Preserve both closure and ejection choices. A single cheapest local delta
    # otherwise suppresses the nonlocal partition changes under study.
    score = lambda proposal: (proposal.lower_delta_h, proposal.travel_delta_h,
                              proposal.move.recipient, proposal.move.position)
    closure = sorted((p for p in result if p.move.ejected is None), key=score)[:per_type]
    continuation = sorted((p for p in result if p.move.ejected is not None), key=score)[:per_type]
    return (*closure, *continuation)


def commit(state, chain, deadline, *, deterioration=0.):
    """Price completed edits, validate the cover, then commit the search and pool."""
    search = state.search
    deadline = min(deadline, state.end)
    changed = chain.changed
    if chain.pending is not None or not changed or chain.original != state.current:
        return 'incomplete'
    if perf_counter() >= deadline - .001:
        return 'late'
    before = fsum(r.cost for r in chain.original)
    old = fsum(chain.original[r].cost for r in changed)
    allowed = min(deterioration * before, max(0., state.value * 1.01 - before))
    if fsum(search.p.lower(chain.orders[r]) for r in changed) >= old + allowed - EPS:
        return 'bound'
    edited = {}
    for r in changed:
        order = chain.orders[r]
        if not order:
            continue
        route = search.p.price(order, deadline)
        if route is None:
            return 'unresolved_or_infeasible'
        edited[r] = route
    candidate = tuple(edited.get(r, old_route) for r, old_route in enumerate(chain.original) if chain.orders[r])
    prospective = fsum(r.cost for r in candidate)
    if prospective >= before + allowed - EPS:
        return 'nonimproving'
    checked = validate_solution(search.i, [route.stops for route in candidate])
    if abs(checked.literature_h - prospective) > TIME_TOL_H:
        raise ValueError('Chain route prices differ from independent physical objective')
    if perf_counter() >= deadline:
        return 'late'
    improve = state.save(candidate, deadline)
    if not improve and perf_counter() >= deadline:
        return 'late'
    state.current = candidate
    search.pool.origin = 'ejection_chain'
    try:
        for route in edited.values():
            search.pool.add(route)
    finally:
        search.pool.origin = 'B0'
    search.counts['chain_current_improvements'] += int(prospective < before - EPS)
    search.counts['chain_incumbent_improvements'] += int(improve)
    return 'incumbent' if improve else 'current'
