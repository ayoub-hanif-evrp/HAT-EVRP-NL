"""Closure-aware ejection support with private singleton and segment drafts."""

from dataclasses import dataclass
from math import fsum, inf, isfinite
from time import perf_counter

from .chains import Proposal, commit


@dataclass(frozen=True, slots=True)
class SegmentMove:
    recipient: int
    position: int
    ejected: tuple | None
    reverse: bool = False


@dataclass(frozen=True, slots=True)
class SegmentDraft:
    original: tuple
    orders: tuple
    source: int
    pending: tuple | None
    moved: frozenset
    recipients: tuple
    max_moves: int

    @classmethod
    def open(cls, routes, root, max_moves):
        source, segment = root
        route = routes[source].order
        start = route.index(segment[0])
        if not 1 <= len(segment) <= 3 or route[start:start+len(segment)] != segment:
            raise ValueError('Donor segment must be contiguous')
        orders = [r.order for r in routes]
        orders[source] = route[:start] + route[start+len(segment):]
        return cls(routes, tuple(orders), source, segment, frozenset(segment), (), max_moves)

    @property
    def changed(self):
        return tuple(j for j, r in enumerate(self.original) if r.order != self.orders[j])

    def move(self, move):
        r = move.recipient
        if (self.pending is None or r in self.recipients or len(self.recipients) >= self.max_moves or
                (r == self.source and (not self.recipients or move.ejected is not None))):
            raise ValueError('Illegal cyclic exchange')
        order = self.orders[r]
        if move.ejected is not None:
            at = order.index(move.ejected[0])
            if (order[at:at+len(move.ejected)] != move.ejected or self.moved.intersection(move.ejected)
                    or len(self.recipients)+1 >= self.max_moves):
                raise ValueError('Illegal ejected segment')
            order = order[:at] + order[at+len(move.ejected):]
        if not 0 <= move.position <= len(order):
            raise ValueError('Illegal insertion position')
        segment = self.pending[::-1] if move.reverse else self.pending
        order = order[:move.position] + segment + order[move.position:]
        orders = self.orders[:r] + (order,) + self.orders[r+1:]
        return SegmentDraft(self.original, orders, self.source, move.ejected,
                            self.moved.union(move.ejected or ()), (*self.recipients, r), self.max_moves)


@dataclass(frozen=True, slots=True)
class ClosureProposal(Proposal):
    joint_h: float
    source_close_h: float
    source_close_known: bool
    segment_size: int


def diverse_roots(search, routes, limit=20, *, mixed_lengths=False):
    travel, p = search.i.travel_h, search.p
    scored = []
    for r, route in enumerate(routes):
        order = route.order
        walk = (0, *order, 0)
        direct, _ = p.direct(order)
        burden = max(0., route.cost-direct)
        for length in (1, 2, 3):
            for at in range(len(order)-length+1):
                left, right = walk[at], walk[at+length+1]
                segment = order[at:at+length]
                saving = fsum(travel[a][b] for a, b in zip(walk[at:at+length+1],
                                                          walk[at+1:at+length+2]))-travel[left][right]
                scored.append((r, segment, saving, burden))
    chosen = []
    # Round-robin quotas give costly, charging-heavy and multi-customer
    # donors separate ways into the same policy's support.
    rankings = [
        sorted(scored, key=lambda x: (-x[2], x[0], x[1])),
        sorted(scored, key=lambda x: (-x[3], -x[2], x[0], x[1])),
        sorted((x for x in scored if len(x[1]) > 1), key=lambda x: (-x[2]/len(x[1]), x[0], x[1])),
    ]
    if mixed_lengths:
        rankings = [sorted((x for x in scored if len(x[1]) == 1), key=lambda x: (-x[2], x[0], x[1])),
                    rankings[1], rankings[2]]
    seen = set()
    if mixed_lengths:
        # Interleave so a short root budget still covers each category.
        active = [[iter(ranking), set()] for ranking in rankings]
        while active and len(chosen) < limit:
            remaining = []
            for candidates, donors in active:
                for rid, segment, _, _ in candidates:
                    if rid not in donors and (rid, segment) not in seen:
                        chosen.append((rid, segment))
                        seen.add((rid, segment))
                        donors.add(rid)
                        remaining.append((candidates, donors))
                        break
                if len(chosen) >= limit:
                    break
            active = remaining
        return tuple(chosen)
    for ranking in rankings:
        donors = set()
        for rid, segment, _, _ in ranking:
            if rid not in donors and (rid, segment) not in seen:
                chosen.append((rid, segment))
                seen.add((rid, segment))
                donors.add(rid)
            if len(donors) >= max(1, limit//3):
                break
    for rid, segment, _, _ in rankings[0]:
        if len(chosen) >= limit:
            break
        if (rid, segment) not in seen:
            chosen.append((rid, segment))
    return tuple(chosen[:limit])


def _placements(matrix, order, segment):
    walk = (0, *order, 0)
    return sorted(range(len(walk)-1), key=lambda a: (
        matrix[walk[a]][segment[0]]+matrix[segment[-1]][walk[a+1]]-matrix[walk[a]][walk[a+1]], a))


def _joint(pricing, draft):
    return fsum(pricing.lower(draft.orders[r])-draft.original[r].cost for r in draft.changed)


def closure_proposals(search, draft, deadline, *, capacity=16, screened=False):
    if draft.pending is None:
        return ()
    p, pending = search.p, draft.pending
    matrix = p.matrix
    eligible = [r for r, order in enumerate(draft.orders) if order and r != draft.source
                and r not in draft.recipients]
    near = {r: min(matrix[a][b] for a in pending for b in draft.orders[r]) for r in eligible}
    geography = sorted(eligible, key=lambda r: (near[r], r))[:4]
    burden = sorted(eligible, key=lambda r: (-(draft.original[r].cost-p.direct(draft.orders[r])[0]),
                                             near[r], r))[:3]
    destinations = list(dict.fromkeys([*geography, *burden]))
    if draft.recipients:
        destinations.insert(0, draft.source)
    values, seen = [], set()
    pending_bounds = []
    # Existing changed recipients are final. Their bound contribution can
    # be shared by every candidate rather than recomputed per orientation.
    rest = (fsum(p.lower(draft.orders[j])-draft.original[j].cost
                 for j in draft.changed if j != draft.source) if screened else None)
    donor_order = draft.orders[draft.source]
    donor_saving = p.lower(donor_order)-draft.original[draft.source].cost if screened else 0.
    enumeration_cut = perf_counter()+.45*max(0., deadline-perf_counter()) if screened else deadline
    for rid in destinations:
        if perf_counter() >= enumeration_cut:
            break
        order = draft.orders[rid]
        evictions = [None]
        if rid != draft.source and len(draft.recipients)+1 < draft.max_moves:
            available = [order[a:a+n] for n in (1, 2, 3) for a in range(len(order)-n+1)
                         if not draft.moved.intersection(order[a:a+n])]
            for length in (len(pending), 1, 2, 3):
                options = [z for z in available if len(z) == length]
                if options:
                    # Separate destination compatibility from returning access.
                    donor = draft.orders[draft.source]
                    proximity = lambda z, nodes: min((matrix[a][b] for a in z for b in nodes), default=0.)
                    evictions.extend((min(options, key=lambda z: (proximity(z, pending), z)),
                                      min(options, key=lambda z: (proximity(z, donor), z))))
        old_direct, _ = p.direct(draft.original[rid].order)
        for evicted in dict.fromkeys(evictions):
            if perf_counter() >= enumeration_cut:
                break
            retained = tuple(j for j in order if evicted is None or j not in evicted)
            for reverse in ((False, True) if len(pending) > 1 else (False,)):
                block = pending[::-1] if reverse else pending
                places = _placements(matrix, retained, block)
                for at in dict.fromkeys((*places[:2], 0, len(retained))):
                    if perf_counter() >= enumeration_cut:
                        break
                    move = SegmentMove(rid, at, evicted, reverse)
                    child = draft.move(move)
                    new = child.orders[rid]
                    key = (rid, new, evicted)
                    if key in seen:
                        continue
                    seen.add(key)
                    if screened:
                        proxy = p.energy_lower(new)-draft.original[rid].cost
                        if not isfinite(proxy):
                            continue
                        if rid != draft.source:
                            proxy += donor_saving
                        if evicted is not None:
                            position = _placements(matrix, donor_order, evicted)[0]
                            returned = donor_order[:position]+evicted+donor_order[position:]
                            return_delta = p.energy_lower(returned)-p.energy_lower(donor_order)
                            if isfinite(return_delta):
                                proxy += return_delta
                        pending_bounds.append((proxy + rest, move, child, old_direct))
                        continue
                    lower = p.lower(new)
                    if not isfinite(lower):
                        continue  # This recipient cannot be edited again.
                    joint = _joint(p, child)
                    closure = joint if evicted is None else inf
                    if evicted is not None:
                        donor = child.orders[child.source]
                        rest = fsum(p.lower(child.orders[j])-child.original[j].cost
                                    for j in child.changed if j != child.source)
                        for b in _placements(matrix, donor, evicted)[:2]:
                            closure = min(closure, rest + p.lower(donor[:b]+evicted+donor[b:]) -
                                          child.original[child.source].cost)
                    direct, service = p.direct(new)
                    values.append(ClosureProposal(move, direct-old_direct, lower-draft.original[rid].cost,
                                                  (direct-p.range)/p.range, search.i.horizon_h-service-lower,
                                                  max(0., draft.original[rid].cost-old_direct),
                                                  max(0., lower-p.energy_lower(new)), near.get(rid, 0.),
                                                  len(new), joint, closure, isfinite(closure), len(pending)))
    if screened:
        cheap = sorted(pending_bounds, key=lambda row: row[0])
        groups = {}
        for candidate in cheap:
            move = candidate[1]
            groups.setdefault((move.recipient, len(move.ejected or ())), candidate)
        select = [*list(groups.values())[:capacity], *cheap[:capacity]]
        for _, move, child, old_direct in dict.fromkeys(select):
            if perf_counter() >= deadline:
                break
            rid = move.recipient
            order = child.orders[rid]
            lower = p.lower(order)
            if not isfinite(lower):
                continue
            local = lower-draft.original[rid].cost
            joint = rest+local+(donor_saving if rid != draft.source else 0.)
            closure = joint if move.ejected is None else inf
            if move.ejected is not None:
                for at in _placements(matrix, donor_order, move.ejected)[:2]:
                    returned = donor_order[:at]+move.ejected+donor_order[at:]
                    closure = min(closure, rest+local+p.lower(returned)-draft.original[draft.source].cost)
            direct, service = p.direct(order)
            values.append(ClosureProposal(move, direct-old_direct, local, (direct-p.range)/p.range,
                                          search.i.horizon_h-service-lower, max(0., -old_direct +
                                          draft.original[rid].cost), max(0., lower-p.energy_lower(order)),
                                          near.get(rid,0.), len(order), joint, closure, isfinite(closure),
                                          len(pending)))
    # This projection ranks continuations. A failed direct source return
    # cannot rule out later closure through a different recipient.
    score = lambda q: (q.source_close_h if q.source_close_known else q.joint_h+.15,
                       q.travel_delta_h, q.move.recipient, q.move.position)
    ranked = sorted(values, key=score)
    close = [q for q in ranked if q.move.ejected is None and isfinite(q.joint_h)]
    continue_ = [q for q in ranked if q.move.ejected is not None]
    selected = close[:capacity//3]
    used = set()
    for q in continue_:
        kind = (q.move.recipient, len(q.move.ejected))
        if kind not in used:
            selected.append(q)
            used.add(kind)
        if len(selected) >= capacity:
            break
    return tuple(dict.fromkeys((*selected, *ranked)))[:capacity]


def segment_action(state, root, effort, deadline, *, choose=None, score=None, width=1, screened=False):
    """Price completed candidates in one charged window, with no post-cut acceptance."""
    if not state.current or perf_counter() >= deadline:
        return {'status': 'late', 'steps': 0, 'proposals_seen': 0}
    before = state.value
    initial = SegmentDraft.open(state.current, root, effort)
    frontier = [(0., initial)]
    terminals = {}
    seen, depth = 0, 0
    search_end = perf_counter()+.72*max(0., deadline-perf_counter())
    for _ in range(effort):
        expanded = []
        for accumulated, draft in frontier:
            menu = closure_proposals(state.search, draft, search_end, screened=screened)
            seen += len(menu)
            if not menu or perf_counter() >= search_end:
                continue
            if choose is not None:
                index = choose(draft, menu)
                ranked = () if index is None else ((0., menu[index]),)
            else:
                scores = (score(draft, menu) if score is not None else
                          tuple(-(q.source_close_h if q.source_close_known else q.joint_h+.15) for q in menu))
                ranked = sorted(zip(scores, menu, strict=True), key=lambda x: -x[0])
                if screened:
                    complete = [pair for pair in ranked if pair[1].move.ejected is None]
                    repair = [pair for pair in ranked if pair[1].move.ejected is not None]
                    ranked = (*complete[:width], *repair[:width])
                else:
                    ranked = ranked[:width]
            for merit, q in ranked:
                child = draft.move(q.move)
                if child.pending is None:
                    if q.joint_h < 0.:
                        terminals[child.orders] = (q.joint_h, child)
                else:
                    expanded.append((accumulated+merit if score is not None else merit, child))
        depth += 1
        frontier = sorted(expanded, key=lambda x: -x[0])[:width]
        if not frontier or perf_counter() >= search_end:
            break
    statuses = []
    accepted = None
    # Preserve alternative complete proposals without accepting private
    # partial states, and prioritize the strongest certified bound.
    for _, draft in sorted(terminals.values(), key=lambda x: x[0]):
        if perf_counter() >= deadline:
            break
        status = commit(state, draft, deadline)
        statuses.append(status)
        if status in ('incumbent', 'current'):
            accepted = draft
            break
    state.search.counts['chain_attempts'] += 1
    status = statuses[-1] if statuses else 'no_promising_closure'
    state.search.counts['chain_'+status] += 1
    return {'status': status, 'steps': len(accepted.recipients) if accepted else depth,
            'proposals_seen': seen, 'promising_closures': len(terminals),
            'completed_partitions': sum(len(draft.changed) >= 3 for _, draft in terminals.values()),
            'segment_moves': len(accepted.moved) if accepted else 0, 'improvement_h': before-state.value}
