"""Compact macro and ejection-pointer observations for the shared actor-critic."""

from dataclasses import dataclass
from math import fsum, log1p
from time import perf_counter

import numpy as np

from .chains import roots
from .closure import diverse_roots
from .region import geographical_group


OPERATORS = ('continue', 'region', 'chain', 'assemble', 'dual', 'inside_chain', 'inside_dual')
ROW_GENERIC, ROW_WIDTH = 12, 22
EDGE_GENERIC, EDGE_WIDTH = 4, 11
EFFORTS = 3
CONTEXT = 16 + 3 * len(OPERATORS)


@dataclass(frozen=True, slots=True)
class Menu:
    rows: np.ndarray
    edges: np.ndarray
    context: np.ndarray
    operators: np.ndarray
    efforts: np.ndarray
    targets: tuple


def _features(state, telemetry, phase, decision_deadline=None):
    s = state.search
    elapsed = max(0., perf_counter() - state.started)
    remaining = max(0., (state.end if decision_deadline is None else decision_deadline) - perf_counter())
    first, last = state.history[0], state.history[-1]
    distinct_support = len(s.pool.columns) / len(s.customers)
    requested = max(1, s.p.counts['pricing_requests'])
    scalar = (log1p(elapsed) / 6, log1p(remaining) / 6, log1p(state.cuts[-1]) / 6,
              elapsed / state.cuts[-1], len(s.customers) / 320, len(state.current) / len(s.customers),
              min(2., fsum(r.cost for r in state.current) / state.value),
              state.value / first[1], log1p(max(0., elapsed - last[0])) / 5,
              log1p(distinct_support) / 6, s.counts['assemblies'] / max(1, state.trial),
              s.counts['assembly_improvements'] / max(1, s.counts['assemblies']),
              s.p.counts['pricing_hits'] / requested, log1p(state.trial) / 9,
              s.p.counts['unknown'] / requested, phase)
    histories = []
    for name in OPERATORS:
        n, gradient, duration = telemetry.get(name, (0, 0., 0.))
        histories.extend((log1p(n) / 4, gradient, log1p(duration) / 5))
    return np.asarray((*scalar, *histories), dtype=np.float32)


def _menu(rows, locations, operators, effort_masks, context, targets):
    array = np.asarray(rows, dtype=np.float32)
    points = np.asarray(locations, dtype=np.float32)
    edge = np.zeros((len(rows), len(rows), EDGE_WIDTH), dtype=np.float32)
    difference = points[:, None] - points[None, :]
    edge[..., 0] = np.linalg.norm(difference, axis=-1)
    edge[..., 1:3] = np.abs(difference)
    edge[..., 3] = np.asarray(operators)[:, None] == np.asarray(operators)[None, :]
    edge[..., 4] = np.abs(array[:, 12, None] - array[None, :, 12])
    edge[..., 5] = np.abs(array[:, 13, None] - array[None, :, 13])
    edge[..., 6] = np.abs(array[:, 15, None] - array[None, :, 15])
    return Menu(array, edge, context, np.asarray(operators, dtype=np.int64),
                np.asarray(effort_masks, dtype=bool), tuple(targets))


def macro_menu(state, telemetry, *, allow_dual=True, closure_search=False, effort_seconds=None,
               screened_closure=False, decision_deadline=None):
    s, inst = state.search, state.search.i
    horizon = inst.horizon_h
    travel = inst.travel_h
    origin = inst.nodes[0]
    scale = inst.euclidean.speed_kmph * horizon
    rows, locations, operators, effort_masks, targets = [], [], [], [], []
    remaining = max(0., (state.end if decision_deadline is None else decision_deadline) - perf_counter())

    def append(op, target, point, desc=(), physical=(), efforts=(True, True, True)):
        if effort_seconds is not None:
            durations = effort_seconds[op]
            if op != 'continue' and remaining < durations[0]:
                return
            efforts = tuple(j == 0 or remaining >= seconds for j, seconds in enumerate(durations))
        operators.append(OPERATORS.index(op))
        targets.append(target)
        locations.append(point)
        rows.append((*desc, *([0.] * (ROW_GENERIC - len(desc))),
                     *physical, *([0.] * (ROW_WIDTH - ROW_GENERIC - len(physical)))))
        effort_masks.append(efforts)

    append('continue', None, (0., 0.), efforts=(True, remaining >= .9, remaining >= 1.7))
    if len(state.current) >= 2 and remaining >= .11:
        donors = (diverse_roots(s, state.current, mixed_lengths=screened_closure) if closure_search else
                  tuple((r, (j,)) for r,j in roots(s, state.current, limit=12)))
        for rid, segment in donors:
            route = state.current[rid]
            customer = segment[0]
            at = route.order.index(customer)
            end = at + len(segment)
            walk = (0, *route.order, 0)
            # Access features describe observed physics, not predicted feasibility.
            drive, service = s.p.direct(route.order)
            actual_travel = fsum(travel[x.node][y.node] for x, y in zip(route.stops, route.stops[1:]))
            actual_charge = max(0., route.cost - actual_travel)
            access = min((travel[customer][z] for z in inst.stations), default=0.)
            direct_delete = fsum(travel[a][b] for a,b in zip(walk[at:end+1], walk[at+1:end+2])) - travel[walk[at]][walk[end+1]]
            place = inst.nodes[customer]
            point = ((place.x_km-origin.x_km)/scale, (place.y_km-origin.y_km)/scale)
            append('chain', (rid, segment if closure_search else customer), point,
                   (route.cost/horizon, drive/horizon, service/horizon, len(route.order)/20,
                    direct_delete/horizon, travel[0][customer]/horizon, at/len(route.order),
                    len(segment)/3 if closure_search else 0.),
                   (actual_charge/horizon, (actual_travel-drive)/horizon, access/horizon,
                    drive/s.p.range, float(bool(inst.stations))),
                   (True, remaining >= .18, remaining >= .30))
    if len(state.best) >= 2 and remaining >= .19:
        geo = geographical_group(s, state.best)
        if geo:
            chosen = [state.best[j] for j in geo]
            append('region', geo, (0., 0.),
                   (len(geo)/4, sum(len(r.order) for r in chosen)/34, sum(r.cost for r in chosen)/state.value),
                   efforts=(True, remaining >= .38, remaining >= .60))
        append('assemble', False, (0., 0.), efforts=(True, remaining >= .4, remaining >= .75))
        if len(state.best) >= 4:
            append('assemble', True, (0., 0.), (.5,), efforts=(True, remaining >= .4, remaining >= .75))
        if allow_dual and remaining >= .45:
            append('dual', None, (0., 0.), efforts=(True, remaining >= .85, remaining >= 1.45))
    context = _features(state, telemetry, 0., decision_deadline)
    return _menu(rows, locations, operators, effort_masks, context, targets)


def pointer_menu(state, telemetry, draft, proposals, *, decision_deadline=None):
    inst = state.search.i
    horizon = inst.horizon_h
    pending = draft.pending[0] if isinstance(draft.pending, tuple) else draft.pending
    origin = inst.nodes[pending]
    scale = inst.euclidean.speed_kmph * horizon
    rows, positions = [], []
    for p in proposals:
        ejected = p.move.ejected[0] if isinstance(p.move.ejected, tuple) else p.move.ejected
        target = inst.nodes[ejected if ejected is not None else draft.original[p.move.recipient].order[0]]
        positions.append(((target.x_km-origin.x_km)/scale, (target.y_km-origin.y_km)/scale))
        generic = (p.travel_delta_h/horizon, p.customer_distance_h/horizon, p.recipient_size/20,
                   p.move.position/max(1, p.recipient_size), float(p.move.ejected is not None),
                   len(draft.recipients)/6, float(p.move.recipient == draft.source))
        physics = (p.lower_delta_h/horizon, p.old_charge_h/horizon, p.range_excess_h,
                   p.horizon_slack_h/horizon, p.gap_detour_h/horizon)
        if hasattr(p, 'joint_h'):
            generic += (p.segment_size/3, float(p.move.reverse), len(p.move.ejected or ())/3)
            physics += (p.joint_h/horizon if np.isfinite(p.joint_h) else 0.,
                        p.source_close_h/horizon if p.source_close_known else 0.,
                        float(p.source_close_known), float(np.isfinite(p.joint_h)))
        rows.append((*generic, *([0.] * (ROW_GENERIC - len(generic))),
                     *physics, *([0.] * (ROW_WIDTH - ROW_GENERIC - len(physics)))))
    stop = [0.] * ROW_WIDTH
    stop[ROW_GENERIC - 1] = 1.
    rows.append(stop)
    positions.append((0., 0.))
    return _menu(rows, positions, [OPERATORS.index('inside_chain')] * len(rows),
                 [(True, False, False)] * len(rows), _features(state, telemetry, 1., decision_deadline),
                 (*range(len(proposals)), None))


def column_menu(state, telemetry, order, moves, *, decision_deadline=None):
    inst = state.search.i
    horizon = inst.horizon_h
    origin = inst.nodes[order[-1]]
    scale = inst.euclidean.speed_kmph * horizon
    rows, positions = [], []
    for move in moves:
        node = inst.nodes[move.customer]
        positions.append(((node.x_km-origin.x_km)/scale, (node.y_km-origin.y_km)/scale))
        generic = (move.direct_h/horizon, inst.travel_h[order[-1]][move.customer]/horizon,
                   len(move.order)/16, float(move.exchange))
        physics = (move.reduced_lower_h/horizon, move.gap_h/horizon, move.dual_h/horizon)
        rows.append((*generic, *([0.] * (ROW_GENERIC - len(generic))),
                     *physics, *([0.] * (ROW_WIDTH - ROW_GENERIC - len(physics)))))
    stop = [0.] * ROW_WIDTH
    stop[ROW_GENERIC - 1] = 1.
    rows.append(stop)
    positions.append((0., 0.))
    return _menu(rows, positions, [OPERATORS.index('inside_dual')] * len(rows),
                 [(True, False, False)] * len(rows), _features(state, telemetry, 2., decision_deadline),
                 (*range(len(moves)), None))
