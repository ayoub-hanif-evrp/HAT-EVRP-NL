"""One capped insertion and exact-evaluation local search for DC-RF comparisons."""

from dataclasses import dataclass
from math import fsum, inf
import random
from time import perf_counter

from ._legacy.moves import moves
from .charging import FixedOrderResult, Status
from .frontier import FrontierEngine
from .validate import validate_solution


@dataclass(frozen=True, slots=True)
class ClassicalResult:
    status: Status
    paths: tuple = ()
    orders: tuple = ()
    objective_h: float | None = None
    evaluations: int = 0
    first_feasible_s: float | None = None
    accepted_moves: int = 0
    reason: str = ""


class Classical:
    def __init__(self, instance, *, engine=None):
        self.i = instance
        self.engine = engine or FrontierEngine(instance, cache_capacity=256)
        self.evaluations = 0
        self.cap = instance.fleet_limit or len(instance.customers)

    def _eval(self, order, deadline):
        self.evaluations += 1
        return self.engine.solve(order, deadline=deadline)

    def _insert(self, plans, node, slots, fixed_prefix, deadline):
        i = self.i
        proposals = []
        for r, (order, current) in enumerate(plans):
            if fsum(i.nodes[j].demand_kg for j in (*order, node)) > i.payload_kg:
                continue
            start = len(fixed_prefix) if r == 0 else 0
            for at in range(start, len(order)+1):
                candidate = (*order[:at], node, *order[at:])
                bound = self.engine.lower_bound(candidate)
                if bound <= i.horizon_h + 1e-7:
                    proposals.append((bound-current.duration_h, r, candidate))
        if len(plans) < slots:
            bound = self.engine.lower_bound((node,))
            if bound <= i.horizon_h + 1e-7:
                proposals.append((bound+i.vehicle_cost_h, len(plans), (node,)))
        best = None
        for lower, r, order in sorted(proposals):
            if perf_counter() >= deadline or (best is not None and lower >= best[0]):
                break
            result = self._eval(order, deadline)
            if result.status != Status.FEASIBLE:
                continue
            delta = result.duration_h + (i.vehicle_cost_h if r == len(plans) else -plans[r][1].duration_h)
            if best is None or delta < best[0]:
                best = delta, r, order, result
        if best is None:
            return False
        _, r, order, result = best
        if r == len(plans):
            plans.append((order, result))
        else:
            plans[r] = (order, result)
        return True

    def _priority(self, pending, rng, attempt):
        i = self.i
        jitter = {j: rng.random() for j in pending}

        def key(j):
            a, b = i.nodes[j].window_h or (0.0, i.horizon_h)
            far = i.travel_h[0][j]
            if attempt % 3 == 0:
                return b - 0.65*far, -i.nodes[j].demand_kg, j
            if attempt % 3 == 1:
                return b - 1.4*far + 0.28*jitter[j], -(b-a), j
            return (b-a) - 0.30*far + 0.22*jitter[j], b, j

        return sorted(pending, key=key)

    def _improve(self, plans, max_open, deadline, eval_cap, frozen_first, *, accept=None):
        i = self.i
        accepted = 0
        while perf_counter() < deadline and self.evaluations < eval_cap:
            by_order = dict(plans)
            orders = tuple(by_order)
            shortlist = []
            for move in moves(orders):
                if perf_counter() >= deadline:
                    break
                if (frozen_first and 0 in move.affected) or len(orders)-len(move.affected)+len(move.routes) > max_open:
                    continue
                if any(fsum(i.nodes[j].demand_kg for j in r) > i.payload_kg for r in move.routes):
                    continue
                old = fsum(by_order[orders[k]].duration_h+i.vehicle_cost_h for k in move.affected)
                base = fsum(self.engine.lower_bound(r)+i.vehicle_cost_h for r in move.routes)
                if base < old - 1e-9:
                    shortlist.append((base-old, move, old))
            winner = None
            for lower, move, old in sorted(shortlist):
                if perf_counter() >= deadline or self.evaluations >= eval_cap or (winner and lower >= winner[0]):
                    break
                trial = []
                for order in move.routes:
                    result = self._eval(order, deadline)
                    if result.status != Status.FEASIBLE:
                        break
                    trial.append((order, result))
                if len(trial) == len(move.routes):
                    delta = fsum(result.duration_h+i.vehicle_cost_h for _, result in trial)-old
                    if delta < -1e-9 and (winner is None or delta < winner[0]):
                        winner = delta, move, trial
            if winner is None:
                break
            _, move, trial = winner
            candidate = [item for index, item in enumerate(plans) if index not in move.affected] + trial
            if accept is not None and not accept(candidate):
                break
            plans = candidate
            accepted += 1
        return plans, accepted

    def solve(self, *, wall_s, seed=0, starts=3, move_evaluations=150, closed=(), prefix=(), accept=None):
        i = self.i
        started = perf_counter()
        deadline = started + wall_s
        before = self.evaluations
        fixed = tuple(tuple(s.node for s in path if s.node in i.customers) for path in closed)
        pending = set(i.customers).difference(prefix, *fixed)
        slots = self.cap - len(closed)
        # With an empty uncovered set all committed routes are already complete.
        if slots <= 0 and (pending or prefix):
            return ClassicalResult(Status.PROVEN_INFEASIBLE, reason="Fleet exhausted")
        weights = fsum(i.nodes[j].demand_kg for j in pending | set(prefix))
        if weights > slots*i.payload_kg:
            return ClassicalResult(Status.PROVEN_INFEASIBLE, reason="Insufficient aggregate capacity")
        initial = self._eval(prefix, deadline) if prefix else None
        if initial is not None and initial.status != Status.FEASIBLE:
            return ClassicalResult(initial.status, evaluations=self.evaluations-before, reason=initial.reason)
        rng = random.Random(seed)
        best = None
        first = None
        cutoff = started + wall_s * (0.72 if move_evaluations else 1.0)
        for attempt in range(starts):
            if perf_counter() >= cutoff:
                break
            plans = [(tuple(prefix), initial)] if prefix else []
            if not all(self._insert(plans, j, slots, prefix, cutoff) for j in self._priority(pending, rng, attempt)):
                continue
            value = fsum(result.duration_h+i.vehicle_cost_h for _, result in plans)
            if first is None:
                first = perf_counter()-started
            if best is None or value < best[0]:
                if accept is not None and not accept(plans):
                    break
                best = value, plans
        if best is None:
            return ClassicalResult(Status.TIMEOUT if perf_counter() >= cutoff else Status.UNKNOWN,
                                   evaluations=self.evaluations-before, reason="Capped insertion did not construct a cover")
        plans, accepted = self._improve(best[1], slots, deadline, self.evaluations+move_evaluations, bool(prefix), accept=accept)
        paths = (*closed, *(result.stops for _, result in plans))
        full = validate_solution(i, paths)
        return ClassicalResult(Status.FEASIBLE, paths, (*fixed, *(r for r, _ in plans)), full.objective_h,
                               self.evaluations-before, first, accepted)
