"""Exact-evaluation construction with matched append and insertion controls."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from math import fsum, inf
from random import Random
from time import perf_counter

from .charging import FixedOrderResult, Status
from .classical import Classical
from .frontier import FrontierEngine
from .validate import TIME_TOL_H, validate_solution


SPACES = ("append", "route_tails", "insertion")
RULES = ("cheapest", "regret")


@dataclass(frozen=True, slots=True)
class Route:
    order: tuple[int, ...]
    plan: FixedOrderResult
    load_kg: float


class BudgetExhausted(Exception):
    pass


class Insertion:
    def __init__(self, instance):
        self.instance = instance
        self.engine = FrontierEngine(instance, cache_capacity=1024)
        self.priority = Classical(instance, engine=self.engine)
        self.slots = instance.fleet_limit or len(instance.customers)
        self.counts = Counter()
        self.price = lru_cache(maxsize=12000)(self._price)

    def _price(self, order, customer, complete_positions, deadline):
        i = self.instance
        positions = range(len(order)+1) if complete_positions else (len(order),)
        candidates = []
        for position in positions:
            candidate = (*order[:position], customer, *order[position:])
            lower = self.engine.lower_bound(candidate)
            reason = "direct_clock_rejected" if lower > i.horizon_h+TIME_TOL_H else "clock_survivors"
            self.counts[reason] += 1
            if lower <= i.horizon_h+TIME_TOL_H:
                candidates.append((lower, position, candidate))
        best = None
        for lower, position, candidate in sorted(candidates):
            if best is not None and lower >= best[0]:
                self.counts["dominated_cost_bounds"] += 1
                continue
            if perf_counter() >= deadline:
                raise BudgetExhausted
            self.counts["exact_calls"] += 1
            result = self.engine.solve(candidate, deadline=deadline)
            if result.status == Status.TIMEOUT:
                raise BudgetExhausted
            if result.status == Status.ERROR:
                raise RuntimeError((candidate, result.reason))
            self.counts[result.status.value] += 1
            if result.status == Status.FEASIBLE and (best is None or result.duration_h < best[0]):
                best = result.duration_h, position, candidate, result
        return best

    def placements(self, plans, customer, space, deadline):
        i = self.instance
        demand = i.nodes[customer].demand_kg
        options = []
        positions = range(len(plans)) if space != "append" else range(max(0, len(plans)-1), len(plans))
        for r in positions:
            route = plans[r]
            if fsum((route.load_kg, demand)) > i.payload_kg:
                self.counts["payload_rejected"] += 1
                continue
            choice = self.price(route.order, customer, space == "insertion", deadline)
            if choice is not None:
                value, index, order, plan = choice
                options.append((value-route.plan.duration_h, r, index, Route(order, plan, fsum((route.load_kg,demand)))))
        if len(plans) < self.slots and demand <= i.payload_kg:
            choice = self.price((), customer, False, deadline)
            if choice is not None:
                value, index, order, plan = choice
                options.append((value+i.vehicle_cost_h, len(plans), index, Route(order, plan, demand)))
        return sorted(options, key=lambda option: option[:3])

    def seed(self, orders, deadline):
        result = []
        if len(orders) > self.slots:
            raise ValueError("Initial partial solution exceeds the fleet cap")
        for order in orders:
            order = tuple(order)
            self.counts["exact_calls"] += 1
            priced = self.engine.solve(order, deadline=deadline)
            if priced.status == Status.TIMEOUT:
                raise BudgetExhausted
            if priced.status != Status.FEASIBLE:
                raise ValueError((order, priced.status, priced.reason))
            result.append(Route(order, priced, fsum(self.instance.nodes[j].demand_kg for j in order)))
        if sum(len(p.order) for p in result) != len({j for p in result for j in p.order}):
            raise ValueError("Initial partial solution visits a customer more than once")
        return result

    def _run(self, initial, space, rule, deadline, seed, attempt, observe):
        plans = list(initial)
        remaining = set(self.instance.customers).difference(*(p.order for p in plans))
        order = self.priority._priority(remaining, Random(seed+7919*attempt), attempt)
        trace = []
        failure = ""
        while remaining:
            if perf_counter() >= deadline:
                failure = "TIMEOUT"
                break
            try:
                if rule == "cheapest":
                    customer = next(j for j in order if j in remaining)
                    options = self.placements(plans, customer, space, deadline)
                    ranked = [(customer, options)] if options else []
                else:
                    ranked = [(j, options) for j in order if j in remaining
                              if (options := self.placements(plans, j, space, deadline))]
                    # Prioritize the alternatives lost by committing an allocation now.
                    ranked.sort(key=lambda item: (-(item[1][1][0]-item[1][0][0] if len(item[1]) > 1 else inf),
                                                  item[1][0][0], item[0]))
            except BudgetExhausted:
                failure = "TIMEOUT"
                break
            if not ranked:
                failure = "NO_PLACEMENT"
                break
            customer, options = ranked[0]
            delta, route, position, inserted = options[0]
            if route == len(plans):
                plans.append(inserted)
            else:
                plans[route] = inserted
            remaining.remove(customer)
            if observe:
                trace.append((customer, route, position, delta))
        return plans, remaining, trace, failure

    def solve(self, *, space, rule, wall_s, seed=0, starts=1, initial=(), observe=False):
        if space not in SPACES or rule not in RULES or starts < 1:
            raise ValueError("Invalid construction policy")
        self.counts.clear()
        self.price.cache_clear()
        started = perf_counter()
        deadline = started+wall_s
        best = None
        first = None
        attempts = []
        try:
            initial = self.seed(initial, deadline)
        except BudgetExhausted:
            return dict(status="TIMEOUT", covered=0, orders=[], wall_s=perf_counter()-started, effort=dict(self.counts))
        for attempt in range(starts):
            if perf_counter() >= deadline:
                break
            plans, residual, trace, failure = self._run(initial, space, rule, deadline, seed, attempt, observe)
            value = fsum(p.plan.duration_h+self.instance.vehicle_cost_h for p in plans)
            rank = len(residual), value
            if best is None or rank < best[0]:
                best = rank, plans, residual, trace, failure
            if not residual and first is None:
                first = perf_counter()-started
            attempts.append(dict(covered=len(self.instance.customers)-len(residual), status=failure or "FEASIBLE"))
        if best is None:
            return dict(status="TIMEOUT", covered=0, orders=[], wall_s=perf_counter()-started, effort=dict(self.counts))
        _, plans, residual, trace, failure = best
        checked = validate_solution(self.instance, [p.plan.stops for p in plans]) if not residual else None
        return dict(status="FEASIBLE" if checked else failure, orders=[p.order for p in plans],
                    residual=sorted(residual), covered=len(self.instance.customers)-len(residual), trace=trace,
                    objective_h=checked.objective_h if checked else None, charge_h=checked.charge_h if checked else None,
                    wait_h=checked.wait_h if checked else None, first_feasible_s=first, wall_s=perf_counter()-started,
                    attempts=attempts, effort=dict(self.counts, placement_cache_hits=self.price.cache_info().hits))
