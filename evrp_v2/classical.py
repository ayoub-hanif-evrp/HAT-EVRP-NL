"""Matched, budgeted exact local search and iterated ruin-and-repair."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import fsum
import random
from time import perf_counter
from typing import Callable

from charging import FixedRouteOracle, OracleStatus, RoutePlan, check_solution
from data import Instance
from evrp_v2.bounds import Bounds, RouteBound
from evrp_v2.moves import Move, Route, moves

IMPROVEMENT_H = 1e-8


@dataclass(frozen=True)
class Method:
    fast_path: bool = True
    cache: bool = True
    safe_bounds: bool = True
    rank: str = "none"
    ils: bool = False


METHODS = {
    "B1": Method(False, False, False),
    "B1_cache": Method(False, True, False),
    "B1_fast": Method(True, True, False),
    "B2": Method(),
    "B3": Method(rank="geometry"),
    "B4": Method(rank="charging"),
    "B5_geometry": Method(rank="geometry", ils=True),
    "B5_charging": Method(rank="charging", ils=True),
}


class OracleFailure(RuntimeError):
    pass


@dataclass(frozen=True)
class State:
    routes: tuple[Route, ...]
    plans: tuple[RoutePlan, ...]
    objective_h: float

    @classmethod
    def build(cls, routes, plans):
        ordered = sorted(zip(routes, plans, strict=True), key=lambda item: item[0])
        return cls(tuple(r for r, _ in ordered), tuple(p for _, p in ordered),
                   fsum(plan.duration_hours for _, plan in ordered))

    def replace(self, move: Move, exact: tuple[RoutePlan, ...]):
        kept = [(r, p) for i, (r, p) in enumerate(zip(self.routes, self.plans, strict=True))
                if i not in move.affected]
        return State.build([r for r, _ in kept] + list(move.routes),
                           [p for _, p in kept] + list(exact))


@dataclass(frozen=True)
class PreparedMove:
    move: Move
    bound: tuple[RouteBound, ...]
    old_h: float
    priority: float


class Search:
    def __init__(
        self, instance: Instance, method: Method, *, seed: int, policy: dict,
        wall_limit: float, execution_limit: int | None = None,
        clock: Callable[[], float] = perf_counter,
    ):
        self.clock = clock
        self.started = clock()
        self.deadline = self.started + wall_limit
        self.execution_limit = execution_limit
        self.oracle = FixedRouteOracle(instance, fast_path=method.fast_path,
                                       cache_size=32768 if method.cache else 0, measure=True)
        self.instance = instance
        self.bounds = Bounds(self.oracle)
        self.policy = policy
        self.method = method
        self.rng = random.Random(seed)
        self.best: State | None = None
        self.start_state: State | None = None
        self.trace: list[dict] = []
        self.counters = Counter()
        self.times = Counter({"initialization": clock() - self.started})
        self.status = "RUNNING"
        self.reason = ""

    def stop(self) -> bool:
        if self.clock() >= self.deadline:
            return True
        return self.execution_limit is not None and self.oracle.calls >= self.execution_limit

    def exact(self, route: Route) -> RoutePlan | None:
        if self.stop():
            return None
        plan = self.oracle.solve(route)
        if plan.status in (OracleStatus.ERROR, OracleStatus.TIMEOUT):
            raise OracleFailure(f"{route}: {plan.status} {plan.reason}")
        if self.clock() >= self.deadline:
            self.counters["late_oracle_results"] += 1
            return None
        return plan

    def validate(self, state: State) -> bool:
        start = self.clock()
        valid, reason = check_solution(self.instance, list(state.plans))
        self.times["validation"] += self.clock() - start
        if not valid:
            raise OracleFailure(f"Invalid incumbent: {reason}")
        return self.clock() <= self.deadline

    def offer(self, state: State, source: str) -> bool:
        if not self.validate(state):
            return False
        if self.best is None or state.objective_h < self.best.objective_h - IMPROVEMENT_H:
            self.best = state
            self.trace.append({
                "wall_s": self.clock() - self.started, "full_h": state.objective_h,
                "calls": self.oracle.calls, "requests": self.oracle.requests, "source": source,
            })
        return True

    def insertion_options(self, routes, customer: int, limit: int):
        instance = self.instance
        travel = instance.travel_hours
        depot = instance.depot
        started = self.clock()
        options = []
        for route_index, route in enumerate(routes):
            sequence = (depot, *route, depot)
            options.extend(
                (travel[a][customer] + travel[customer][b] - travel[a][b], route_index, index)
                for index, (a, b) in enumerate(zip(sequence, sequence[1:]))
            )
        options.sort()
        self.times["generation"] += self.clock() - started
        return options[:limit]

    def construct(self) -> State | None:
        # The same greedy insertion order, neighborhood and positive-gain rule
        # are used for every classical arm.
        routes = [(c,) for c in self.instance.customers]
        plans = []
        for route in routes:
            plan = self.exact(route)
            if plan is None:
                return None
            if not plan.feasible:
                self.reason = f"singleton route {route[0]} exhausted"
                return None
            plans.append(plan)
        state = State.build(routes, plans)
        if not self.offer(state, "singleton_start"):
            return None
        order = sorted(self.instance.customers,
                       key=lambda c: (-self.instance.travel_hours[self.instance.depot][c], c))
        for customer in order:
            if self.stop():
                break
            try:
                source = state.routes.index((customer,))
            except ValueError:
                continue
            limit = self.policy["start_insertion_options"]
            choices = self.insertion_options(state.routes, customer, limit + 2)
            winner = None
            best_delta = -IMPROVEMENT_H
            for _, target, gap in choices:
                if target == source:
                    continue
                route = state.routes[target]
                inserted = (*route[:gap], customer, *route[gap:])
                plan = self.exact(inserted)
                if plan is None:
                    break
                if not plan.feasible:
                    continue
                delta = plan.duration_hours - state.plans[source].duration_hours - state.plans[target].duration_hours
                if delta < best_delta:
                    best_delta = delta
                    winner = Move.build("start_insert", (source, target), (inserted,)), (plan,)
            if winner is not None:
                improved = state.replace(*winner)
                if not self.offer(improved, "greedy_start"):
                    break
                state = improved
        return state

    def prepare(self, state: State, move: Move, rank: str, safe: bool) -> PreparedMove | None:
        start = self.clock()
        old_h = fsum(state.plans[index].duration_hours for index in move.affected)
        metrics = (tuple(self.bounds.measure(route, rank == "charging") for route in move.routes)
                   if safe or rank != "none" else ())
        if safe and (self.bounds.impossible(metrics) or self.bounds.cannot_improve(metrics, old_h, IMPROVEMENT_H)):
            self.times["screening"] += self.clock() - start
            self.counters["safe_rejections"] += 1
            return None
        if rank == "charging":
            priority = self.bounds.charging_priority(metrics, old_h)
        elif rank == "geometry":
            priority = fsum(b.travel_h for b in metrics) - fsum(
                self.bounds.measure(state.routes[index]).travel_h for index in move.affected
            )
        else:
            priority = 0.0
        self.times["screening"] += self.clock() - start
        return PreparedMove(move, metrics, old_h, priority)

    def prepared_moves(self, state: State):
        candidates = moves(state.routes)
        while not self.stop():
            start = self.clock()
            move = next(candidates, None)
            self.times["generation"] += self.clock() - start
            if move is None:
                return
            self.counters["generated_moves"] += 1
            item = self.prepare(state, move, self.method.rank, self.method.safe_bounds)
            if item is not None:
                yield item
        self.counters["interrupted_enumerations"] += 1

    def evaluate(self, item: PreparedMove) -> tuple[RoutePlan, ...] | None:
        result = []
        self.counters["attempted_moves"] += 1
        for route in item.move.routes:
            plan = self.exact(route)
            if plan is None:
                self.counters["budget_deferred_moves"] += 1
                return None
            if not plan.feasible:
                self.counters["infeasible_moves"] += 1
                self.counters["exact_moves"] += 1
                return None
            result.append(plan)
        self.counters["feasible_moves"] += 1
        self.counters["exact_moves"] += 1
        return tuple(result)

    def improve(self, state: State, cap: int | None = None) -> State:
        candidates = self.prepared_moves(state)
        if self.method.rank != "none":
            items = list(candidates)
            started = self.clock()
            items.sort(key=lambda item: (item.priority, item.move))
            self.times["screening"] += self.clock() - started
            candidates = iter(items)
        winner = state
        complete = not self.stop()
        for index, item in enumerate(candidates):
            if self.stop() or cap is not None and index >= cap:
                self.counters["budget_deferred_moves"] += 1
                complete = False
                break
            plans = self.evaluate(item)
            if plans is None:
                continue
            new_h = fsum(p.duration_hours for p in plans)
            if state.objective_h - item.old_h + new_h >= winner.objective_h - IMPROVEMENT_H:
                continue
            candidate = state.replace(item.move, plans)
            if not self.offer(candidate, item.move.kind):
                complete = False
                break
            winner = candidate
        if winner is not state:
            self.counters["accepted_ls_moves"] += 1
        elif complete and not self.stop():
            self.counters["exhausted_local_optima"] += 1
        return winner

    def repair_choices(self, routes: list[Route], plans: list[RoutePlan], customer: int):
        choices = []
        for _, index, gap in self.insertion_options(routes, customer, self.policy["repair_insertion_options"]):
            route = routes[index]
            inserted = (*route[:gap], customer, *route[gap:])
            if self.bounds.impossible((self.bounds.measure(inserted),)):
                self.counters["repair_bound_rejections"] += 1
                continue
            plan = self.exact(inserted)
            if plan is None:
                return []
            if plan.feasible:
                choices.append((plan.duration_hours - plans[index].duration_hours, index, inserted, plan))
        singleton = self.exact((customer,))
        if singleton is not None and singleton.feasible:
            choices.append((singleton.duration_hours, len(routes), (customer,), singleton))
        return sorted(choices, key=lambda choice: choice[:3])

    def perturb(self, state: State) -> State | None:
        started = self.clock()
        count = min(self.policy["ruin_size_cap"], max(2, round(len(self.instance.customers)
                                                             * self.policy["ruin_fraction"])))
        if self.rng.random() < 0.5:
            pivot = self.rng.choice(self.instance.customers)
            removed = set(sorted(self.instance.customers,
                                 key=lambda c: (self.instance.travel_hours[pivot][c], c))[:count])
        else:
            removed = set(self.rng.sample(self.instance.customers, count))
        self.times["generation"] += self.clock() - started
        routes, plans = [], []
        for route, existing in zip(state.routes, state.plans, strict=True):
            kept = tuple(c for c in route if c not in removed)
            if not kept:
                continue
            plan = existing if kept == route else self.exact(kept)
            if plan is None or not plan.feasible:
                return None
            routes.append(kept)
            plans.append(plan)
        while removed:
            if self.stop():
                return None
            scored = []
            for customer in sorted(removed):
                choices = self.repair_choices(routes, plans, customer)
                if not choices:
                    continue
                # A unique known insertion is handled before optional choices.
                regret = choices[1][0] - choices[0][0] if len(choices) > 1 else float("inf")
                scored.append((-regret, customer, choices[0]))
            if not scored:
                return None
            _, customer, (_, index, inserted, plan) = min(scored, key=lambda entry: entry[:2])
            if index == len(routes):
                routes.append(inserted)
                plans.append(plan)
            else:
                routes[index], plans[index] = inserted, plan
            removed.remove(customer)
        candidate = State.build(routes, plans)
        if not self.offer(candidate, "perturb_repair"):
            return None
        self.counters["accepted_perturbations"] += 1
        return candidate

    def run(self) -> State | None:
        try:
            state = self.construct()
            self.start_state = state
            if state is not None:
                if self.method.ils:
                    cap = 3 * self.policy["ordered_block_size"]
                    for iteration in range(self.policy["max_ils_iterations"]):
                        if self.stop():
                            break
                        state = self.improve(state, cap=cap)
                        if self.stop():
                            break
                        perturbation = self.perturb(state)
                        if perturbation is not None:
                            state = perturbation
                        elif self.best is not None:
                            state = self.best
                        self.counters["ils_iterations"] = iteration + 1
                else:
                    while not self.stop():
                        improved = self.improve(state)
                        if improved is state:
                            break
                        state = improved
            if self.best is not None:
                self.validate(self.best)
                self.status = "FEASIBLE"
            else:
                self.status = "TIMEOUT" if self.stop() else "NO_SOLUTION"
        except OracleFailure as error:
            self.status = "ERROR"
            self.reason = str(error)
        return self.best
