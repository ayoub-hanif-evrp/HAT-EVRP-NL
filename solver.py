"""Compact randomized-greedy baseline for customer assignment and ordering."""

from __future__ import annotations

from dataclasses import dataclass
from collections import Counter
import math
import random
import time

from charging import FixedRouteOracle, RoutePlan, check_route, check_solution
from data import Instance
from solver_ls import (
    SearchDiagnostics,
    assemble_route_pool,
    local_search,
    ruin_and_repair,
)


@dataclass(frozen=True)
class BaselineResult:
    feasible: bool
    objective_hours: float
    customer_routes: tuple[tuple[int, ...], ...]
    plans: tuple[RoutePlan, ...]
    routes: int
    charging_stops: int
    charging_hours: float
    oracle_calls: int
    runtime_seconds: float
    local_search_seconds: float
    local_improvements: int
    reason: str = ""
    unique_constructions: int = 0


def randomized_greedy(
    instance: Instance,
    restarts: int = 5,
    seed: int = 42,
    rcl_size: int = 3,
    local_search_passes: int = 2,
    local_search_budget: int = 2000,
    deterministic_first: bool = True,
    local_operators: str = "basic",
    max_oracle_calls: int | None = None,
    *,
    oracle: FixedRouteOracle | None = None,
    deadline: float | None = None,
    timings: Counter | None = None,
) -> BaselineResult:
    """Append customers by least feasible duration increase, with an RCL.

    When ``deterministic_first`` is True, only the first restart of *this call*
    is pure greedy. All other restarts sample an RCL with an independent RNG
    seeded by ``seed + restart``. Wall-clock single-trial loops must pass
    ``deterministic_first=False`` (or call once with True, then False) so that
    changing the seed actually changes constructions.
    """
    start = time.perf_counter()
    oracle = FixedRouteOracle(instance) if oracle is None else oracle
    if timings is not None:
        def counted(category, function, *args):
            started = time.perf_counter()
            try:
                return function(*args)
            finally:
                timings[category] += time.perf_counter() - started
    else:
        def counted(_category, function, *args):
            return function(*args)

    def stop() -> bool:
        return (max_oracle_calls is not None and oracle.calls >= max_oracle_calls
                or deadline is not None and time.perf_counter() >= deadline)

    best: tuple[float, list[tuple[int, ...]], list[RoutePlan]] | None = None
    failure_reason = ""
    unique_constructions: set[tuple[tuple[int, ...], ...]] = set()
    budget_hit = False

    for restart in range(restarts):
        if stop():
            budget_hit = True
            break
        rng = random.Random(seed + restart)
        unassigned = set(instance.customers)
        routes: list[tuple[int, ...]] = []
        plans: list[RoutePlan] = []

        while unassigned:
            sequence: tuple[int, ...] = ()
            current_duration = 0.0
            final_plan: RoutePlan | None = None

            while unassigned:
                if stop():
                    budget_hit = True
                    break
                options: list[tuple[float, int, RoutePlan]] = []
                rank_started = time.perf_counter() if timings is not None else 0.0
                ordered = sorted(unassigned)
                if timings is not None:
                    timings["candidate_generation"] += time.perf_counter() - rank_started
                for customer in ordered:
                    if stop():
                        budget_hit = True
                        break
                    candidate_started = time.perf_counter() if timings is not None else 0.0
                    candidate = (*sequence, customer)
                    if timings is not None:
                        timings["candidate_generation"] += time.perf_counter() - candidate_started
                        timings["candidate_count"] += 1
                    plan = oracle.solve(candidate)
                    if plan.feasible:
                        options.append(
                            (plan.duration_hours - current_duration, customer, plan)
                        )
                if budget_hit or not options:
                    break
                options.sort(key=lambda option: (option[0], option[1]))
                use_deterministic = deterministic_first and restart == 0
                if use_deterministic:
                    selected = options[0]
                else:
                    selected = rng.choice(options[: min(rcl_size, len(options))])
                _, customer, final_plan = selected
                sequence = (*sequence, customer)
                current_duration = final_plan.duration_hours
                unassigned.remove(customer)

            if budget_hit:
                failure_reason = ("construction deadline"
                                  if deadline is not None and time.perf_counter() >= deadline
                                  else "oracle budget exhausted")
                break
            if not sequence or final_plan is None:
                failure_reason = (
                    f"no feasible singleton route for customers {sorted(unassigned)}"
                )
                break
            routes.append(sequence)
            plans.append(final_plan)

        if budget_hit:
            break
        if unassigned:
            continue
        valid, reason = counted("validation", check_solution, instance, plans)
        if not valid:
            failure_reason = reason
            continue
        unique_constructions.add(tuple(routes))
        objective = sum(plan.duration_hours for plan in plans)
        if best is None or objective < best[0]:
            best = objective, routes, plans

    elapsed = time.perf_counter() - start
    if best is None:
        return BaselineResult(
            False,
            math.inf,
            (),
            (),
            0,
            0,
            0.0,
            oracle.calls,
            elapsed,
            0.0,
            0,
            failure_reason or "all restarts failed",
            len(unique_constructions),
        )

    objective, routes, plans = best
    local_start = time.perf_counter()
    remaining_calls = None if max_oracle_calls is None else max(0, max_oracle_calls - oracle.calls)
    search_budget = local_search_budget if remaining_calls is None else min(local_search_budget, remaining_calls)
    routes, plans, improvements, _diag = local_search(
        routes,
        plans,
        oracle,
        max_passes=local_search_passes if search_budget > 0 else 0,
        evaluation_budget=search_budget,
        operators=local_operators,
        deadline=deadline,
    )
    local_seconds = time.perf_counter() - local_start
    valid, reason = counted("validation", check_solution, instance, plans)
    if not valid:
        return BaselineResult(
            False,
            math.inf,
            (),
            (),
            0,
            0,
            0.0,
            oracle.calls,
            time.perf_counter() - start,
            local_seconds,
            improvements,
            f"local-search result invalid: {reason}",
            len(unique_constructions),
        )
    objective = sum(plan.duration_hours for plan in plans)
    charging_stops = 0
    charging_hours = 0.0
    for plan in plans:
        check = counted("validation", check_route, instance, plan.stops)
        charging_stops += check.charging_stops
        charging_hours += check.charging_hours
    return BaselineResult(
        True,
        objective,
        tuple(routes),
        tuple(plans),
        len(routes),
        charging_stops,
        charging_hours,
        oracle.calls,
        time.perf_counter() - start,
        local_seconds,
        improvements,
        "",
        len(unique_constructions),
    )
