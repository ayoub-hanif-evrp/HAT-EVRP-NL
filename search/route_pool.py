"""Exact set partitioning over a pool of verified routes."""

from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from charging import RoutePlan, check_solution
from data import Instance


def set_partition(
    instance: Instance,
    pool: list[tuple[tuple[int, ...], RoutePlan]],
    incumbent: list[tuple[tuple[int, ...], RoutePlan]] | None = None,
) -> dict:
    """Choose routes so each customer appears once, at minimum verified duration.

    The incumbent, when it covers every customer, is kept if the solver does
    not find a cheaper feasible combination. Infeasible or overlapping routes
    are left out of the pool.
    """
    customers = list(instance.customers)
    index_of = {customer: index for index, customer in enumerate(customers)}
    usable: list[tuple[tuple[int, ...], RoutePlan]] = []
    seen = set()
    for route, plan in pool:
        key = tuple(route)
        if not key or key in seen or not plan.feasible or plan.stops is None:
            continue
        if any(customer not in index_of for customer in key):
            continue
        if len(set(key)) != len(key):
            continue
        seen.add(key)
        usable.append((key, plan))
    incumbent_routes = []
    if incumbent:
        for route, plan in incumbent:
            key = tuple(route)
            if key and plan.feasible:
                incumbent_routes.append((key, plan))
                if key not in seen:
                    usable.append((key, plan))
                    seen.add(key)
    if not usable:
        return {"feasible": False, "objective": float("inf"), "routes": (), "plans": [], "reason": "empty pool"}
    costs = np.array([plan.duration_hours for _route, plan in usable], dtype=float)
    matrix = np.zeros((len(customers), len(usable)))
    for column, (route, _plan) in enumerate(usable):
        for customer in route:
            matrix[index_of[customer], column] = 1.0
    result = milp(
        costs,
        constraints=LinearConstraint(matrix, np.ones(len(customers)), np.ones(len(customers))),
        integrality=np.ones(len(usable)),
        bounds=Bounds(0, 1),
        options={"time_limit": 5.0},
    )
    chosen = []
    if result.success and result.x is not None:
        for column, value in enumerate(result.x):
            if value > 0.5:
                chosen.append(usable[column])
    covered = [customer for route, _plan in chosen for customer in route]
    valid = False
    reason = "milp did not return a cover"
    if chosen and len(covered) == len(set(covered)) == len(customers):
        valid, reason = check_solution(instance, [plan for _route, plan in chosen])
    incumbent_cost = sum(plan.duration_hours for _route, plan in incumbent_routes) if incumbent_routes else float("inf")
    incumbent_customers = [customer for route, _plan in incumbent_routes for customer in route]
    incumbent_ok = len(incumbent_customers) == len(set(incumbent_customers)) == len(customers)
    chosen_cost = sum(plan.duration_hours for _route, plan in chosen) if valid else float("inf")
    if incumbent_ok and (not valid or incumbent_cost <= chosen_cost + 1e-8):
        valid_inc, inc_reason = check_solution(instance, [plan for _route, plan in incumbent_routes])
        if valid_inc:
            return {
                "feasible": True,
                "objective": incumbent_cost,
                "routes": tuple(route for route, _plan in incumbent_routes),
                "plans": [plan for _route, plan in incumbent_routes],
                "reason": "",
                "source": "incumbent",
            }
        reason = inc_reason
    if not valid:
        return {"feasible": False, "objective": float("inf"), "routes": (), "plans": [], "reason": reason}
    return {
        "feasible": True,
        "objective": chosen_cost,
        "routes": tuple(route for route, _plan in chosen),
        "plans": [plan for _route, plan in chosen],
        "reason": "",
        "source": "milp",
    }
