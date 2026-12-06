"""Budgeted beam of partial decision prefixes, completed by greedy decoding.

Each expansion is one legal route action or one legal customer action.
The greedy route is evaluated first and is replaced only by a shorter
feasible completion. Solver calls stop when the budget is reached.
"""

from __future__ import annotations

from charging import FixedRouteOracle, check_solution, route_sequence_fingerprint
from data import Instance
from model import HATPolicy
from search.neural_guided import _better
from train import decode


def _expansions(step: dict, width: int) -> list[dict]:
    actions = []
    routes = step.get("route_ranked") or []
    customers = step.get("customer_ranked") or []
    chosen_route = step.get("route_chosen")
    chosen_customer = step.get("customer_chosen")
    for index in routes[:width]:
        actions.append({"route": index, "customer": None, "kind": "route"})
    for index in customers[:width]:
        if index == chosen_customer and chosen_route in routes[:1]:
            continue
        actions.append({"route": chosen_route, "customer": index, "kind": "customer"})
    unique = []
    seen = set()
    for action in actions:
        key = (action["route"], action["customer"], action["kind"])
        if key in seen:
            continue
        seen.add(key)
        unique.append(action)
    return unique


def beam_search(
    policy: HATPolicy,
    instance: Instance,
    *,
    width: int = 2,
    max_depth: int = 4,
    max_solver_executions: int = 400,
    duration_coef: float = 0.0,
    oracle: FixedRouteOracle | None = None,
) -> dict:
    shared = oracle or FixedRouteOracle(instance)
    entry_calls = shared.calls
    greedy = decode(
        policy,
        instance,
        sample=False,
        seed=0,
        oracle=shared,
        local_passes=0,
        ruin_iterations=0,
    )
    best = greedy
    seen = {route_sequence_fingerprint(greedy["routes"])}
    # Each beam item is a forced-action prefix. The empty prefix is greedy.
    beam: list[list[dict]] = [[]]
    for _depth in range(max_depth):
        if shared.calls - entry_calls >= max_solver_executions:
            break
        children: list[tuple[float, list[dict]]] = []
        for prefix in beam:
            if shared.calls - entry_calls >= max_solver_executions:
                break
            trace: list = []
            completed = decode(
                policy,
                instance,
                sample=False,
                seed=0,
                oracle=shared,
                forced_actions=prefix,
                trace=trace,
                local_passes=0,
                ruin_iterations=0,
            )
            fingerprint = route_sequence_fingerprint(completed["routes"])
            if fingerprint not in seen and _better(completed, best):
                best = completed
            seen.add(fingerprint)
            if len(prefix) >= len(trace):
                continue
            step = trace[len(prefix)]
            for action in _expansions(step, width):
                score = float(step.get("route_ranked_log_prob", [0.0])[0]) if action["kind"] == "route" else 0.0
                if action["kind"] == "customer":
                    log_probs = step.get("customer_ranked_log_prob") or []
                    ranked = step.get("customer_ranked") or []
                    if action["customer"] in ranked and ranked.index(action["customer"]) < len(log_probs):
                        score = float(log_probs[ranked.index(action["customer"])])
                else:
                    log_probs = step.get("route_ranked_log_prob") or []
                    ranked = step.get("route_ranked") or []
                    if action["route"] in ranked and ranked.index(action["route"]) < len(log_probs):
                        score = float(log_probs[ranked.index(action["route"])])
                child = [*prefix, {"route": action["route"], "customer": action["customer"]}]
                if duration_coef != 0.0 and shared.calls - entry_calls < max_solver_executions:
                    probed = decode(
                        policy,
                        instance,
                        sample=False,
                        seed=0,
                        oracle=shared,
                        forced_actions=child,
                        local_passes=0,
                        ruin_iterations=0,
                    )
                    probe_fingerprint = route_sequence_fingerprint(probed["routes"])
                    if probe_fingerprint not in seen and _better(probed, best):
                        best = probed
                    seen.add(probe_fingerprint)
                    scale = max(float(instance.max_route_hours), 1e-6)
                    penalty = (
                        float(probed["objective"]) / scale
                        if probed["feasible"]
                        else float(len(instance.customers))
                    )
                    score = score - float(duration_coef) * penalty
                children.append((score, child))
        children.sort(key=lambda item: item[0], reverse=True)
        beam = [prefix for _score, prefix in children[:width]]
        if not beam:
            break
    if best["feasible"]:
        valid, reason = check_solution(instance, best["plans"])
        if not valid:
            best = greedy
            best = dict(best)
            best["checker_rejected"] = reason
    reported = dict(best)
    reported["search_solver_executions"] = shared.calls - entry_calls
    reported["beam_width"] = width
    return reported
