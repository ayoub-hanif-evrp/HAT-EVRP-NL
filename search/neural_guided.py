"""Limited-discrepancy construction over the existing hierarchical decoder.

The greedy completion stays the incumbent. A deviation is one legal
second-ranked route action or customer action, then greedy completion.
Route ranks and customer ranks are never treated as the same index.
"""

from __future__ import annotations

from charging import FixedRouteOracle, check_solution, route_sequence_fingerprint
from data import Instance
from model import HATPolicy
from train import decode


def _better(candidate: dict, incumbent: dict) -> bool:
    if not candidate["feasible"]:
        return False
    if not incumbent["feasible"]:
        return True
    return float(candidate["objective"]) < float(incumbent["objective"]) - 1e-8


def _choices(step: dict, alternatives: tuple[str, ...]) -> list[tuple[str, dict]]:
    choices = []
    if "customer_rank2" in alternatives and len(step.get("customer_ranked") or []) > 1:
        alternative = step["customer_ranked"][1]
        if alternative != step["customer_chosen"]:
            choices.append(("customer_rank2", {"route": step["route_chosen"], "customer": alternative}))
    if "route_rank2" in alternatives and len(step.get("route_ranked") or []) > 1:
        alternative = step["route_ranked"][1]
        if alternative != step["route_chosen"]:
            choices.append(("route_rank2", {"route": alternative, "customer": None}))
    return choices


def limited_discrepancy(
    policy: HATPolicy,
    instance: Instance,
    *,
    max_decisions: int = 4,
    alternatives: tuple[str, ...] = ("customer_rank2",),
    max_discrepancies: int = 1,
    max_solver_executions: int = 400,
    oracle: FixedRouteOracle | None = None,
) -> dict:
    """Return the best feasible completion inside the solver budget.

    The result is never a longer feasible route than the greedy incumbent.
    ``decode_solver_executions`` on the result is the sum of per-call deltas.
    """
    shared = oracle or FixedRouteOracle(instance)
    entry_calls = shared.calls
    trace: list = []
    greedy = decode(
        policy,
        instance,
        sample=False,
        seed=0,
        oracle=shared,
        trace=trace,
        local_passes=0,
        ruin_iterations=0,
    )
    best = greedy
    seen = {route_sequence_fingerprint(greedy["routes"])}
    attempts = []
    for decision, step in enumerate(trace[:max_decisions]):
        if shared.calls - entry_calls >= max_solver_executions:
            break
        forced_prefix = [
            {"route": previous["route_chosen"], "customer": previous["customer_chosen"]}
            for previous in trace[:decision]
        ]
        for name, choice in _choices(step, alternatives):
            if shared.calls - entry_calls >= max_solver_executions:
                break
            candidate = decode(
                policy,
                instance,
                sample=False,
                seed=0,
                oracle=shared,
                forced_actions=[*forced_prefix, choice],
                local_passes=0,
                ruin_iterations=0,
            )
            fingerprint = route_sequence_fingerprint(candidate["routes"])
            duplicate = fingerprint in seen
            seen.add(fingerprint)
            improved = (not duplicate) and _better(candidate, best)
            if improved:
                best = candidate
            attempts.append(
                {
                    "decision": decision,
                    "alternative": name,
                    "duplicate": int(duplicate),
                    "improved": int(improved),
                    "feasible": int(bool(candidate["feasible"])),
                    "decode_solver_executions": candidate["decode_solver_executions"],
                    "depth": 1,
                }
            )
            if max_discrepancies < 2:
                continue
            second_trace: list = []
            decode(
                policy,
                instance,
                sample=False,
                seed=0,
                oracle=shared,
                forced_actions=[*forced_prefix, choice],
                trace=second_trace,
                local_passes=0,
                ruin_iterations=0,
            )
            for later, later_step in enumerate(second_trace[:max_decisions]):
                if later <= decision:
                    continue
                if shared.calls - entry_calls >= max_solver_executions:
                    break
                later_prefix = [
                    {"route": previous["route_chosen"], "customer": previous["customer_chosen"]}
                    for previous in second_trace[:later]
                ]
                for later_name, later_choice in _choices(later_step, alternatives):
                    if shared.calls - entry_calls >= max_solver_executions:
                        break
                    nested = decode(
                        policy,
                        instance,
                        sample=False,
                        seed=0,
                        oracle=shared,
                        forced_actions=[*later_prefix, later_choice],
                        local_passes=0,
                        ruin_iterations=0,
                    )
                    fingerprint = route_sequence_fingerprint(nested["routes"])
                    duplicate = fingerprint in seen
                    seen.add(fingerprint)
                    improved = (not duplicate) and _better(nested, best)
                    if improved:
                        best = nested
                    attempts.append(
                        {
                            "decision": later,
                            "alternative": later_name,
                            "duplicate": int(duplicate),
                            "improved": int(improved),
                            "feasible": int(bool(nested["feasible"])),
                            "decode_solver_executions": nested["decode_solver_executions"],
                            "depth": 2,
                        }
                    )
    checked = True
    if best["feasible"]:
        checked, reason = check_solution(instance, best["plans"])
        if not checked:
            best = greedy
            best["checker_rejected"] = reason
    reported = dict(best)
    reported["discrepancy_attempts"] = attempts
    reported["lifetime_solver_executions"] = shared.calls
    reported["search_solver_executions"] = shared.calls - entry_calls
    reported["incumbent_kept"] = best is greedy or reported.get("checker_rejected") is not None
    reported["checker_accepted"] = checked
    return reported
