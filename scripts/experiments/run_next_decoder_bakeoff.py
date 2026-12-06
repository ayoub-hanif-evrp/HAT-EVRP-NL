"""Frozen 20-instance decoder bake-off. One H2 checkpoint, no training."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from charging import FixedRouteOracle, check_solution
from data import generate_synthetic
from search.beam_decoder import beam_search
from search.neural_guided import limited_discrepancy
from search.route_pool import set_partition
from solver import randomized_greedy
from train import decode, load_policy

OUT = ROOT / "results" / "raw" / "next_study" / "bakeoff.csv"
CHECKPOINT = ROOT / "results" / "raw" / "bc_rl_full_v1" / "runs" / "H2_seed42" / "bc_best.pt"
SEED0 = 50100000
N = 20
BUDGET = 400


def _penalized(result_feasible: bool, objective: float, n_customers: int, tmax: float) -> float:
    if result_feasible:
        return float(objective)
    return float(n_customers * tmax)


def _checked(instance, plans, feasible: bool) -> tuple[bool, str]:
    if not feasible:
        return False, ""
    return check_solution(instance, plans)


def main() -> None:
    policy = load_policy(CHECKPOINT)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "seed", "coverable", "method", "feasible", "objective_h", "penalized_h",
        "solver_executions", "runtime_s", "checker_ok", "pool_source",
    ]
    done = set()
    if OUT.exists():
        done = {(row["seed"], row["method"]) for row in csv.DictReader(OUT.open(encoding="utf-8"))}
    with OUT.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not done:
            writer.writeheader()
        for offset in range(N):
            seed = SEED0 + offset
            instance = generate_synthetic(10, seed, generator_version="v2")
            screen = FixedRouteOracle(instance)
            coverable = int(all(screen.solve((customer,)).feasible for customer in instance.customers))
            collected: dict[str, list] = {"classical": [], "neural": []}

            def write_row(method: str, feasible: bool, objective: float, executions: int, runtime: float, plans, source: str = "") -> None:
                ok, _reason = _checked(instance, plans, feasible)
                writer.writerow(
                    {
                        "seed": seed,
                        "coverable": coverable,
                        "method": method,
                        "feasible": int(feasible and ok),
                        "objective_h": "" if not (feasible and ok) else objective,
                        "penalized_h": _penalized(feasible and ok, objective, len(instance.customers), instance.max_route_hours),
                        "solver_executions": executions,
                        "runtime_s": round(runtime, 4),
                        "checker_ok": int(ok or not feasible),
                        "pool_source": source,
                    }
                )
                handle.flush()

            def remember(bucket: str, routes, plans) -> None:
                for route, plan in zip(routes, plans):
                    if plan.feasible:
                        collected[bucket].append((tuple(route), plan))

            jobs = []
            if (str(seed), "h2_greedy") not in done:
                jobs.append("h2_greedy")
            for name in (
                "h2_lds_customer",
                "h2_lds_both",
                "h2_beam2",
                "h2_beam4",
                "classical_greedy",
                "classical_search",
                "route_pool_classical",
                "route_pool_neural",
            ):
                if (str(seed), name) not in done:
                    jobs.append(name)
            if not jobs:
                continue
            oracle = FixedRouteOracle(instance)
            import time
            if "h2_greedy" in jobs:
                t0 = time.perf_counter()
                before = oracle.calls
                with torch.no_grad():
                    greedy = decode(policy, instance, sample=False, oracle=oracle, local_passes=0, ruin_iterations=0)
                write_row("h2_greedy", greedy["feasible"], greedy["objective"], oracle.calls - before, time.perf_counter() - t0, greedy["plans"])
                remember("neural", greedy["routes"], greedy["plans"])
            if "h2_lds_customer" in jobs:
                fresh = FixedRouteOracle(instance)
                t0 = time.perf_counter()
                with torch.no_grad():
                    result = limited_discrepancy(policy, instance, oracle=fresh, max_decisions=4, alternatives=("customer_rank2",), max_solver_executions=BUDGET)
                write_row("h2_lds_customer", result["feasible"], result["objective"], result["search_solver_executions"], time.perf_counter() - t0, result["plans"])
                remember("neural", result["routes"], result["plans"])
            if "h2_lds_both" in jobs:
                fresh = FixedRouteOracle(instance)
                t0 = time.perf_counter()
                with torch.no_grad():
                    result = limited_discrepancy(policy, instance, oracle=fresh, max_decisions=4, alternatives=("customer_rank2", "route_rank2"), max_solver_executions=BUDGET)
                write_row("h2_lds_both", result["feasible"], result["objective"], result["search_solver_executions"], time.perf_counter() - t0, result["plans"])
                remember("neural", result["routes"], result["plans"])
            if "h2_beam2" in jobs:
                fresh = FixedRouteOracle(instance)
                t0 = time.perf_counter()
                with torch.no_grad():
                    result = beam_search(policy, instance, oracle=fresh, width=2, max_depth=4, max_solver_executions=BUDGET)
                write_row("h2_beam2", result["feasible"], result["objective"], result["search_solver_executions"], time.perf_counter() - t0, result["plans"])
                remember("neural", result["routes"], result["plans"])
            if "h2_beam4" in jobs:
                fresh = FixedRouteOracle(instance)
                t0 = time.perf_counter()
                with torch.no_grad():
                    result = beam_search(policy, instance, oracle=fresh, width=4, max_depth=4, max_solver_executions=BUDGET)
                write_row("h2_beam4", result["feasible"], result["objective"], result["search_solver_executions"], time.perf_counter() - t0, result["plans"])
                remember("neural", result["routes"], result["plans"])
            if "classical_greedy" in jobs:
                t0 = time.perf_counter()
                classical = randomized_greedy(instance, restarts=1, seed=seed, local_search_passes=0, local_search_budget=0, max_oracle_calls=BUDGET)
                write_row("classical_greedy", classical.feasible, classical.objective_hours, classical.oracle_calls, time.perf_counter() - t0, list(classical.plans))
                remember("classical", classical.customer_routes, classical.plans)
            if "classical_search" in jobs:
                t0 = time.perf_counter()
                searched = randomized_greedy(
                    instance, restarts=3, seed=seed, local_search_passes=1, local_search_budget=BUDGET, max_oracle_calls=BUDGET,
                )
                write_row("classical_search", searched.feasible, searched.objective_hours, searched.oracle_calls, time.perf_counter() - t0, list(searched.plans))
                remember("classical", searched.customer_routes, searched.plans)
            if "route_pool_classical" in jobs or "route_pool_neural" in jobs:
                incumbent = collected["classical"][:1] if False else None
                # Use the full classical solution as the incumbent when it covers everyone.
                def incumbent_from(bucket: str):
                    groups: dict[tuple, object] = {}
                    for route, plan in collected[bucket]:
                        groups[tuple(route)] = plan
                    return [(route, plan) for route, plan in groups.items()]

                if "route_pool_classical" in jobs:
                    t0 = time.perf_counter()
                    pooled = set_partition(instance, incumbent_from("classical"))
                    write_row("route_pool_classical", pooled["feasible"], pooled["objective"], 0, time.perf_counter() - t0, pooled["plans"], pooled.get("source", ""))
                if "route_pool_neural" in jobs:
                    t0 = time.perf_counter()
                    pooled = set_partition(instance, incumbent_from("neural") + incumbent_from("classical"))
                    write_row("route_pool_neural", pooled["feasible"], pooled["objective"], 0, time.perf_counter() - t0, pooled["plans"], pooled.get("source", ""))
            print({"seed": seed, "coverable": coverable}, flush=True)


if __name__ == "__main__":
    main()
