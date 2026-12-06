"""Decoder ownership, per-call oracle accounting, and checker regressions."""

from __future__ import annotations

import copy
import unittest

import torch

from charging import FixedRouteOracle, check_route, check_solution
from data import generate_synthetic
from model import HATPolicy, PolicyConfig
from search.neural_guided import limited_discrepancy
from solver_ls import local_search
from train import decode, load_trusted_checkpoint, route_state


def _policy() -> HATPolicy:
    torch.manual_seed(0)
    policy = HATPolicy(PolicyConfig(history=True, deepsets=False, d_model=32, layers=1, heads=4))
    policy.eval()
    return policy


class DecoderOwnershipTests(unittest.TestCase):
    def test_repeated_decodes_do_not_change_the_caller_route(self) -> None:
        instance = generate_synthetic(6, 21, generator_version="v2")
        oracle = FixedRouteOracle(instance)
        customer = instance.customers[0]
        plan = oracle.solve((customer,))
        if not plan.feasible:
            self.skipTest("singleton route is physically infeasible")
        original = route_state(instance, (customer,), plan)
        snapshot = copy.deepcopy(original)
        policy = _policy()
        for _ in range(2):
            with torch.no_grad():
                decode(
                    policy,
                    instance,
                    sample=False,
                    oracle=oracle,
                    initial_routes=[original],
                    local_passes=0,
                    ruin_iterations=0,
                )
        self.assertEqual(original["customers"], snapshot["customers"])
        self.assertEqual(original["closed"], snapshot["closed"])
        self.assertEqual(original["duration"], snapshot["duration"])

    def test_shared_oracle_deltas_sum_to_the_lifetime_increase(self) -> None:
        instance = generate_synthetic(6, 22, generator_version="v2")
        oracle = FixedRouteOracle(instance)
        policy = _policy()
        before = oracle.calls
        with torch.no_grad():
            first = decode(policy, instance, sample=False, oracle=oracle, local_passes=0, ruin_iterations=0)
            second = decode(policy, instance, sample=False, oracle=oracle, local_passes=0, ruin_iterations=0)
        self.assertEqual(first["decode_solver_executions"] + second["decode_solver_executions"], oracle.calls - before)
        self.assertEqual(first["oracle_solver_executions"], oracle.calls - second["decode_solver_executions"])
        self.assertGreater(second["decode_cache_hits"], 0)
        self.assertEqual(first["search_runtime_s"], 0.0)
        self.assertGreaterEqual(first["total_runtime_s"], first["decode_runtime_s"])


class CheckerRegressionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.instance = generate_synthetic(6, 23, generator_version="v2")
        self.oracle = FixedRouteOracle(self.instance)

    def _feasible_customer(self):
        for customer in self.instance.customers:
            plan = self.oracle.solve((customer,))
            if plan.feasible and plan.stops is not None:
                return customer, plan
        self.skipTest("no feasible dedicated route")

    def test_duplicate_sequence_does_not_call_the_solver(self) -> None:
        customer = self.instance.customers[0]
        before = self.oracle.calls
        plan = self.oracle.solve((customer, customer))
        self.assertFalse(plan.feasible)
        self.assertEqual(self.oracle.calls, before)
        self.assertEqual(self.oracle.requests, before + 1)

    def test_solver_and_checker_agree(self) -> None:
        customer, plan = self._feasible_customer()
        check = check_route(self.instance, plan.stops, (customer,))
        self.assertTrue(check.feasible)
        self.assertAlmostEqual(check.duration_hours, plan.duration_hours, places=7)
        self.assertNotIn(len(self.instance.nodes), [node for node, _ in plan.stops])

    def test_duration_at_the_limit_is_feasible_and_just_over_is_not(self) -> None:
        from dataclasses import replace

        customer, plan = self._feasible_customer()
        at_limit = replace(self.instance, max_route_hours=plan.duration_hours)
        over = replace(self.instance, max_route_hours=plan.duration_hours - 1e-4)
        self.assertTrue(check_route(at_limit, plan.stops, (customer,)).feasible)
        self.assertFalse(check_route(over, plan.stops, (customer,)).feasible)

    def test_zero_charge_and_a_repeated_station_visit(self) -> None:
        customer, plan = self._feasible_customer()
        station = self.instance.stations[0]
        depot = self.instance.depot
        direct = ((depot, None), (customer, None), (depot, None))
        via_zero = ((depot, None), (station, 0.0), (customer, None), (depot, None))
        repeated = (
            (depot, None),
            (station, 0.0),
            (station, 0.0),
            (customer, None),
            (depot, None),
        )
        direct_check = check_route(self.instance, direct, (customer,))
        if not direct_check.feasible:
            self.skipTest("customer is not reachable without charging")
        zero = check_route(self.instance, via_zero, (customer,))
        self.assertEqual(zero.charging_stops, 0)
        again = check_route(self.instance, repeated, (customer,))
        if again.feasible:
            self.assertEqual(again.charging_stops, 0)
            self.assertEqual(again.customers, (customer,))
        else:
            self.assertTrue(again.reason)

    def test_coverage_rejects_a_duplicate_and_a_missing_customer(self) -> None:
        customer, plan = self._feasible_customer()
        other = next(item for item in self.instance.customers if item != customer)
        other_plan = self.oracle.solve((other,))
        if not other_plan.feasible:
            self.skipTest("second dedicated route is infeasible")
        duplicate, reason = check_solution(self.instance, [plan, plan])
        self.assertFalse(duplicate)
        self.assertIn("multiple routes", reason)
        missing, missing_reason = check_solution(self.instance, [plan, other_plan])
        self.assertFalse(missing)
        self.assertIn("coverage mismatch", missing_reason)

    def test_local_search_does_not_worsen_its_incumbent(self) -> None:
        customer, plan = self._feasible_customer()
        start = plan.duration_hours
        routes, plans, _improvements, _diag = local_search(
            [(customer,)],
            [plan],
            self.oracle,
            max_passes=1,
            evaluation_budget=20,
            operators="basic",
        )
        self.assertLessEqual(sum(item.duration_hours for item in plans), start + 1e-8)
        self.assertEqual(routes, [(customer,)])


class RoutePoolTests(unittest.TestCase):
    def test_singleton_pool_covers_every_customer(self) -> None:
        from search.route_pool import set_partition

        instance = generate_synthetic(6, 30, generator_version="v2")
        oracle = FixedRouteOracle(instance)
        pool = []
        for customer in instance.customers:
            plan = oracle.solve((customer,))
            self.assertTrue(plan.feasible)
            pool.append(((customer,), plan))
        result = set_partition(instance, pool)
        self.assertTrue(result["feasible"])
        self.assertAlmostEqual(result["objective"], sum(plan.duration_hours for _route, plan in pool), places=6)
        valid, reason = check_solution(instance, result["plans"])
        self.assertTrue(valid, reason)


class TrustedCheckpointAndDiscrepancyTests(unittest.TestCase):
    def test_saved_h2_checkpoint_loads_without_unrestricted_pickle(self) -> None:
        from pathlib import Path

        path = Path("results/raw/bc_rl_full_v1/runs/H2_seed42/bc_best.pt")
        if not path.is_file():
            self.skipTest("historical H2 checkpoint is absent")
        payload = load_trusted_checkpoint(path)
        self.assertIn("state_dict", payload)

    def test_discrepancy_keeps_a_feasible_incumbent(self) -> None:
        instance = generate_synthetic(6, 24, generator_version="v2")
        policy = _policy()
        with torch.no_grad():
            greedy = decode(policy, instance, sample=False, local_passes=0, ruin_iterations=0)
            searched = limited_discrepancy(
                policy,
                instance,
                max_decisions=2,
                alternatives=("customer_rank2", "route_rank2"),
                max_solver_executions=80,
            )
        if greedy["feasible"] and searched["feasible"]:
            self.assertLessEqual(searched["objective"], greedy["objective"] + 1e-8)
        self.assertGreaterEqual(searched["search_solver_executions"], searched.get("decode_solver_executions", 0))
        if searched["feasible"]:
            valid, reason = check_solution(instance, searched["plans"])
            self.assertTrue(valid, reason)


if __name__ == "__main__":
    unittest.main()
