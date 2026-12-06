# Correctness report

`python -m unittest discover -s tests -p test_*.py` passed 130 tests before the bake-off. After the route-pool test was added, `RoutePoolTests` and the ownership tests passed (3 tests).

The bake-off checker accepted every route that a method marked feasible. All nine methods are feasible on the same 16 of 20 instances and infeasible on the same 4. Those 4 are the instances in which at least one customer has no feasible dedicated route. The infeasible rows are not counted as neural failures.

`decode` was tested by reusing one route dictionary across two calls. `closed`, `customers`, and `duration` on the caller object stayed unchanged. Two decodes that share an oracle have `decode_solver_executions` summing to the increase in the lifetime counter.
