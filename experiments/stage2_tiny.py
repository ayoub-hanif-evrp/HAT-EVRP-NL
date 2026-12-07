"""Independent permutation and subset-DP global controls for n=3–8."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
import json
from math import fsum, inf, isfinite
from pathlib import Path
from time import perf_counter

from experiments.build_data_v3 import CONFIG, ROOT, emit, open_output, read
from experiments.continuous_reference import solve
from experiments.stage1_audit import records
from experiments.stage2_correctness import append_order
from rf_nco.charging import Status
from rf_nco.generate import Case, materialize
from rf_nco.validate import TIME_TOL_H, validate_solution


class TimeLimit(Exception):
    pass


def optimum(instance, deadline):
    optimum_by_subset = {}
    explored = Counter()
    rank = {node: 1 << index for index, node in enumerate(instance.customers)}

    def expand(order, mask, last, duration, use_kwh, payload):
        if perf_counter() >= deadline:
            raise TimeLimit
        for nxt in instance.customers:
            bit = rank[nxt]
            if bit & mask:
                continue
            load = payload + instance.nodes[nxt].demand_kg
            if load > instance.payload_kg:
                explored["capacity_pruned"] += 1
                continue
            elapsed = duration + instance.travel_h[last][nxt] + instance.nodes[nxt].service_h
            direct_time = elapsed + instance.travel_h[nxt][0]
            if direct_time > instance.horizon_h + TIME_TOL_H:
                explored["horizon_pruned"] += 1
                continue
            energy = use_kwh + instance.energy_kwh[last][nxt]
            extended = (*order, nxt)
            subset = mask | bit
            existing = optimum_by_subset.get(subset, (inf, ()))
            if direct_time < existing[0]:
                if energy + instance.energy_kwh[nxt][0] <= instance.battery_kwh:
                    route_time = direct_time
                    explored["direct_optima"] += 1
                else:
                    reference = solve(instance, extended, close=True, horizon_slack=TIME_TOL_H, deadline=deadline)
                    if not reference.complete:
                        raise TimeLimit
                    explored["walk_searches"] += 1
                    route_time = reference.duration_h
                if route_time < existing[0]:
                    optimum_by_subset[subset] = route_time, extended
            if subset != (1 << len(instance.customers)) - 1:
                expand(extended, subset, nxt, elapsed, energy, load)

    try:
        expand((), 0, 0, 0.0, 0.0, 0.0)
    except TimeLimit:
        return None, (), explored, len(optimum_by_subset)

    @lru_cache(maxsize=None)
    def best_cover(left):
        if not left:
            return 0.0, ()
        first = left & -left
        options = []
        subset = left
        while subset:
            if subset & first and (route := optimum_by_subset.get(subset)) is not None:
                remainder, routes = best_cover(left ^ subset)
                options.append((fsum((route[0], instance.vehicle_cost_h, remainder)), (route[1], *routes)))
            subset = (subset - 1) & left
        return min(options, default=(inf, ()))

    result, orders = best_cover((1 << len(instance.customers))-1)
    return result, orders, explored, len(optimum_by_subset)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--wall-s", type=float, default=10)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = read(CONFIG)
    rows = [r for r in records(ROOT / "data/manifests/synthetic.jsonl") if r["split"] == "tiny"]
    status = Counter()
    with open_output(args.output, "optima.jsonl") as file:
        for row in rows:
            case = Case(row["split"], row["size"], row["regime"], row["case_index"], row["seed"],
                        row["profile_family"], row["locked"])
            if case.locked:
                raise ValueError("Locked descriptor supplied to tiny reference")
            i, _ = materialize(case, row["attempt"], config)
            start = perf_counter()
            value, orders, explored, subsets = optimum(i, start + args.wall_s)
            outcome = "TIMEOUT" if value is None else "OPTIMAL" if isfinite(value) else "INFEASIBLE"
            reconstruction = []
            components = None
            if outcome == "OPTIMAL":
                for order in orders:
                    deadline = perf_counter() + 2
                    engine, prefix = append_order(i, order, deadline)
                    if prefix.status != Status.FEASIBLE:
                        outcome = prefix.status.value
                        break
                    closed = engine.close(prefix.frontier, deadline=deadline)
                    if closed.status != Status.FEASIBLE:
                        outcome = closed.status.value
                        break
                    reconstruction.append(closed.stops)
                else:
                    checked = validate_solution(i, reconstruction)
                    if abs(value - checked.objective_h) > TIME_TOL_H:
                        outcome = "OBJECTIVE_MISMATCH"
                    components = dict(travel_h=checked.travel_h, service_h=checked.service_h,
                                      charge_h=checked.charge_h, objective_h=checked.objective_h,
                                      vehicle_count=len(checked.routes), vehicle_penalty_h=checked.vehicle_cost_h)
            status[outcome] += 1
            emit(file, dict(case=i.name, size=case.size, regime=case.regime, status=outcome, elapsed_s=perf_counter()-start,
                            independent_objective_h=value if value is not None and isfinite(value) else None,
                            orders=orders, component_check=components, feasible_subsets=subsets, explored=explored))
    with open_output(args.output, "summary.json") as file:
        json.dump(dict(status=status, cases=len(rows), wall_per_case_s=args.wall_s), file, indent=2)
        file.write("\n")
    print(dict(status))


if __name__ == "__main__":
    main()
