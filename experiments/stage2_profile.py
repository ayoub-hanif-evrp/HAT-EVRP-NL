"""Profile matched next-customer trials on Stage 1 development inputs."""

from argparse import ArgumentParser
from collections import Counter
import cProfile
import json
from pathlib import Path
from statistics import median, quantiles
from time import perf_counter
import tracemalloc

from experiments.build_data_v3 import CONFIG, ROOT, emit, open_output, read
from experiments.stage1_audit import records
from rf_nco.charging import FixedOrderReference, Status
from rf_nco.frontier import FrontierEngine
from rf_nco.generate import Case, materialize, singleton
from rf_nco.validate import validate_solution


def input_instance(row, config):
    case = Case(row["split"], row["size"], row["regime"], row["case_index"], row["seed"],
                row["profile_family"], row["locked"])
    if case.locked:
        raise ValueError("Stage 2 cannot evaluate a locked instance")
    instance, _ = materialize(case, row["attempt"], config)
    if instance.fingerprint() != row["instance_sha256"]:
        raise ValueError("Frozen input hash changed")
    return instance


def candidate_ids(instance, current, unserved, size=3):
    return sorted(unserved, key=lambda node: (instance.travel_h[current][node], node))[:size]


def trial_engine(i, deadline, *, compare_legacy):
    engine = FrontierEngine(i)
    reference = FixedOrderReference(i) if compare_legacy else None
    closed_routes = []
    unserved = set(i.customers)
    frontier = engine.initial_frontier()
    best_closed = None
    trials = []
    warm_hits = 0
    timed_out = False
    while unserved and perf_counter() < deadline:
        endpoint = frontier.order[-1] if frontier.order else 0
        options = []
        for candidate in candidate_ids(i, endpoint, unserved):
            start = perf_counter()
            result = engine.extend(frontier, candidate, deadline=deadline)
            end = perf_counter()
            if result.status == Status.FEASIBLE:
                plan = engine.close(result.frontier, deadline=deadline)
                if plan.status == Status.FEASIBLE:
                    options.append((plan.duration_h, candidate, result.frontier, plan))
            else:
                plan = None
            stop = perf_counter()
            probe = dict(prefix=frontier.order, customer=candidate, extend_s=end-start, close_s=stop-end,
                         outcome=(plan.status if plan else result.status).value, peak_pieces=result.counters.peak_pieces,
                         relaxations=result.counters.relaxations, station_updates=result.counters.station_updates)
            if compare_legacy:
                old_start = perf_counter()
                old = reference.solve((*frontier.order, candidate), deadline=old_start+0.5)
                probe.update(legacy_s=perf_counter()-old_start, legacy_status=old.status.value)
                warm = engine.extend(frontier, candidate, deadline=deadline)
                warm_hits += warm.counters.cache_hit
            trials.append(probe)
        if options:
            _, chosen, frontier, best_closed = min(options, key=lambda choice: choice[:2])
            unserved.remove(chosen)
        elif frontier.order:
            closed_routes.append(best_closed.stops)
            frontier, best_closed = engine.initial_frontier(), None
        else:
            chosen = min(unserved)
            closed_routes.append(singleton(i, chosen))
            unserved.remove(chosen)
    if best_closed is not None:
        closed_routes.append(best_closed.stops)
    if unserved:
        timed_out = True
        closed_routes.extend(singleton(i, node) for node in sorted(unserved))
    check = validate_solution(i, closed_routes)
    return dict(trials=trials, fallback_after_deadline=len(unserved), timed_out=timed_out, warm_cache_hits=warm_hits,
                objective_h=check.objective_h, vehicles=len(check.routes))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    config = read(CONFIG)
    audit = []
    with open_output(args.output, "matched_trials.jsonl") as file:
        for row in records(ROOT / "data/manifests/synthetic.jsonl"):
            if row["split"] != "development" or row["case_index"] >= 2:
                continue
            i = input_instance(row, config)
            start = perf_counter()
            result = trial_engine(i, start+30, compare_legacy=True)
            elapsed = perf_counter()-start
            old_wall = sum(p["legacy_s"] for p in result["trials"])
            audit.append((row["size"], row["regime"], elapsed-old_wall, result))
            emit(file, dict(case=i.name, size=row["size"], regime=row["regime"], elapsed_s=elapsed,
                            approximate_frontier_wall_s=elapsed-old_wall, **result))
    profile_input = next(row for row in records(ROOT / "data/manifests/synthetic.jsonl")
                         if row["split"] == "development" and row["size"] == 80 and row["regime"] == "high")
    i = input_instance(profile_input, config)
    profiler = cProfile.Profile()
    time0 = perf_counter()
    profiler.runcall(trial_engine, i, time0+30, compare_legacy=False)
    start = perf_counter()
    tracemalloc.start()
    mem_result = trial_engine(i, start+30, compare_legacy=False)
    live, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    functions = sorted(profiler.getstats(), key=lambda entry: entry.totaltime, reverse=True)
    hot = [dict(function=(entry.code if isinstance(entry.code, str) else entry.code.co_name),
                calls=entry.callcount, cumulative_s=entry.totaltime, exclusive_s=entry.inlinetime)
           for entry in functions[:24]]
    large = [runtime for size, _, runtime, _ in audit if size == 80]
    trials = [trial for *_, result in audit for trial in result["trials"]]
    times = [row["extend_s"] + row["close_s"] for row in trials]
    summary = dict(instances=len(audit), trial_count=len(trials), trial_outcomes=Counter(row["outcome"] for row in trials),
                   median_trial_s=median(times), p95_trial_s=quantiles(times, n=20, method="inclusive")[-1],
                   n80_construction_median_s=median(large), n80_construction_p95_s=quantiles(large, n=20, method="inclusive")[-1],
                   max_pieces=max(t["peak_pieces"] for t in trials), memory_profile_instance=i.name,
                   untraced_live_bytes=live, traced_peak_bytes=peak, memory_trial_timed_out=mem_result["timed_out"],
                   memory_elapsed_s=perf_counter()-start, timing_scope="Candidate trials include open-state validation and closing. Matched legacy timing is charged separately. Construction time subtracts legacy calls and still includes warm-cache probes.",
                   functions=hot)
    with open_output(args.output, "summary.json") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    print(json.dumps({key: value for key, value in summary.items() if key != "functions"}, indent=2))


if __name__ == "__main__":
    main()
