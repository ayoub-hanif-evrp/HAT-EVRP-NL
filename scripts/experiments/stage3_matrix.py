"""Execute the frozen paired development matrix, including cold model loading."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
import random
from time import perf_counter, process_time
from zipfile import BadZipFile

from charging import decompose_solution
from evrp_v2.ranked_search import new_search
from evrp_v2.ranking_model import Ranker
from scripts.experiments.run_stage2 import append, write_record
from scripts.experiments.stage3_data import ROOT, b5_method, development_cases, manifest, read, rows, setup, sha


def budget_cell(case):
    return "high80" if case.size == 80 and case.regime == "high" else str(case.size)


def plan_case(case, settings, correction):
    cell = budget_cell(case)
    canonical = settings["model_seeds"][0]
    if correction:
        methods = [(name, None) for name in settings["corrective_methods"]]
    else:
        methods = [(name, None) for name in [*settings["classical_methods"], "B6"]]
        methods.extend((name, seed) for name in ("L1", "L2")
                       for seed in settings["model_seeds"] if cell == "high80" or seed == canonical)
        methods.extend((name, canonical) for name in settings["ablations"])
    replicates = settings["primary_timing_replicate"] if cell == "high80" else [0]
    for replicate in replicates:
        for budget in ("wall", "executions"):
            shuffled = methods.copy()
            random.Random(case.seed + replicate + 2 * (budget == "executions")).shuffle(shuffled)
            for method, model_seed in shuffled:
                yield (case.key, budget, replicate, method, model_seed)


def checkpoint(method, seed):
    if method in ("B6", "B6_adapt"):
        return "B6_deterministic.npz"
    if method in ("L1", "L2", "L1_no_bounds"):
        return f"L1_{seed}.npz"
    if method == "L1_geometry":
        return f"L1_geometry_{seed}.npz"
    return None


def peak_process_mib():
    # This is the cumulative process high-water mark, not isolated per method.
    import os
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemory(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (field, ctypes.c_size_t) for field in ("peak", "current", "peak_pool_paged",
                        "pool_paged", "peak_pool_nonpaged", "pool_nonpaged", "pagefile", "peak_pagefile")]

        kernel = ctypes.WinDLL("kernel32")
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        memory = ProcessMemory()
        memory.cb = ctypes.sizeof(memory)
        proc = kernel.GetCurrentProcess()
        query = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        query.argtypes = [wintypes.HANDLE, ctypes.POINTER(ProcessMemory), wintypes.DWORD]
        return memory.peak / (1024 ** 2) if query(proc, ctypes.byref(memory), memory.cb) else None
    import resource
    import sys
    scale = 1024 ** 2 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def run_cell(instance, plan, case, settings, protocol, selected, model_dir, models):
    _, budget, replicate, method, model_seed = plan
    cell = budget_cell(case)
    independent_seed = case.seed + settings["search_seed_offset"] + replicate
    nominal = settings["wall_s"][cell]
    wall = nominal if budget == "wall" else nominal * settings["execution_wall_guard_multiplier"]
    cap = None if budget == "wall" else settings["execution_caps"][cell]
    name = checkpoint(method, model_seed)
    started, cpu = perf_counter(), process_time()
    model, load_error, load_s = None, "", 0.0
    if name is not None:
        load_start = perf_counter()
        try:
            model = Ranker.load(model_dir / name)
        except (KeyError, OSError, ValueError, ArithmeticError, BadZipFile) as error:
            load_error = str(error)
        load_s = perf_counter() - load_start
    elapsed = perf_counter() - started
    engine = new_search(instance, method, settings, selected, model=model, load_error=load_error,
                       seed=independent_seed, policy=protocol["pilot"],
                       wall_limit=max(0, wall - elapsed), execution_limit=cap)
    state = engine.run()
    wall_s = perf_counter() - started
    known = state is not None and engine.status == "FEASIBLE"
    trace = [dict(point, wall_s=point["wall_s"] + engine.started - started) for point in engine.trace]
    totals = engine.times.copy()
    oracle = engine.oracle
    totals.update({k: oracle.times_s[k] for k in ("solver", "cache", "fast_path")})
    totals["validation"] += oracle.times_s["validation"]
    totals["oracle_other"] = oracle.times_s["request"] - fsum(
        oracle.times_s[k] for k in ("solver", "cache", "fast_path", "validation"))
    totals["model_load"] = load_s
    totals["search_other"] = wall_s - fsum(totals.values())
    initial = engine.start_state.objective_h if engine.start_state else None
    decomposition = decompose_solution(instance, list(state.plans)) if known else {}
    if known and not decomposition["identity_ok"]:
        raise ValueError(f"Independent objective identity failed: {case.key}, {method}")
    return dict(status=engine.status, reason=engine.reason, full_h=state.objective_h if known else None,
                validated=known, initial_h=initial, routes=state.routes if known else None,
                seed=independent_seed, model_sha256=models.get(name), model_checkpoint=name,
                model_error=getattr(engine, "model_error", ""), wall_s=wall_s,
                cpu_s=process_time() - cpu, deadline_s=wall, execution_cap=cap,
                deadline_overshoot_s=max(0.0, wall_s - wall), process_peak_mib=peak_process_mib(),
                trace=trace, counters=dict(engine.counters), times=dict(totals),
                objective_components=decomposition, outcomes=dict(oracle.status_counts), **oracle.stats())


def run_matrix(output, target_dir, model_dir, correction):
    settings, protocol = setup()
    output.mkdir(parents=True, exist_ok=True)
    target_path = target_dir / "targets.json"
    target = read(target_path)
    if (target["unavailable"] or target["planned"] != target["observed"]
            or target["sha256"] != sha(target_dir / "target_runs.jsonl")):
        raise ValueError("Independent target set is incomplete or changed")
    all_instances = list(development_cases(settings, protocol, "validation"))
    planned = [key for case, _, _ in all_instances for key in plan_case(case, settings, correction)]
    if len(planned) != len(set(planned)):
        raise ValueError("Duplicate planned comparison cell")
    source_files = [Path(__file__), *(ROOT / "evrp_v2").glob("rank*.py")]
    details = manifest(settings, "validation", source_files)
    models = {row["checkpoint"]: row["sha256"] for row in rows(model_dir / "training.jsonl")
              if row["status"] == "OK"}
    for key in planned:
        model_name = checkpoint(*key[-2:])
        if model_name and models.get(model_name) != sha(model_dir / model_name):
            raise ValueError(f"Checkpoint verification failed: {model_name}")
    details.update(targets_sha256=sha(target_path), models=models, planned=planned,
                   selected_b5=b5_method(settings), correction=correction)
    journal = output / "runs.jsonl"
    summary = output / "matrix_summary.json"
    if journal.exists():
        if read(output / "manifest.json") != json.loads(json.dumps(details)):
            raise ValueError("Existing matrix has a different plan or sources")
        existing = {tuple(row["key"]): row["status"] for row in rows(journal)}
    else:
        write_record(output / "manifest.json", details)
        existing = {}
    started = perf_counter()
    counts = Counter(existing.values())
    with journal.open("a", encoding="utf-8") as handle:
        for case, instance, info in all_instances:
            for key in plan_case(case, settings, correction):
                if key in existing:
                    continue
                identity = dict(key=key, instance_id=case.key, instance_sha256=info["instance_sha256"],
                                size=case.size, regime=case.regime, target_h=target["targets"][case.key],
                                run_id=sha256(json.dumps([details["code"], key]).encode()).hexdigest())
                if perf_counter() - started >= settings["limits"]["matrix_wall_s"]:
                    result = dict(status="NOT_RUN", reason="global matrix wall cap", validated=False)
                else:
                    result = run_cell(instance, key, case, settings, protocol, details["selected_b5"],
                                      model_dir, models)
                append(handle, dict(**identity, **result))
                counts[result["status"]] += 1
    write_record(summary, dict(planned=len(planned), observed=sum(counts.values()), counts=counts,
                             wall_s=perf_counter() - started, sha256=sha(journal)))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--models", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--correction", action="store_true")
    args = parser.parse_args()
    run_matrix(args.output, args.targets, args.models, args.correction)
