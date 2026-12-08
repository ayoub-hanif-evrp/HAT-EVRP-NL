"""Bounded search using the same insertion policy for construction and reconstruction."""

from random import Random
from time import perf_counter

from .insertion_policy import construct


def affected(instance, incumbent, rng, fraction, limit):
    count=min(limit,max(2,round(fraction*len(instance.customers))))
    start=rng.choice(instance.customers)
    removed=set(sorted(instance.customers,key=lambda j: (instance.travel_h[start][j],j))[:count])
    return tuple(kept for route in incumbent["orders"] if (kept:=tuple(j for j in route if j not in removed)))


def search(problem, model, mode, *, wall_s, seed, settings):
    started=perf_counter()
    deadline=started+wall_s
    rng=Random(seed)
    explore=(rng,settings["rank_temperature"],settings["rank_exploration"])
    best=None
    fallback=None
    attempts=[]
    first=None
    construction=0
    repair=0
    while perf_counter()<deadline and construction<settings["construction_starts"]:
        if best is not None and repair<settings["reconstruction_trials"]:
            initial=affected(problem.i,best,rng,settings["reconstruction_fraction"],settings["reconstruction_limit"])
            attempt="reconstruction"
            repair+=1
        else:
            initial=()
            attempt="construction"
            construction+=1
        remaining=deadline-perf_counter()
        result=construct(problem,model,mode,wall_s=remaining,initial=initial,
                         exploration=explore if attempts else None)
        attempt_wall=perf_counter()-started
        value=result.get("objective_h")
        improvement=value is not None and (best is None or value < best["objective_h"]-1e-10)
        attempts.append(dict(operation=attempt,status=result["status"],covered=result["covered"],
                             objective_h=value,elapsed_s=attempt_wall,accepted=improvement,effort=result.get("effort",{})))
        if improvement:
            best=result
            if first is None:
                first=attempt_wall
        if fallback is None or result["covered"]>fallback["covered"]:
            fallback=result
    return dict(best or fallback or {"status":"TIMEOUT","covered":0},
                wall_s=perf_counter()-started,first_feasible_s=first,attempts=attempts)
