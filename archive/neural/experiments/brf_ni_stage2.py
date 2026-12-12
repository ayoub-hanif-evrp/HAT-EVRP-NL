"""Randomized, adversarial and independent LP audits of the insertion join."""

from argparse import ArgumentParser
from dataclasses import asdict, replace
from math import isfinite
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.brf_ni_stage1 import configuration
from experiments.v4_continuous_reference import solve as lp_solve
from experiments.v4_stage1 import ROOT, new, read, rows, write
from rf_nco.bidirectional import Bidirectional
from rf_nco.charging import Status
from rf_nco.frontier import FrontierEngine
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node
from rf_nco.validate import validate_route
from rf_nco.v4_data import restore


DESIGN = ROOT/"configs/brf_ni_stage2.json"
RESOLVED = (Status.FEASIBLE, Status.PROVEN_INFEASIBLE)


def candidate_split(routes, customers, rng, count):
    for index in range(count):
        old = tuple(rng.choice(routes))
        if index % 3 == 0 and len(old) > 1:
            removed = rng.randrange(len(old))
            customer = old[removed]
            old = (*old[:removed], *old[removed+1:])
            position = removed if index % 6 == 0 else rng.randrange(len(old)+1)
        else:
            other = [j for j in customers if j not in old]
            if not other:
                continue
            customer = rng.choice(other)
            position = rng.randrange(len(old)+1)
        yield old[:position], customer, old[position:]


def audit(instance, actions, conf, journal, *, lp=False):
    joined = Bidirectional(instance, guard_h=conf["ambiguous_join_guard_h"])
    oracle = FrontierEngine(instance)
    independent = FrontierEngine(instance, cache_capacity=0)
    for prefix,j,suffix in actions:
        order = (*prefix,j,*suffix)
        wall = conf["per_candidate_wall_s"]
        tick = perf_counter()
        reference = oracle.solve(order, deadline=tick+wall)
        forward_s = perf_counter()-tick
        tick = perf_counter()
        decided = joined.compatibility(prefix,j,suffix,deadline=tick+wall)
        join_s = perf_counter()-tick
        tick = perf_counter()
        cold = independent.solve(order, deadline=tick+wall)
        cold_forward_s = perf_counter()-tick
        tick = perf_counter()
        again = joined.compatibility(prefix,j,suffix,deadline=tick+wall)
        warm_join_s = perf_counter()-tick
        tick = perf_counter()
        _, actual, delta = joined.delta_hours(prefix,j,suffix,deadline=tick+wall)
        join_price_s = perf_counter()-tick
        base = oracle.solve((*prefix,*suffix), deadline=perf_counter()+wall) if prefix or suffix else None
        if reference.status == Status.FEASIBLE and actual.status == Status.FEASIBLE:
            validate_route(instance, actual.stops, order=order)
        ref_duration = reference.duration_h if reference.status == Status.FEASIBLE else None
        expected = None
        if ref_duration is not None and (base is None or base.status == Status.FEASIBLE):
            expected = ref_duration-base.duration_h if base else ref_duration+instance.vehicle_cost_h
        certified_mismatch = decided.status in RESOLVED and reference.status in RESOLVED and decided.status != reference.status
        fallback_mismatch = actual.status in RESOLVED and reference.status in RESOLVED and actual.status != reference.status
        error = abs(expected-delta) if expected is not None and delta is not None else None
        record = dict(id=instance.name, prefix=prefix, inserted=j, suffix=suffix, join=asdict(decided),
                      repeated_join=again.status, reference=reference.status, cold_reference=cold.status, price=actual.status,
                      objective_error_h=error, reference_duration_h=ref_duration, delta_h=delta,
                      certified_mismatch=certified_mismatch, fallback_mismatch=fallback_mismatch,
                      join_s=join_s,warm_join_s=warm_join_s,forward_s=forward_s,cold_forward_s=cold_forward_s,
                      join_price_s=join_price_s)
        if lp:
            result = lp_solve(instance, order, deadline=perf_counter()+wall)
            record["lp"] = dict(status=result.status,duration_h=result.duration_h if isfinite(result.duration_h) else None,
                                walks=result.walks,cells=result.cells)
        write(journal,record)
        journal.flush()


def adversarial_cases(count):
    # Rotate deadlines across a slow/fast station transition and exact endpoint cases.
    for index in range(count):
        a, b = ((0, .79), (0, .75), (.751, .79), (0, .73))[index % 4]
        h = (1.65, 1.75, 1.8)[index//4 % 3]
        i = Instance.from_points(f"brf-ni-adversarial-{index}", (
            Node(Kind.DEPOT,0,0),Node(Kind.CUSTOMER,6,0,20,.01,window_h=(0,.74)),
            Node(Kind.CUSTOMER,11,0,30,.02,window_h=(a,b)),
            Node(Kind.STATION,3,0,curve=Curve((0,6,12),(0,.2,.8))),
            Node(Kind.STATION,14,0,curve=Curve((0,6,12),(0,.12,.42)))),
            physics=Euclidean(20,1),battery_kwh=12,payload_kg=80,horizon_h=h,fleet_limit=1)
        if index % 2:
            # Potential shifts retain the directed triangle inequalities and change arc directions.
            p = [0., .005, .018, -.005, .016]
            t = tuple(tuple(x+p[b]-p[a] if b != a else 0. for b,x in enumerate(row)) for a,row in enumerate(i.travel_h))
            e = tuple(tuple(x+2*p[b]-2*p[a] if b != a else 0. for b,x in enumerate(row)) for a,row in enumerate(i.energy_kwh))
            # Collinear arcs are at the triangle boundary, so rebuild via a small positive off-diagonal margin.
            t = tuple(tuple(x+1e-11 if b!=a else x for b,x in enumerate(row)) for a,row in enumerate(t))
            e = tuple(tuple(x+1e-11 if b!=a else x for b,x in enumerate(row)) for a,row in enumerate(e))
            i = replace(i, travel_h=t,energy_kwh=e,euclidean=None)
        yield i, [((1,),2,()),((),1,(2,)),((),2,()),((2,),1,())][index//6 % 4]


def boundary_cases():
    for index, hz in enumerate((1.0, 1.0+2e-7, 1.0+1e-6, 1.0-1e-6)):
        i = Instance.from_points(f"brf-ni-clock-boundary-{index}", (Node(Kind.DEPOT,0,0),
            Node(Kind.CUSTOMER,3,0,1,window_h=(0,.7)), Node(Kind.CUSTOMER,5,0,1,window_h=(0,.7))),
            physics=Euclidean(10,1),battery_kwh=20,payload_kg=5,horizon_h=hz,fleet_limit=1)
        yield i, ((1,),2,())
    for index in range(12):
        i, _ = next(case for at, case in enumerate(adversarial_cases(12)) if at == index)
        shifted = list(i.nodes)
        shifted[1] = replace(shifted[1], window_h=(0.0,.85))
        shifted[2] = replace(shifted[2], window_h=(0.0, .85+index*.02))
        i = replace(i, name=f"brf-ni-feasible-charging-{index}", nodes=tuple(shifted), horizon_h=2.35+index*.035)
        yield i, (((1,),2,()) if index%2 else ((),1,(2,)))


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--root", type=Path, required=True)
    arg.add_argument("--output", type=Path, required=True)
    arg.add_argument("--shard", type=int, default=0)
    arg.add_argument("--shards", type=int, default=1)
    arg.add_argument("--boundary-only", action="store_true")
    args = arg.parse_args()
    conf = read(DESIGN)
    _, protocol, foundation = configuration()
    rng = Random(conf["diagnostic_seed"])
    raw = [r for p in sorted(args.root.glob("compare_[0-9]/outcomes.jsonl")) for r in rows(p) if r["methods"]]
    eligible = [r for r in raw if r["methods"]["v4_classical_search"]["status"] == "FEASIBLE"]
    rng.shuffle(eligible)
    half = conf["audit_cases"]//2
    cohort = [r for r in eligible if r["descriptor"]["primary"]][:half] + [r for r in eligible if not r["descriptor"]["primary"]][:half]
    args.output.mkdir(parents=True, exist_ok=False)
    with new(args.output, "audit.jsonl") as f:
        if args.boundary_only:
            for index, (instance, action) in enumerate(boundary_cases()):
                if index % args.shards == args.shard:
                    audit(instance,(action,),conf,f,lp=True)
            return
        for index, row in enumerate(cohort):
            if index % args.shards != args.shard:
                continue
            i = restore(row["descriptor"],protocol,foundation)
            toy = row["methods"]["v4_classical_search"]["orders"]
            audit(i,candidate_split(toy,i.customers,Random(i.fingerprint()),conf["candidate_orders_per_case"]),conf,f)
        for index, (i, action) in enumerate(adversarial_cases(conf["independent_tiny_cases"])):
            if index % args.shards == args.shard:
                audit(i,(action,),conf,f,lp=True)


if __name__ == "__main__":
    main()
