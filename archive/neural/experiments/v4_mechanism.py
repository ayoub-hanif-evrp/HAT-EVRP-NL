"""Audit all eligible actions on fresh V4 prefixes, with one K-aware continuation."""

from argparse import ArgumentParser
from collections import Counter
import cProfile
from dataclasses import asdict
import json
from pathlib import Path
import random
from statistics import mean, median
from time import perf_counter
import tracemalloc

from experiments.v4_stage1 import ROOT, PROTOCOL, FOUNDATION, _trial, new, read, rows, write
from rf_nco.charging import Status
from rf_nco.classical import Classical
from rf_nco.environment import CLOSE, Environment
from rf_nco.frontier import FrontierEngine
from rf_nco.v4_data import restore
from rf_nco.validate import validate_prefix, validate_solution


def sequence(env, orders):
    state=env.initial()
    out=[]
    for order in orders:
        for j in order:
            next=env.transition(state,j)
            if next.state is None:
                raise ValueError(f"Validated teacher route failed during exact replay: {next.reason}")
            state=next.state
            if state.unserved:
                out.append(state)
        next=env.transition(state,CLOSE)
        if next.state is None:
            raise ValueError(f"Validated teacher route failed at closure: {next.reason}")
        state=next.state
    return out,state


def scalar_points(i,state):
    f=state.frontier
    qmax=max(p.hi for p in f.pieces)
    earliest=f.minimum_time(0),f.witness(0)[1]
    maximum=f.minimum_time(qmax),f.witness(qmax)[1]
    stops=state.closure.stops
    last=next(k for k,stop in enumerate(stops) if stop.node==f.order[-1])
    first=validate_prefix(i,stops[:last+1])
    return (first.duration_h,first.departure_kwh[-1]),earliest,maximum


def randomized_prefixes(env, seed):
    state=env.initial()
    rng=random.Random(seed)
    history=[]
    for _ in range(len(env.i.customers)+state.vehicles_left):
        actions=list(env.actions(state))
        rng.shuffle(actions)
        for action in actions:
            step=env.transition(state,action,eligible=actions,deadline=perf_counter()+.15)
            if step.state is not None:
                state=step.state
                if state.frontier.order and state.unserved:
                    history.append(state)
                break
        else:
            break
    return history


def inspect_state(i,env,state,seed,cap):
    source=state.frontier.order[-1]
    available=env.actions(state)
    scalar,earliest,maximum=scalar_points(i,state)
    node_t=tuple(q for p in state.frontier.pieces for q in (p.lo,p.hi,(p.lo+p.hi)/2))
    witnesses=[(state.frontier.minimum_time(q),state.frontier.witness(q)[1]) for q in sorted(set(node_t))]
    actions=[]
    for action in available:
        exact=env.transition(state,action,eligible=available,deadline=perf_counter()+0.35)
        row=dict(action=action,exact=exact.status.value,continuation="NONE")
        if action!=CLOSE:
            for key,points in (("S",(scalar,)),("E",(earliest,maximum)),("F",witnesses)):
                t=min(_trial(i,source,action,q,clock,True) for clock,q in points)
                row[key+"_arrival_h"]=None if t==float("inf") else t
        if exact.state is not None:
            branch=exact.state
            evaluator=Classical(i)
            candidate=evaluator.solve(wall_s=cap,seed=seed,starts=2,move_evaluations=0,closed=branch.closed,prefix=branch.frontier.order)
            row.update(continuation=candidate.status.value,objective_h=candidate.objective_h,
                       calls=candidate.evaluations,closure_h=branch.closure.duration_h if branch.closure else None)
        actions.append(row)
    nearby=set(sorted((j for j in available if j!=CLOSE),key=lambda j:(i.travel_h[source][j],j))[:3])|{CLOSE}
    labeled=[r for r in actions if r.get("objective_h") is not None]
    shortlist=[r["objective_h"] for r in labeled if r["action"] in nearby]
    best=min((r["objective_h"] for r in labeled),default=None)
    regrets={}
    for method in ("S","E","F"):
        if labeled:
            preferred=min(labeled,key=lambda r:(r[method+"_arrival_h"] if r.get(method+"_arrival_h") is not None else float("inf"),r["action"]))
            regrets[method]=preferred["objective_h"]-best
    return dict(prefix=state.frontier.order,vehicles_left=state.vehicles_left,scalars=(scalar,earliest,maximum),
                frontier_witnesses=len(witnesses),candidate_rows=actions,best_h=best,shortlist_best_h=min(shortlist) if shortlist else None,
                diagnostic_regret_h=regrets)


def audit(args,configs):
    config,foundation=configs
    policy=config["mechanism_audit"]
    counts=Counter()
    with new(args.output,"mechanism.jsonl") as stream:
        for index,row in enumerate(rows(ROOT/"data/v4/mechanism/instances.jsonl")):
            if index%args.shards!=args.shard:
                continue
            if row.get("sha256") is None:
                write(stream,dict(id=row["id"],status="UNRESOLVED_DRAW"));counts["UNRESOLVED_DRAW"]+=1;continue
            i=restore(row,config,foundation)
            teacher=Classical(i).solve(wall_s=policy["teacher_wall_s"],seed=row["seed"],starts=5,move_evaluations=60)
            states=[]
            if teacher.status==Status.FEASIBLE:
                env=Environment(i)
                order=teacher.orders if index%2==0 else teacher.orders[::-1]
                path,_=sequence(env,order)
                sampled=policy["prefixes_per_instance"]
                other=randomized_prefixes(env,row["seed"])
                picks=[("teacher", path[len(path)//4]), ("teacher_late",path[min(len(path)-1,3*len(path)//4)])]
                if other:
                    picks.append(("randomized_feasible_prefix",other[len(other)//2]))
                for k,(source,state) in enumerate(picks[:sampled]):
                    states.append(inspect_state(i,env,state,row["seed"]+k,policy["candidate_wall_s"]) | {"source":source})
            counts[teacher.status.value]+=1
            write(stream,dict(id=row["id"],size=len(i.customers),energy=row["energy"],status=teacher.status.value,states=states))
            stream.flush()
    return dict(counts=counts)


def profile(args,configs):
    config,foundation=configs
    manifest={row["id"]:row for row in rows(ROOT/"data/v4/calibration/instances.jsonl")}
    picked={}
    for p in sorted((ROOT/"results/v4/stage1").glob("calibration_*/runs.jsonl")):
        for record in rows(p):
            if record["cover"] and record["energy"] in ("ordinary","high"):
                picked.setdefault((record["size"],record["energy"]),record)
    records=[]
    with new(args.output,"profile.jsonl") as stream:
        for key,record in sorted(picked.items()):
            i=restore(manifest[record["id"]],config,foundation)
            orders=tuple(tuple(stop["node"] for stop in route if stop["node"] in i.customers) for route in record["routes"])
            env=Environment(i)
            start=perf_counter();path,complete=sequence(env,orders);cold=perf_counter()-start
            start=perf_counter();sequence(env,orders);warm=perf_counter()-start
            prof=cProfile.Profile()
            prof.runcall(sequence,Environment(i),orders)
            relevant={}
            for stat in prof.getstats():
                name=getattr(stat.code,"co_name","")
                if name in ("extend","close","actions","_gap","overlay","_reconstruct"):
                    relevant[name]=dict(calls=stat.callcount,cumulative_s=stat.totaltime,exclusive_s=stat.inlinetime)
            validate_solution(i,complete.closed)
            row=dict(id=i.name,size=key[0],regime=key[1],cold_s=cold,warm_s=warm,states=len(path),counters=env.counters,
                     timeouts=0,functions=relevant)
            if key==(100,"high"):
                tracemalloc.start()
                sequence(Environment(i),orders)
                row["trace_peak_bytes"]=tracemalloc.get_traced_memory()[1]
                tracemalloc.stop()
            records.append(row)
            write(stream,row)
    return dict(rows=len(records),median_cold_s=median(r["cold_s"] for r in records),median_warm_s=median(r["warm_s"] for r in records),
                peak_pieces=max(r["counters"]["peak_pieces"] for r in records))


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--kind",choices=("audit","profile"),required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--shards",type=int,default=1)
    cli.add_argument("--shard",type=int,default=0)
    args=cli.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    run=audit if args.kind=="audit" else profile
    begin=perf_counter()
    report=run(args,(read(PROTOCOL),read(FOUNDATION)))
    report["wall_s"]=perf_counter()-begin
    with new(args.output,"summary.json") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
    print(report)


if __name__=="__main__":
    main()
