"""Windowed open/closed correctness and exact tiny capped subset covers."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import replace
from functools import lru_cache
import json
from math import fsum, inf, isfinite
from pathlib import Path
import random
from time import perf_counter

from experiments.v4_continuous_reference import direct_clock, solve
from experiments.v4_stage1 import ROOT, FOUNDATION, PROTOCOL, new, read, rows, write
from rf_nco.charging import Status
from rf_nco.frontier import FrontierEngine
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node
from rf_nco.v4_data import restore
from rf_nco.validate import TIME_TOL_H, validate_prefix, validate_solution


def metric(rng, n, asymmetric):
    values=[[0 if a==b else rng.randint(2,10) for b in range(n)] for a in range(n)]
    if not asymmetric:
        for a in range(n):
            for b in range(a):
                values[a][b]=values[b][a]
    for j in range(n):
        for a in range(n):
            for b in range(n):
                values[a][b]=min(values[a][b],values[a][j]+values[j][b])
    return tuple(tuple(x/4 for x in row) for row in values)


def fixture(number):
    rng=random.Random(841000000+number)
    if number%4 == 0:
        i=Instance.from_points(f"v4-charging-reference-{number}", (
            Node(Kind.DEPOT,0,0),Node(Kind.CUSTOMER,6,0,20,window_h=(rng.choice((0,.25,.48)),.75)),
            Node(Kind.CUSTOMER,11,0,30,window_h=(0,rng.choice((.70,.76,.81,.90,.96)))),
            Node(Kind.STATION,3,0,curve=Curve((0,6,12),(0,.2,rng.choice((.68,.8,.92))))),
            Node(Kind.STATION,14,0,curve=Curve((0,6,12),(0,.12,.42)))),
            physics=Euclidean(20,1),battery_kwh=12,payload_kg=100,horizon_h=rng.choice((1.95,2.2,2.5)),fleet_limit=2)
        return i, (1,) if number<1000 and (number//4)%2==0 else (1,2)
    station_count=number%3
    horizon=rng.choice((2.75,3.25,3.75,4.5,5.0))
    nodes=[Node(Kind.DEPOT,0,0)]
    for j in range(1,4):
        a=rng.choice((0,.25,.50,1.0,1.25))
        b=min(horizon,a+rng.choice((.75,1.5,2.5,3.5)))
        nodes.append(Node(Kind.CUSTOMER,j,0,rng.choice((10,20,30)),rng.choice((.125,.25)),window_h=(a,b)))
    for index, times in enumerate(((0,.125,.875),(0,.25,.625))[:station_count]):
        nodes.append(Node(Kind.STATION,0,index+1,curve=Curve((0,2,4),times)))
    a=(number//3)%2==0
    i=Instance(f"v4-independent-{number}",tuple(nodes),metric(rng,len(nodes),a),metric(rng,len(nodes),a),4,65,
               horizon,.5,"v4_rational",fleet_limit=2)
    order=tuple(rng.sample(i.customers,1+number%3))
    return i,order


def open_result(engine, order, deadline):
    f=engine.initial_frontier()
    for node in order:
        result=engine.extend(f,node,deadline=deadline)
        if result.status!=Status.FEASIBLE:
            return result.status,None
        f=result.frontier
    return Status.FEASIBLE,f


def correctness(path, section, shard, shards):
    counts=Counter()
    total=128 if section=="open" else 544
    with new(path,"checks.jsonl") as file:
        for index in range(shard,total,shards):
            i,order=fixture(index+(1000 if section=="closed" else 0))
            engine=FrontierEngine(i)
            if section=="open":
                status,frontier=open_result(engine,order,perf_counter()+1)
                thresholds=sorted({0.0,.25,1.0,2.0,3.0,i.battery_kwh} |
                                  {e for piece in frontier.pieces for e in (piece.lo,piece.hi,(piece.lo+piece.hi)/2)}
                                  if frontier else {0.0,.25,1.0,2.0,3.0,i.battery_kwh})
            else:
                result=engine.solve(order,deadline=perf_counter()+1)
                status=result.status
                thresholds=[0.0]
            checks=[]
            for q in thresholds:
                reference=solve(i,order,close=section=="closed",threshold=q,deadline=perf_counter()+1.2)
                if section=="open":
                    value=frontier.minimum_time(q) if frontier else inf
                    actual=frontier.witness(q) if frontier else None
                    if actual is not None:
                        plan,soc=actual
                        checked=validate_prefix(i,plan,order=order)
                        if abs(checked.duration_h-value)>TIME_TOL_H or soc<q-1e-10:
                            raise ValueError(f"Open witness validation failed: {i.name}, {q}")
                else:
                    value=result.duration_h if result.duration_h is not None else inf
                target=reference.duration_h
                if status in (Status.ERROR,Status.TIMEOUT,Status.UNKNOWN) or reference.status==Status.TIMEOUT:
                    outcome="UNRESOLVED"
                elif not isfinite(value) and not isfinite(target) or abs(value-target)<=TIME_TOL_H:
                    outcome="AGREE"
                else:
                    outcome="MISMATCH"
                counts[outcome]+=1
                checks.append(dict(q=q,new_h=value if isfinite(value) else None,reference_h=target if isfinite(target) else None,
                                   actual_status=status.value,reference_status=reference.status.value,outcome=outcome,
                                   cells=reference.cells,walks=reference.walks))
            write(file,dict(id=i.name,order=order,stations=len(i.stations),checks=checks))
    return dict(counts=counts,case_count=len(range(shard,total,shards)))


class Limit(Exception):
    pass


def tiny_optimum(i, deadline, *, fixed=(), pending=None, slots=None):
    """Independent subset-optimal cover with an optional compulsory open prefix."""
    pending=set(i.customers) - set(fixed) if pending is None else set(pending)
    k=i.fleet_limit if slots is None else slots
    ranks={node:1<<index for index,node in enumerate(sorted(pending))}
    partials=({}, {})
    checked=0

    def enumerate_orders(order,mask,load,fixed_route):
        nonlocal checked
        if perf_counter()>=deadline:
            raise Limit
        direct = direct_clock(i,(0,*order,0))
        if direct>i.horizon_h+TIME_TOL_H:
            return
        table=partials[fixed_route]
        if order and direct<table.get(mask,(inf,()))[0]:
            reference=solve(i,order,deadline=deadline)
            if reference.status==Status.TIMEOUT:
                raise Limit
            checked+=1
            if reference.duration_h<table.get(mask,(inf,()))[0]:
                table[mask]=reference.duration_h,order
        for node,bit in ranks.items():
            if mask&bit or load+i.nodes[node].demand_kg>i.payload_kg:
                continue
            enumerate_orders((*order,node),mask|bit,load+i.nodes[node].demand_kg,fixed_route)

    @lru_cache(maxsize=None)
    def cover(remaining, vehicles):
        if not remaining:
            return 0.0,()
        if vehicles<=0:
            return inf,()
        best=(inf,())
        first=remaining & -remaining
        subset=remaining
        while subset:
            item=partials[0].get(subset) if subset&first else None
            if item:
                parent,orders=cover(remaining^subset,vehicles-1)
                cost=item[0]+i.vehicle_cost_h+parent
                if cost<best[0]:
                    best=cost,(item[1],*orders)
            subset=(subset-1)&remaining
        return best

    try:
        enumerate_orders((),0,0.0,False)
        full=(1<<len(pending))-1
        if not fixed:
            best=cover(full,k)
        else:
            enumerate_orders(fixed,0,fsum(i.nodes[j].demand_kg for j in fixed),True)
            options=[]
            for subset,(duration,order) in partials[1].items():
                cost,others=cover(full^subset,k-1)
                options.append((duration+i.vehicle_cost_h+cost,(order,*others)))
            best=min(options,default=(inf,()))
    except Limit:
        return Status.TIMEOUT,None,(),checked
    if best[0]==inf:
        return Status.PROVEN_INFEASIBLE,None,(),checked
    return Status.FEASIBLE,*best,checked


def tiny(path, shard, shards):
    counts=Counter()
    config,foundation=read(PROTOCOL),read(FOUNDATION)
    designs=[r for r in rows(ROOT/"data/v4/tiny/instances.jsonl") if r["status"]=="WITNESSED"]
    designs.extend(r for r in rows(ROOT/"data/v4/unresolved_draws.jsonl") if r["split"]=="tiny")
    with new(path,"optima.jsonl") as file:
        for index,row in enumerate(designs):
            if index%shards!=shard:
                continue
            i=restore(row,config,foundation)
            if index%5==4:
                # Independently selected lower-K siblings exercise complete infeasibility proofs.
                i=replace(i,name=i.name+"-reduced-k",fleet_limit=max(1,i.fleet_limit-1))
            start=perf_counter()
            status,objective,orders,trials=tiny_optimum(i,start+9)
            outcome=status.value
            components=None
            if status==Status.FEASIBLE:
                engine=FrontierEngine(i)
                results=[engine.solve(order,deadline=perf_counter()+2) for order in orders]
                if any(result.status!=Status.FEASIBLE for result in results):
                    outcome="ENGINE_FAILURE"
                else:
                    check=validate_solution(i,tuple(result.stops for result in results))
                    components=dict(travel_h=check.travel_h,service_h=check.service_h,charge_h=check.charge_h,wait_h=check.wait_h,vehicles=len(check.routes))
                    if abs(check.objective_h-objective)>TIME_TOL_H:
                        outcome="OBJECTIVE_MISMATCH"
            counts[outcome]+=1
            write(file,dict(id=i.name,size=len(i.customers),K=i.fleet_limit,independent_status=status.value,
                            status=outcome,objective_h=objective,orders=orders,components=components,independent_orders=trials,wall_s=perf_counter()-start))
            file.flush()
    return dict(counts=counts)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--section",choices=("open","closed","tiny"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    start=perf_counter()
    if args.section=="tiny":
        report=tiny(args.output,args.shard,args.shards)
    else:
        report=correctness(args.output,args.section,args.shard,args.shards)
    report["wall_s"]=perf_counter()-start
    with new(args.output,"summary.json") as file:
        json.dump(report,file,indent=2)
        file.write("\n")
    print(report)


if __name__=="__main__":
    main()
