"""Certify or improve the orders of the historically unresolved 40-customer solution."""

from argparse import ArgumentParser
from collections import Counter
from functools import cache
from pathlib import Path
from random import Random
from time import perf_counter
import json

from experiments.montoya_final import rows
from experiments.montoya_matrix import DATA
from rf_nco.charging import Status
from rf_nco.coordinated_repair import ExactRepair, checked_plan
from rf_nco.data import parse_montoya
from rf_nco.frontier import FrontierEngine
from rf_nco.montoya_pricing import MontoyaPricing
from rf_nco.validate import TIME_TOL_H, Stop, validate_route, validate_solution


class AuditTimeout(Exception):
    pass


def optimize(i, stops, engine, bound, wall):
    start=perf_counter()
    deadline=start+wall
    initial=validate_route(i,stops)
    incumbent=initial.travel_h+initial.charge_h
    best=incumbent
    witness=stops
    customers=initial.customers
    t=i.travel_h
    count=Counter()

    def available(mask):
        return (index for index in range(len(customers)) if mask&(1<<index))

    @cache
    def completion(at, mask):
        if not mask:
            return t[at][0]
        return min(t[at][customers[j]]+completion(customers[j],mask^(1<<j)) for j in available(mask))

    def enumerate_orders(order, at, prefix_hours, pending):
        nonlocal best,witness
        now=perf_counter()
        if now>=deadline:
            raise AuditTimeout
        count['states']+=1
        direct=prefix_hours+completion(at,pending)
        lower=direct+bound.multiplier*max(0.,direct-bound.range-bound.range_slack)
        if lower>=best-TIME_TOL_H:
            count['certified_prunes']+=1
            return
        if not pending:
            count['continuous_prices']+=1
            if bound.lower(order)>=best-TIME_TOL_H:
                return
            result=engine.solve(order,deadline=deadline)
            if result.status==Status.TIMEOUT:
                raise AuditTimeout
            if result.status==Status.ERROR:
                raise ValueError((order,result.reason))
            if result.status==Status.FEASIBLE:
                check=validate_route(i,result.stops,order=order)
                cost=check.travel_h+check.charge_h
                if cost<best-TIME_TOL_H and perf_counter()<deadline:
                    best,witness=cost,result.stops
            return
        options=sorted(available(pending),key=lambda j:t[at][customers[j]]+completion(customers[j],pending^(1<<j)))
        for index in options:
            node=customers[index]
            enumerate_orders((*order,node),node,prefix_hours+t[at][node],pending^(1<<index))

    completed=True
    try:
        enumerate_orders((),0,0.,(1<<len(customers))-1)
    except AuditTimeout:
        completed=False
    return witness,dict(original_order=customers,initial_h=incumbent,best_h=best,completed=completed,
                        wall_s=perf_counter()-start,**count)


def coordinated(i, paths, budget):
    checked=validate_solution(i,paths)
    best=checked_plan(i,[r.customers for r in checked.routes],paths)
    baseline=best.objective_h
    engine=ExactRepair(i,cache_capacity=8192)
    rng=Random(718229)
    near={j:sorted((k for k in i.customers if k!=j),key=i.travel_h[j].__getitem__) for j in i.customers}
    started=perf_counter()
    deadline=started+budget
    attempts=[]
    used=set()
    while perf_counter()<deadline:
        if len(attempts)%2==0:
            first=rng.choice(i.customers)
            second=rng.choice(near[first][:7])
            removed=tuple(sorted({first,second,*rng.sample(near[first][:8],3)}))
        else:
            removed=tuple(sorted(rng.sample(i.customers,4)))
        if removed in used:
            continue
        used.add(removed)
        retained=tuple(tuple(j for j in route if j not in removed) for route in best.orders if route)+((),)
        candidate,exhausted,counts=engine.solve(retained,removed,deadline=min(deadline,perf_counter()+2.),incumbent=best)
        best=candidate
        attempts.append(dict(removed=removed,exhausted=exhausted,solution_duration_h=best.objective_h,**counts))
    return best.paths,dict(initial_h=baseline-sum(n.service_h for n in i.nodes),
                           best_h=validate_solution(i,best.paths).literature_h,attempts=attempts,
                           budget_s=budget,elapsed_s=perf_counter()-started)


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--repair-seconds',type=int)
    args=cli.parse_args()
    name='tc0c40s8cf4'
    record=next(r for r in rows(args.source) if r['id']==name and r['method']=='screen')
    i=parse_montoya(DATA/f'{name}.xml')
    original=record['schedules']
    paths=tuple(tuple(Stop(*s) for s in route) for route in original)
    if args.repair_seconds:
        paths,evidence=coordinated(i,paths,args.repair_seconds)
    else:
        engine,bound=FrontierEngine(i,cache_capacity=8192),MontoyaPricing(i)
        paths,results=zip(*(optimize(i,route,engine,bound,30.) for route in paths),strict=True)
        evidence=dict(routes=results)
    native=validate_solution(i,paths).literature_h
    with args.output.open('x',encoding='utf-8',newline='\n') as stream:
        result=dict(id=name,source_seed=record['seed'],initial_h=record['objective_h'],best_h=native,
                    schedules=[[(s.node,s.charge_kwh) for s in route] for route in paths])
        json.dump(result|evidence,stream,indent=2)
        stream.write('\n')


if __name__=='__main__':
    main()
