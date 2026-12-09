"""Recombine saved feasible routes across the five independent trajectories."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import fsum
from pathlib import Path
from time import perf_counter
import json

from experiments.montoya_final import rows, settings
from experiments.montoya_matrix import DATA, ROOT
from rf_nco.data import parse_montoya
from rf_nco.montoya_assembly import AssemblyWorker, optimization_dependencies
from rf_nco.montoya_pricing import EPS, Route
from rf_nco.montoya_search import MontoyaSearch
from rf_nco.validate import Stop, TIME_TOL_H, validate_route, validate_solution


def run(job):
    name, journal, wall = job
    i=parse_montoya(DATA/f'{name}.xml')
    optimizer=MontoyaSearch(i,56239)
    optimization_dependencies()
    started=perf_counter()
    deadline=started+wall
    optimizer.initialize()
    best=None
    value=None
    visited={}
    for record in sorted(journal,key=lambda r:r['seed']):
        for cut in record['checkpoints']:
            if cut['status']!='FEASIBLE':
                continue
            plan=[]
            for path in cut['schedules']:
                stops=tuple(Stop(*stop) for stop in path)
                if stops not in visited:
                    check=validate_route(i,stops)
                    visited[stops]=Route(check.customers,fsum((check.travel_h,check.charge_h)),stops)
                plan.append(visited[stops])
                optimizer.pool.add(plan[-1])
            if value is None or cut['best_h']<value:
                native=validate_solution(i,[r.stops for r in plan]).literature_h
                if abs(native-cut['best_h'])>TIME_TOL_H:
                    raise ValueError('Portfolio source validation changed the objective')
                best,value=tuple(plan),native
    if best is None:
        raise ValueError('Portfolio requires a validated incumbent')
    initial=value
    initial_columns=len(optimizer.pool.columns)
    milestones=[]

    def accept(plan):
        nonlocal best,value
        if plan is not None and fsum(r.cost for r in plan)<value-EPS:
            actual=validate_solution(i,[r.stops for r in plan]).literature_h
            now=perf_counter()
            if now<deadline and actual<value-EPS:
                best,value=plan,actual
                milestones.append((now-started,value))

    worker=AssemblyWorker()
    iteration=0
    try:
        while perf_counter()<deadline-.025:
            portion=optimizer.region(best) if len(i.customers)>=80 and iteration%3 else None
            candidate=optimizer.pool.assemble(best,min(deadline,perf_counter()+2.),6000,worker,region=portion)
            accept(candidate)
            base=candidate if candidate is not None else best
            plan=optimizer.improve(base,min(deadline,perf_counter()+.6),2)
            accept(plan)
            iteration+=1
    finally:
        worker.close()
    return dict(id=name,size=len(i.customers),seeds=len(journal),budget_s=wall,wall_s=perf_counter()-started,
                initial_h=initial,best_h=value,initial_columns=initial_columns,columns=len(optimizer.pool.columns),
                milestones=milestones,assembly_attempts=iteration,assembly_timeouts=worker.timeouts,
                schedules=[[(s.node,s.charge_kwh) for s in r.stops] for r in best])


def main(args):
    design=settings()
    spec=json.loads((ROOT/'configs/montoya_portfolio.json').read_text(encoding='utf-8'))
    registry=rows(ROOT/design['registry'])
    accepted={r['id'] for r in registry if r['size'] in spec['population']['sizes'] or r['id'] in spec['population']['extra_ids']}
    group=defaultdict(list)
    for row in rows(args.confirmation):
        if row['id'] in accepted and 'error' not in row:
            group[row['id']].append(row)
    if set(group)!=accepted or any({r['seed'] for r in values}!=set(design['confirmation_seeds']) or
                                    len(values)!=spec['frozen_confirmation_seeds'] for values in group.values()):
        raise ValueError('Portfolio requires all five primary trajectories for the entire population')
    jobs=[(name,values,spec['additional_seconds_per_instance']) for name,values in sorted(group.items())]
    with args.output.open('x',encoding='utf-8',newline='\n') as journal, ProcessPoolExecutor(args.workers) as pool:
        futures={pool.submit(run,job):job for job in jobs}
        for future in as_completed(futures):
            row=future.result()
            journal.write(json.dumps(row,separators=(',',':'))+'\n')
            journal.flush()


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--confirmation',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=16)
    main(parser.parse_args())
