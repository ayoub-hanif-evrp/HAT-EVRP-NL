"""Compare certified bounds and nonlinear route pricing on frozen development orders."""

from argparse import ArgumentParser
from collections import Counter
import json
from math import fsum, isfinite
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.montoya_matrix import DATA
from experiments.montoya_report import read
from rf_nco.charging import Status
from rf_nco.data import parse_montoya
from rf_nco.frontier import FrontierEngine
from rf_nco.montoya_pricing import MontoyaPricing
from rf_nco.validate import Stop, TIME_TOL_H, validate_solution


def perturb(order, i, rng):
    if len(order)>2:
        left,right=sorted(rng.sample(range(len(order)),2))
        yield (*order[:left],*reversed(order[left:right+1]),*order[right+1:])
    pending=sorted(set(i.customers)-set(order))
    if pending:
        anchor=rng.choice(order)
        candidates=sorted(pending,key=i.travel_h[anchor].__getitem__)[:6]
        j=rng.choice(candidates)
        at=rng.randrange(len(order)+1)
        yield (*order[:at],j,*order[at:])


def audit(args):
    settings={r['id']:r for r in read(args.registry) if r['split']=='development'}
    solutions={}
    for value in read(args.development):
        if value.get('method')!='screen' or value['seed']!=104729 or 'error' in value:
            continue
        if value['id'] not in settings:
            raise ValueError('Pricing audit must remain on development instances')
        available=[r for r in value['checkpoints'] if r['status']=='FEASIBLE']
        if available:
            solutions[value['id']]=available[-1]['schedules']
    if len(solutions)!=len(settings):
        raise ValueError('Expected all frozen development IDs in the profiling source')
    rng=Random(80290)
    stats=Counter()
    with args.output.open('x',encoding='utf-8',newline='\n') as stream:
        for name, schedules in sorted(solutions.items()):
            i=parse_montoya(DATA/f'{name}.xml')
            check=validate_solution(i,[[Stop(*s) for s in route] for route in schedules])
            orders=[r.customers for r in check.routes]
            oracle=FrontierEngine(i,cache_capacity=2048)
            fast=MontoyaPricing(i)
            relaxed=MontoyaPricing(i,resource=False)
            fast.prepare_gaps()
            sample=[]
            rng.shuffle(orders)
            for order in orders[:5]:
                sample.extend((order,order[::-1],*perturb(order,i,rng)))
            for order in dict.fromkeys(sample):
                start=perf_counter()
                base=relaxed.lower(order)
                baseline_time=perf_counter()-start
                start=perf_counter()
                bound=fast.lower(order)
                screen_time=perf_counter()-start
                start=perf_counter()
                upper=fast.constructive(order)
                construct_time=perf_counter()-start
                start=perf_counter()
                value=fast.price(order,start+3.)
                kernel_time=perf_counter()-start
                start=perf_counter()
                cert=oracle.solve(order,deadline=start+3.)
                continuous_time=perf_counter()-start
                objective=None
                if cert.status==Status.FEASIBLE:
                    objective=cert.duration_h-fsum(i.nodes[j].service_h for j in order)
                    if bound+2e-7<base or bound>objective+2e-7:
                        raise ValueError((name,order,'Inconsistent resource bounds'))
                elif value is not None and cert.status==Status.PROVEN_INFEASIBLE:
                    raise ValueError((name,order,'Validated route rejected by independent continuous oracle'))
                record=dict(id=name,order=order,linear_bound_h=base if isfinite(base) else None,
                            gap_bound_h=bound if isfinite(bound) else None,
                            constructive_h=upper.cost if upper else None,priced_h=value.cost if value else None,
                            continuous_status=cert.status,continuous_h=objective,
                            linear_s=baseline_time,bound_s=screen_time,construct_s=construct_time,
                            kernel_s=kernel_time,continuous_s=continuous_time)
                stats[cert.status]+=1
                stream.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
                stream.flush()
    print(json.dumps(stats))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--registry',type=Path,required=True)
    parser.add_argument('--development',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    audit(parser.parse_args())
