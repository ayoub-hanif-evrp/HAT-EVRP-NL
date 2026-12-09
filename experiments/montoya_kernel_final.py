"""Held-order comparisons of stock and prepared pricing and gap screening."""

from argparse import ArgumentParser
from collections import defaultdict
from math import inf, isfinite
from pathlib import Path
from time import perf_counter
import json

from experiments.montoya_matrix import DATA
from rf_nco.charging import FixedOrderReference
from rf_nco.data import parse_montoya
from rf_nco.montoya_pricing import MontoyaPricing
from rf_nco.validate import TIME_TOL_H


def quadratic(order, pricing):
    route=(0,*order,0)
    prefix=[0.]
    for a,b in zip(route,route[1:]):
        prefix.append(prefix[-1]+pricing.matrix[a][b])
    reach=pricing.range+pricing.range_slack
    best=inf
    previous=[]
    for j,(a,b) in enumerate(zip(route,route[1:])):
        first=prefix[j]+pricing.access[a]
        possible=[value for available,value in previous if available>=first-reach]
        value=min([0. if first<=reach else inf,*possible])+pricing.detour[a][b]
        if prefix[-1]-prefix[j+1]+pricing.access[b]<=reach:
            best=min(best,value)
        if value<best:
            previous.append((prefix[j+1]-pricing.access[b],value))
    return best


def measure(function, *args):
    start=perf_counter()
    value=function(*args)
    return value,perf_counter()-start


def audit(source, output):
    assigned=defaultdict(list)
    for line in source.read_text(encoding='utf-8').splitlines():
        row=json.loads(line)
        assigned[row['id']].append(row)
    with output.open('x',encoding='utf-8',newline='\n') as report:
        for name,group in sorted(assigned.items()):
            i=parse_montoya(DATA/f'{name}.xml')
            stock=FixedOrderReference(i)
            prepared=FixedOrderReference(i,prepared=True)
            gap=MontoyaPricing(i,endpoint_access=False)
            enhanced=MontoyaPricing(i)
            gap.prepare_gaps()
            enhanced.prepare_gaps()
            for number,row in enumerate(group):
                order=tuple(row['order'])
                if number%2==0:
                    before,old_s=measure(stock.solve,order)
                    after,new_s=measure(prepared.solve,order)
                else:
                    after,new_s=measure(prepared.solve,order)
                    before,old_s=measure(stock.solve,order)
                if before.status!=after.status or (before.duration_h is not None and
                        abs(before.duration_h-after.duration_h)>TIME_TOL_H):
                    raise ValueError((name,order,'Prepared graph altered pricing result'))
                base,base_s=measure(quadratic,order,gap)
                recurrence,gap_s=measure(gap.station_gaps,order)
                bound,bound_s=measure(enhanced.lower,order)
                legacy=gap.lower(order)
                if base!=recurrence and abs(base-recurrence)>TIME_TOL_H:
                    raise ValueError((name,order,'Deque recurrence changed the relaxed shortest path'))
                if bound<legacy-TIME_TOL_H or (row['continuous_h'] is not None and bound>row['continuous_h']+TIME_TOL_H):
                    raise ValueError((name,order,'Strengthened bound violates a known certificate'))
                data=dict(id=name,size=len(i.customers),order=order,status=before.status,exact_duration_h=before.duration_h,
                          stock_s=old_s,prepared_s=new_s,quadratic_s=base_s,deque_s=gap_s,endpoint_s=bound_s,
                          old_bound_h=legacy if isfinite(legacy) else None,new_bound_h=bound if isfinite(bound) else None,
                          continuous_h=row['continuous_h'])
                report.write(json.dumps(data,separators=(',',':'),allow_nan=False)+'\n')
                report.flush()


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    audit(args.source,args.output)
