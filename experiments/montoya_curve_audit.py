"""Check nonlinear charging and bidirectional pricing on the same development orders."""

from argparse import ArgumentParser
from dataclasses import replace
from math import fsum
from pathlib import Path
from time import perf_counter
import json

from experiments.montoya_matrix import DATA
from experiments.montoya_report import read
from rf_nco.bidirectional import Bidirectional
from rf_nco.charging import Status
from rf_nco.data import parse_montoya
from rf_nco.frontier import FrontierEngine
from rf_nco.instance import Curve
from rf_nco.validate import InvalidPlan, TIME_TOL_H, validate_route


def linearized(instance):
    nodes=list(instance.nodes)
    for s in instance.stations:
        node=nodes[s]
        curve=node.curve
        first=curve.cumulative_h[1]/curve.energy_kwh[1]
        nodes[s]=replace(node,curve=Curve((0,instance.battery_kwh),(0,first*instance.battery_kwh)))
    return replace(instance,nodes=tuple(nodes))


def audit(args):
    instances={}
    checked_by_size={}
    with args.output.open('x',encoding='utf-8',newline='\n') as stream:
        for row in read(args.pricing):
            if row['id'] not in instances:
                i=parse_montoya(DATA/f'{row["id"]}.xml')
                instances[row['id']]=i,FrontierEngine(linearized(i),cache_capacity=1024),Bidirectional(i)
            instance,linear,join=instances[row['id']]
            order=tuple(row['order'])
            start=perf_counter()
            chosen=linear.solve(order,deadline=start+2.)
            linear_s=perf_counter()-start
            actual=ideal=None
            if chosen.status==Status.FEASIBLE:
                ideal=chosen.duration_h-fsum(instance.nodes[j].service_h for j in order)
                try:
                    check=validate_route(instance,chosen.stops,order=order)
                except InvalidPlan:
                    pass
                else:
                    actual=fsum((check.travel_h,check.charge_h))
                if row['continuous_h'] is not None and ideal>row['continuous_h']+TIME_TOL_H:
                    raise ValueError((instance.name,order,'Linearized recharge exceeds a nonlinear upper bound'))
            comparison=None
            size=len(instance.customers)
            performed=checked_by_size.setdefault(size,0)
            if len(order)>2 and performed<12:
                checked_by_size[size]+=1
                mid=len(order)//2
                start=perf_counter()
                result=join.compatibility(order[:mid],order[mid],order[mid+1:],deadline=start+2.)
                join_s=perf_counter()-start
                comparable=(row['continuous_status'] in (Status.FEASIBLE,Status.PROVEN_INFEASIBLE) and
                            result.status in (Status.FEASIBLE,Status.PROVEN_INFEASIBLE))
                if comparable and row['continuous_status']!=result.status:
                    raise ValueError((instance.name,order,'Continuous forward and backward feasibility disagree'))
                comparison=dict(join_s=join_s,status=result.status,comparable=comparable)
            obj=dict(id=instance.name,order=order,linear_status=chosen.status,linear_s=linear_s,
                     linear_objective_h=ideal,linear_plan_at_true_curves_h=actual,
                     nonlinear_status=row['continuous_status'],nonlinear_objective_h=row['continuous_h'],join=comparison)
            stream.write(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')
            stream.flush()


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--pricing',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    audit(parser.parse_args())
