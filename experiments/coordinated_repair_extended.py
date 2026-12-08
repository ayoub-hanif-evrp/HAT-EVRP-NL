"""Refine the exact repair audit and bound unrestricted reassignment costs."""

from argparse import ArgumentParser
from math import ceil, inf
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.sparse import coo_array

from experiments.coordinated_repair import BRF, setup, plan_record
from experiments.v4_stage1 import ROOT, new, read, rows, write
from experiments.v4_teacher import solve_teacher
from rf_nco.coordinated_repair import ExactRepair, checked_plan
from rf_nco.frontier import FrontierEngine
from rf_nco.validate import Stop, TIME_TOL_H
from rf_nco.v4_data import restore


def relaxed_bound(i, partial, wall_s):
    customers=tuple(i.customers)
    original={j:r for r,order in enumerate(partial) for j in order}
    solver=FrontierEngine(i)
    K=i.fleet_limit
    involved=tuple((a,b) for a in range(len(customers)) for b in range(a)
                   if min(solver.lower_bound((customers[a],customers[b])),solver.lower_bound((customers[b],customers[a])))
                   >i.horizon_h+TIME_TOL_H)
    indices=[]
    values=[]
    rhs=[]

    def constraint(items,bound):
        indices.extend((len(rhs),col) for col,_ in items)
        values.extend(val for _,val in items)
        rhs.append(bound)

    for col in range(len(customers)):
        constraint([(col*K+r,1.) for r in range(K)],1.)
    for r in range(K):
        constraint([(c*K+r,i.nodes[j].demand_kg) for c,j in enumerate(customers)],i.payload_kg)
        for a,b in involved:
            constraint([(a*K+r,1.),(b*K+r,1.)],1.)
    row,col=np.asarray(indices,dtype=np.int32).T
    matrix=coo_array((values,(row,col)),shape=(len(rhs),len(customers)*K)).tocsc()
    objective=[int(j in original and r!=original[j]) for j in customers for r in range(K)]
    lower=[1.]*len(customers)+[-inf]*(len(rhs)-len(customers))
    result=milp(objective,integrality=np.ones(len(objective)),bounds=Bounds(0.,1.),
                constraints=LinearConstraint(matrix,lower,rhs),options={'time_limit':wall_s})
    dual=getattr(result,'mip_dual_bound',None)
    bound=0 if dual is None or not np.isfinite(dual) else max(0,ceil(dual-1e-6))
    return dict(lower_bound=bound,solver_status=int(result.status),incompatible_pairs=len(involved))


def align(i, partial, teacher, *, retain_order):
    if teacher is None or teacher['status']!='FEASIBLE':
        return None,None
    before=list(map(tuple,partial))
    before.extend([()]*(i.fleet_limit-len(before)))
    original=list(map(tuple,teacher['orders']))
    other=list(original)+[()]*(i.fleet_limit-len(original))
    total=sum(map(len,before))
    weights=np.zeros((len(before),len(other)),int)
    for r,o in enumerate(before):
        for c,p in enumerate(other):
            common=set(o)&set(p)
            compatible=tuple(j for j in o if j in common)==tuple(j for j in p if j in common)
            weights[r,c]=len(common) if compatible or not retain_order else -total-1
    r,c=linear_sum_assignment(weights,maximize=True)
    if any(weights[x,y]<0 for x,y in zip(r,c,strict=True)):
        return None,None
    routes=tuple(other[y] for y in c)
    paths=tuple(tuple(Stop(**s) for s in teacher['routes'][y]) for y in c if other[y])
    value=checked_plan(i,routes,paths)
    return total-int(weights[r,c].sum()),value


def main():
    arg=ArgumentParser(description=__doc__)
    arg.add_argument('--root',type=Path,required=True)
    arg.add_argument('--output',type=Path,required=True)
    arg.add_argument('--shard',type=int,default=0)
    arg.add_argument('--shards',type=int,default=1)
    args=arg.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    conf,brf,protocol,foundation=setup()
    ext=read(ROOT/'configs/coordinated_repair_extended_audit.json')
    base=sorted((r for path in args.root.glob('audit_[0-9]/audit.jsonl') for r in rows(path)),key=lambda r:(r['id'],r['mode']))
    register={r['id']:r for r in rows(BRF/'validation_registry/instances.jsonl') if not r['locked']}
    teachers={r['id']:r for p in BRF.glob('validation_teacher_*/teacher.jsonl') for r in rows(p)}
    with new(args.output,'extended.jsonl') as stream:
        for index,row in enumerate(base):
            if index%args.shards!=args.shard:
                continue
            case=register[row['id']]
            i=restore(case,protocol,foundation)
            partial=row['partial']
            old=teachers.get(i.name)
            if old is None or old['status']!='FEASIBLE':
                old=solve_teacher(i,case,{'teacher':conf['incumbent']})
            free_upper,free_plan=align(i,partial,old,retain_order=False)
            anchored_upper,anchored_plan=align(i,partial,old,retain_order=True)
            free=relaxed_bound(i,partial,ext['assignment_relaxation_seconds'])
            if row['result'] is not None:
                anchored_bound=row['minimum']
                answer=dict(status=row['status'],minimum=anchored_bound,lower_bound=anchored_bound,
                            upper_bound=anchored_bound,layers=[],wall_s=0.,moved=row['moved'])
                exact=None
                anchor_record=row['result']
            else:
                limit=min(ext['maximum_reassigned'],anchored_upper-1) if anchored_upper is not None else ext['maximum_reassigned']
                lower=max(row['lower_bound'],free['lower_bound'])
                answer,exact=ExactRepair(i).ejection_minimum(partial,lower=lower,maximum=limit,wall_s=ext['seconds'][str(row['size'])])
                if exact is None and anchored_upper is not None:
                    answer['upper_bound']=anchored_upper
                    if answer['lower_bound']==anchored_upper:
                        answer.update(status='OPTIMAL_IN_NEIGHBORHOOD',minimum=anchored_upper)
                anchor_record=plan_record(exact or anchored_plan)
            if answer['upper_bound'] is not None and (free_upper is None or answer['upper_bound']<free_upper):
                free_upper,free_plan=answer['upper_bound'],exact
                unrestricted_record=anchor_record
            else:
                unrestricted_record=plan_record(free_plan)
            if free_upper is not None and free['lower_bound']>free_upper:
                raise ValueError('The unrestricted lower bound exceeds its independently verified witness')
            write(stream,dict(id=i.name,size=row['size'],mode=row['mode'],unrestricted=dict(free,upper_bound=free_upper,
                          exact=free_upper==free['lower_bound'],witness=unrestricted_record),
                          anchored=dict(answer,witness=anchor_record)))
            stream.flush()


if __name__=='__main__':
    main()
