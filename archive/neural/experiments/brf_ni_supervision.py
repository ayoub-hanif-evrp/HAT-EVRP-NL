"""Price insertion supervision using independently checked complete reconstructions."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from experiments.brf_ni_training_data import setup
from experiments.v4_stage1 import new, rows, write
from rf_nco.charging import Status
from rf_nco.insertion_policy import InsertionProblem
from rf_nco.v4_data import restore
from rf_nco.validate import validate_solution


FIELDS=("static","kind","action","dense","front","fm","back","bm","scalar","target","proven")


def archive_state(path,problem,plans,menu,target,proven):
    values=(problem.features.static,problem.features.kind,*problem.observations(plans,menu,"all"),target,proven)
    np.savez_compressed(path,**dict(zip(FIELDS,values,strict=True)))


def route_plan(problem, order):
    result=problem.evaluator.engine.solve(order)
    if result.status==Status.ERROR:
        raise ValueError((problem.i.name,order,result.reason))
    return result


def completion(problem,original,mapping,move):
    j,r,k=move.key
    orders=[tuple(c for c in route if c!=j) for route in original]
    if r<len(mapping):
        target=mapping[r]
        path=orders[target]
        at=path.index(move.gap.right) if move.gap.right else len(path)
        orders[target]=(*path[:at],j,*path[at:])
    else:
        empty=set(range(len(original)))-set(mapping)
        if empty:
            target=min(empty,key=lambda n:(j not in original[n],n))
            orders[target]=(j,*orders[target])
        elif len(original)<problem.evaluator.slots:
            orders.append((j,))
        else:
            return None
    results=[route_plan(problem,order) for order in orders if order]
    if not all(r.status==Status.FEASIBLE for r in results):
        return None
    return validate_solution(problem.i,[r.stops for r in results]).objective_h


def targets(values,proven,temperature):
    weights=np.zeros(len(values),np.float32)
    finite=np.isfinite(values)
    if finite.any():
        lv=np.asarray(values)[finite]
        weights[finite]=np.exp(-(lv-lv.min())/temperature)
        weights /= weights.sum()
    return weights,np.asarray(proven,bool)


def teach_one(row,reference,config,protocol,foundation,directory,journal):
    instance=restore(row,protocol,foundation)
    problem=InsertionProblem(instance,config)
    rng=Random(row["seed"]+13807)
    original=tuple(tuple(r) for r in reference["orders"])
    n=len(instance.customers)
    action_config=config["actions"]
    training=config["continuation"]
    timings=perf_counter()
    for index,fraction in enumerate(training["removed_fractions"]):
        amount=max(2,round(fraction*n))
        if index%2:
            first=rng.choice(instance.customers)
            removed=set(sorted(instance.customers,key=lambda j:instance.travel_h[first][j]+rng.random()*.45)[:amount])
        else:
            removed=set(rng.sample(instance.customers,amount))
        filtered=[tuple(j for j in order if j not in removed) for order in original]
        mapping=[k for k,r in enumerate(filtered) if r]
        rng.shuffle(mapping)
        plans=problem.evaluator.seed([filtered[k] for k in mapping],float("inf"))
        menu=problem.menu(plans,removed,size=action_config["training_menu"])
        if not menu:
            write(journal,dict(id=instance.name,index=index,status="EMPTY_MENU",removed=sorted(removed)))
            continue
        desired=[]
        for k,move in enumerate(menu):
            if move.gap.route<len(plans):
                old=original[mapping[move.gap.route]]
                j,l,r=move.customer,move.gap.left,move.gap.right
                if j in old and (not l or old.index(l)<old.index(j)) and (not r or old.index(j)<old.index(r)):
                    desired.append(k)
        picked=sorted(set(desired[:5])|set(range(min(5,len(menu)))))
        rest=[j for j in range(len(menu)) if j not in picked]
        picked.extend(rng.sample(rest,min(len(rest),max(0,training["max_labeled_alternatives"]-len(picked)))))
        candidates=[]
        values=np.full(len(menu),np.nan)
        proven=np.zeros(len(menu),bool)
        for k in picked:
            move=menu[k]
            j,r,at=move.key
            partial=plans[r].order if r<len(plans) else ()
            exact=route_plan(problem,(*partial[:at],j,*partial[at:]))
            proven[k]=exact.status==Status.PROVEN_INFEASIBLE
            value=completion(problem,original,mapping,move) if exact.status==Status.FEASIBLE else None
            if value is not None:
                values[k]=value
            candidates.append(dict(index=k,action=move.key,status=exact.status,completion_objective_h=value,reason=exact.reason))
        weights,negative=targets(values,proven,training["temperature_h"])
        status="LABELED" if weights.sum()>0 else "NO_COMPLETE_TARGET"
        if status=="LABELED":
            archive_state(directory/f"{instance.name}_{index}.npz",problem,plans,menu,weights,negative)
        write(journal,dict(id=instance.name,index=index,status=status,removed=sorted(removed),
                           partial=[p.order for p in plans],candidates=candidates,
                           menu=len(menu),elapsed_s=perf_counter()-timings))


def main():
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("--root",type=Path,required=True)
    arg.add_argument("--output",type=Path,required=True)
    arg.add_argument("--features",type=Path,required=True)
    arg.add_argument("--shards",type=int,default=1)
    arg.add_argument("--shard",type=int,default=0)
    a=arg.parse_args()
    torch.set_num_threads(1)
    config,protocol,foundation=setup()
    indexed={r["id"]:r for p in sorted(a.root.glob("train_teacher_*/teacher.jsonl")) for r in rows(p)}
    registered=list(rows(a.root/"train_registry/instances.jsonl"))
    if len(indexed)!=len(registered):
        raise ValueError("Training teachers must finish before labeling")
    feasible=[r for r in registered if indexed[r["id"]]["status"]=="FEASIBLE"]
    if len(feasible)<config["minimum_teacher_train"]:
        raise ValueError(f"Only {len(feasible)} distinct complete teachers")
    a.output.mkdir(parents=True,exist_ok=False)
    a.features.mkdir(parents=True,exist_ok=True)
    counts=Counter()
    with new(a.output,"labels.jsonl") as journal:
        for index,row in enumerate(feasible):
            if index%a.shards==a.shard:
                teach_one(row,indexed[row["id"]],config,protocol,foundation,a.features,journal)
                journal.flush()
                counts["instances"]+=1
    print(counts,flush=True)


if __name__=="__main__":
    main()
