"""Collect common difficult on-policy states and enforce the candidate's first insertion."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from random import Random

import numpy as np

from experiments.brf_ni_fit import initialize, model_from
from experiments.brf_ni_supervision import archive_state, route_plan, targets
from experiments.brf_ni_training_data import setup
from experiments.v4_stage1 import new, rows, write
from rf_nco.charging import Status
from rf_nco.insertion import Insertion
from rf_nco.insertion_policy import InsertionProblem, MODES, construct
from rf_nco.v4_data import restore


def identify(problem,model,mode,wall):
    observed=[]
    def collect(orders,ranked):
        observed.append((orders,ranked))
    result=construct(problem,model,mode,wall_s=wall,observe=collect)
    if not observed:
        return result,[]
    # Late states preserve actual allocation errors, even when no feasible continuation exists.
    return result,[observed[k] for k in sorted({len(observed)//2,max(0,len(observed)-2)})]


def price_state(problem,partial,preferred,conf,rng):
    plans=problem.evaluator.seed(partial,float("inf"))
    remaining=set(problem.i.customers).difference(*partial)
    moves=problem.menu(plans,remaining,size=conf["actions"]["training_menu"])
    lookup={move.key:k for k,move in enumerate(moves)}
    picked=list(dict.fromkeys(lookup[key] for key in preferred if key in lookup))[:4]
    open_indices=[i for i in range(len(moves)) if i not in picked]
    picked+=rng.sample(open_indices,min(len(open_indices),8-len(picked)))
    values=np.full(len(moves),np.nan)
    negatives=np.zeros(len(moves),bool)
    journal=[]
    continuation_seed=rng.randrange(2**31)
    for index in picked:
        action=moves[index]
        j,r,k=action.key
        prior=partial[r] if r<len(partial) else ()
        inserted=(*prior[:k],j,*prior[k:])
        fixed=list(partial)
        if r==len(fixed):
            fixed.append(inserted)
        else:
            fixed[r]=inserted
        exact=route_plan(problem,inserted)
        negatives[index]=exact.status==Status.PROVEN_INFEASIBLE
        record=dict(action=action.key,first_status=exact.status,completion_status="NOT_ATTEMPTED",objective_h=None)
        if exact.status==Status.FEASIBLE:
            deadline=conf["actions"]["rollout_s"][str(len(problem.i.customers))]*.25
            continuation=Insertion(problem.i).solve(space="insertion",rule="cheapest",wall_s=deadline,
                                                     seed=continuation_seed, starts=2,initial=fixed)
            record.update(completion_status=continuation["status"],objective_h=continuation.get("objective_h"))
            if continuation["status"]=="FEASIBLE":
                values[index]=continuation["objective_h"]
        journal.append(record)
    target,proof=targets(values,negatives,conf["continuation"]["temperature_h"])
    return plans,moves,target,proof,journal


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--features",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args=parser.parse_args()
    initialize()
    conf,protocol,foundation=setup()
    a=conf["continuation"]["aggregate_cases_per_policy"]
    models={}
    for mode in MODES:
        path=args.root/f"warm_{mode}_0/best.pt"
        models[mode]=model_from(path,conf),sha256(path.read_bytes()).hexdigest()
    designs=[r for r in rows(args.root/"train_registry/instances.jsonl") if r["status"]=="WITNESSED" and not r["locked"]]
    rng=Random(conf["pilot_seeds"][0]+437)
    rng.shuffle(designs)
    primary=[r for r in designs if r["primary"]][:3*(a//2)]
    ordinary=[r for r in designs if not r["primary"]][:3*(a-a//2)]
    selected=[(r,MODES[index%3]) for index,r in enumerate([*primary,*ordinary])]
    args.output.mkdir(parents=True,exist_ok=False)
    args.features.mkdir(parents=True,exist_ok=True)
    with new(args.output,"aggregate.jsonl") as stream:
        for index,(row,mode) in enumerate(selected):
            if index%args.shards!=args.shard:
                continue
            i=restore(row,protocol,foundation)
            model,checksum=models[mode]
            problem=InsertionProblem(i,conf)
            wall=conf["actions"]["rollout_s"][str(row["size"])]
            outcome,observed=identify(problem,model,mode,wall)
            if (index//len(MODES))%3==0:
                # Exercise empty and near-empty starts as well as late dead ends.
                observed=[((),()),*observed]
            for k,(partial,preferred) in enumerate(observed):
                result=price_state(problem,partial,preferred,conf,Random(row["seed"]+k))
                plans,menu,target,proof,candidates=result
                if target.sum()>0:
                    archive_state(args.features/f"{i.name}_aggregate_{k}.npz",problem,plans,menu,target,proof)
                write(stream,dict(id=i.name,index=k,region=mode,model_sha256=checksum,start_status=outcome["status"],
                                  served=outcome["covered"],partial=partial,labeled=bool(target.sum()>0),candidates=candidates))
                stream.flush()


if __name__=="__main__":
    main()
