"""Distinguish shortlist misses from assignment dead ends in actual fitted runs."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter

from experiments.brf_ni_fit import initialize, validation_cases
from experiments.brf_ni_training_data import setup
from experiments.v4_stage1 import new, rows, write
from rf_nco.charging import Status
from rf_nco.insertion import BudgetExhausted
from rf_nco.insertion_policy import InsertionProblem, MODES


def examine(problem, row, wall_s=3.0):
    deadline=perf_counter()+wall_s
    plans=problem.evaluator.seed(row["orders"],deadline)
    pending=set(problem.i.customers).difference(*(r.order for r in plans))
    moves=problem.menu(plans,pending)
    full,short=0,0
    counts=Counter()
    try:
        for customer in sorted(pending):
            options=problem.evaluator.placements(plans,customer,"insertion",deadline)
            full+=len(options)
            counts["residual_with_any_placement"]+=bool(options)
    except BudgetExhausted:
        return dict(status="TIMEOUT",exact_legal_slots=full,remaining=len(pending))
    for move in moves:
        j,r,k=move.key
        old=plans[r].order if r<len(plans) else ()
        result=problem.evaluator.engine.solve((*old[:k],j,*old[k:]),deadline=deadline)
        if result.status==Status.ERROR:
            raise ValueError(result.reason)
        if result.status==Status.TIMEOUT:
            return dict(status="TIMEOUT",exact_legal_slots=full,remaining=len(pending))
        short+=result.status==Status.FEASIBLE
    return dict(status="COMPLETE",exact_legal_route_customer_pairs=full,shortlist_feasible=short,
                remaining=len(pending),counts=dict(counts),routes=len(plans),fleet=problem.evaluator.slots)


def main():
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("--root",type=Path,required=True)
    arg.add_argument("--output",type=Path,required=True)
    args=arg.parse_args()
    initialize()
    conf,protocol,foundation=setup()
    cases={i.name:i for _,i in validation_cases(args.root,conf,protocol,foundation)}
    outcomes=list(rows(args.root/"analysis/selected.jsonl"))
    with new(args.output.parent,args.output.name) as file:
        for mode in MODES:
            for size in (20,50):
                candidates=sorted((r for r in outcomes if r["model"]==mode and r["index"]==0 and r["size"]==size
                                   and r["primary"] and r["status"]!="FEASIBLE"),key=lambda r:r["id"])[:6]
                for row in candidates:
                    problem=InsertionProblem(cases[row["id"]],conf)
                    write(file,dict(id=row["id"],mode=mode,size=size,replay_status=row["status"],
                                    covered=row["covered"],**examine(problem,row)))
                    file.flush()


if __name__=="__main__":
    main()
