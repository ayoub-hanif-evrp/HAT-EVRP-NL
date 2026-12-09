"""Rebuild the matched learning comparison and independently verify full solutions."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import mean,median

from experiments.brf_ni_fit import validation_cases
from experiments.brf_ni_training_data import setup
from experiments.v4_stage1 import new, rows, write
from rf_nco.insertion_policy import MODES
from rf_nco.validate import Stop, TIME_TOL_H, validate_solution


def analysis(root,output,final_tag):
    conf,protocol,foundation=setup()
    cases=dict((row["id"],(row,i)) for row,i in validation_cases(root,conf,protocol,foundation))
    teacher=Counter()
    counters=Counter()
    accepted=Counter()
    for file in root.glob("labeled_*/labels.jsonl"):
        for row in rows(file):
            teacher[row["status"]]+=1
            for entry in row.get("candidates",[]):
                category="COMPLETE" if entry["completion_objective_h"] is not None else entry["status"]
                counters["teacher_"+category]+=1
    for file in root.glob("aggregate_*/aggregate.jsonl"):
        for row in rows(file):
            teacher["AGGREGATE_LABELED" if row["labeled"] else "AGGREGATE_CENSORED"]+=1
            for entry in row["candidates"]:
                counters["aggregate_"+entry["completion_status"]]+=1
    selected={}
    curves=[]
    for mode in MODES:
        for index in range(len(conf["pilot_seeds"])):
            sources=[root/f"warm_{mode}_{index}",root/f"continuation_{mode}_{index}"]
            if final_tag!="continuation":
                sources.append(root/f"{final_tag}_{mode}_{index}")
            run=json.loads((sources[-1]/"fit.json").read_text())
            steps={}
            for source in sources:
                for row in rows(source/"validation.jsonl"):
                    steps.setdefault(row["step"],[]).append(row)
                    if row["status"]=="FEASIBLE":
                        value=validate_solution(cases[row["id"]][1],[[Stop(*s) for s in route] for route in row["stops"]])
                        if abs(value.objective_h-row["objective_h"])>TIME_TOL_H:
                            raise ValueError((row["id"],mode,"Independent objective mismatch"))
                        accepted[mode]+=1
            key=lambda v:(sum(r["status"]=="FEASIBLE" for r in v),sum(r["status"]=="FEASIBLE" and r["primary"] for r in v),
                          -mean(r["objective_h"] for r in v if r["status"]=="FEASIBLE") if any(r["status"]=="FEASIBLE" for r in v) else -1e6)
            best=max(steps,key=lambda step:(key(steps[step]),-step))
            if tuple(run["score"])!=key(steps[best]):
                raise ValueError((mode,index,"Checkpoint metadata differs from complete validation decode"))
            for step,data in steps.items():
                if len({r["id"] for r in data})!=len(cases) or len(data)!=len(cases):
                    raise ValueError((mode,index,step,"Incomplete matrix"))
                curves.append(dict(mode=mode,index=index,step=step,covered=key(data)[0],primary=key(data)[1],
                                   cases=len(cases),wall_s=median(r["wall_s"] for r in data),selected=step==best))
            selected[mode,index]={r["id"]:r for r in steps[best]}
    out={}
    with new(output,"selected.jsonl") as journal:
        for (arm,index),cases_for in selected.items():
            for row in cases_for.values():
                write(journal,dict(model=arm,index=index,**row))
    for scope in ("all","primary"):
        cohort=[ident for ident,(row,_) in cases.items() if scope=="all" or row["primary"]]
        per_arm={}
        for mode in MODES:
            hits=[selected[mode,s][key] for s in range(len(conf["pilot_seeds"])) for key in cohort]
            valid=[r for r in hits if r["status"]=="FEASIBLE"]
            failed=[r["covered"]/r["size"] for r in hits if r["status"]!="FEASIBLE"]
            per_arm[mode]=dict(cover=len(valid),trials=len(hits),unique_cases=len(cohort),
                               median_wall_s=median(r["wall_s"] for r in hits),
                               median_failed_fraction=median(failed) if failed else None,
                               objective_mean_h=mean(r["objective_h"] for r in valid) if valid else None)
        # On each instance, average the coverage over training seeds and compare only matching feasible seeds.
        comparisons=[]
        for rival in ("scalar","forward"):
            sample=[]
            for key in cohort:
                a,b=[],[]
                for seed in range(len(conf["pilot_seeds"])):
                    f,r=selected["bidirectional",seed][key],selected[rival,seed][key]
                    if f["status"]==r["status"]=="FEASIBLE":
                        a.append(f["objective_h"])
                        b.append(r["objective_h"])
                if a:
                    sample.append((mean(a),mean(b)))
            comparisons.append(dict(baseline=rival,common_distinct=len(sample),
                                    objective_saving_percent=100*mean(1-f/r for f,r in sample) if sample else None))
        out[scope]=dict(arms=per_arm,comparisons=comparisons)
    with new(output,"summary.json") as f:
        json.dump(dict(validation=out,curves=curves,complete_results_revalidated=accepted,label_states=teacher,
                       label_attempts=counters),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("--root",type=Path,required=True)
    arg.add_argument("--output",type=Path,required=True)
    arg.add_argument("--final-tag",default="continuation")
    args=arg.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    analysis(args.root,args.output,args.final_tag)
