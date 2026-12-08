"""Reconstruct competition metrics and independently check each complete route."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

import numpy as np

from experiments.brf_ni_competition import COMPETITION, SPLIT
from experiments.brf_ni_training_data import setup
from experiments.v4_stage1 import new, read, rows
from rf_nco.charging import Status
from rf_nco.frontier import FrontierEngine
from rf_nco.validate import Stop, TIME_TOL_H, validate_solution
from rf_nco.v4_data import restore


def validate(row,instance,oracle):
    if row["status"]!="FEASIBLE":
        if row.get("objective_h") is not None:
            raise ValueError("A failed run reported a complete objective")
        return False
    if row.get("stops") is not None:
        routes=[[Stop(*stop) for stop in path] for path in row["stops"]]
    elif row.get("routes"):
        routes=[[Stop(**stop) for stop in path] for path in row["routes"]]
    elif row.get("result"):
        routes=[[Stop(**stop) for stop in path] for path in row["result"]["routes"]]
    else:
        priced=[oracle.solve(order) for order in row["orders"]]
        if any(outcome.status!=Status.FEASIBLE for outcome in priced):
            raise ValueError("Could not reconstruct a complete competitor plan")
        routes=[plan.stops for plan in priced]
    actual=validate_solution(instance,routes)
    if abs(actual.objective_h-row["objective_h"])>TIME_TOL_H:
        raise ValueError((row["id"],row["method"],actual.objective_h,row["objective_h"]))
    return True


def paired(group,runs,method,reference,boot):
    pairs=[([(int(a.contains)-int(b.contains), (a.value/b.value-1)*100 if a.contains and b.contains else np.nan)
             for seed in range(3)
             for a,b in [(runs[case,method,seed],runs[case,reference,seed if not reference.startswith("classical") else None])]])
           for case in group]
    values=np.asarray(pairs,float)
    rng=np.random.default_rng(850450371)
    sampled=rng.integers(len(group),size=(boot,len(group)))
    cover=values[:,:,0].mean(axis=1)
    costs=values[:,:,1]
    paired_cases=np.isfinite(costs).any(axis=1)
    sums=np.nansum(costs,axis=1)
    counts=np.isfinite(costs).sum(axis=1)
    resampled_counts=counts[sampled].sum(axis=1)
    positive=resampled_counts>0
    savings=sums[sampled].sum(axis=1)[positive]/resampled_counts[positive]
    return dict(method=method,reference=reference,cases=len(group),common_cases=int(paired_cases.sum()),
                common_trials=int(counts.sum()),coverage_gain_pp=float(cover.mean()*100),
                coverage_ci_pp=np.quantile(cover[sampled].mean(axis=1)*100,[.025,.975]).tolist(),
                objective_excess_pct=float(sums.sum()/counts.sum()) if counts.sum() else None,
                objective_ci_pct=np.quantile(savings,[.025,.975]).tolist() if len(savings) else None)


class Outcome:
    def __init__(self,row,contains):
        self.row=row
        self.contains=contains
        self.value=row.get("objective_h")


def analyze(root,output,registry=None):
    conf,protocol,foundation=setup()
    frozen=read(COMPETITION)
    protocol["splits"][SPLIT]=frozen["development"]
    registered=list(rows(registry or root/"registry/instances.jsonl"))
    manifest={r["id"]:r for r in registered if r["status"]=="WITNESSED"}
    firm={key:(i,FrontierEngine(i)) for key,row in manifest.items() for i in [restore(row,protocol,foundation)]}
    runs={}
    files=sorted(root.glob("compare_[0-9]/outcomes.jsonl"))
    for path in files:
        for row in rows(path):
            key=row["id"],row["method"],row["seed_index"]
            if key in runs or row["sha256"]!=manifest[row["id"]]["sha256"]:
                raise ValueError("Duplicate result or mismatched input fingerprint")
            runs[key]=Outcome(row,validate(row,*firm[row["id"]]))
    pairs=sorted({(method,seed) for _,method,seed in runs},key=lambda row:(row[0],row[1] or 0))
    if len(pairs)!=23 or len(runs)!=len(manifest)*23:
        raise ValueError("Incomplete evaluation matrix")
    partitions={"all":list(manifest),"primary":[key for key,row in manifest.items() if row["primary"]]}
    for setting in ("ordinary","no_charge","high"):
        partitions[setting]=[key for key,row in manifest.items() if row["energy"]==setting]
    methods={}
    contrasts=[]
    for part,cases in partitions.items():
        if not cases:
            continue
        methods[part]={}
        for method in sorted({m for m,_ in pairs}):
            trial=[runs[key,m,seed] for key in cases for m,seed in pairs if m==method]
            repair=[a for r in trial for a in r.row.get("attempts",[]) if a.get("operation")=="reconstruction"]
            methods[part][method]=dict(trials=len(trial),covers=sum(r.contains for r in trial),
                                       status=dict(Counter(r.row["status"] for r in trial)),
                                       median_wall_s=median(r.row["wall_s"] for r in trial),
                                       repair_trials=len(repair),repair_feasible=sum(r["status"]=="FEASIBLE" for r in repair),
                                       repair_improvements=sum(r["accepted"] for r in repair))
        for control in ("bidirectional_greedy","scalar_search","forward_search","classical_regret","classical_search","v4_dc_rf"):
            contrasts.append(dict(population=part,**paired(cases,runs,"bidirectional_search",control,frozen["bootstrap_replicates"])))
    primary=methods["primary"]["bidirectional_search"]
    reference={r["reference"]:r for r in contrasts if r["population"]=="primary"}
    targets=conf["confirmation_targets"]
    objective_ok=lambda value,threshold: value is not None and value<=threshold
    gate={"coverage":primary["covers"]/primary["trials"]>=targets["primary_coverage"],
          "classical_gap":objective_ok(reference["classical_search"]["objective_excess_pct"],100*targets["max_classical_gap"]),
          "scalar_gain":objective_ok(reference["scalar_search"]["objective_excess_pct"],-100*targets["minimum_paired_frontier_gain"]),
          "forward_gain":objective_ok(reference["forward_search"]["objective_excess_pct"],-100*targets["minimum_paired_frontier_gain"]),
          "validity":True}
    with new(output,"summary.json") as f:
        json.dump(dict(methods=methods,contrasts=contrasts,gate=gate,confirmation=all(gate.values()),
                       total_trials=len(runs),verified_complete=sum(o.contains for o in runs.values()),
                       raw_sha256={str(p.relative_to(root).as_posix()):sha256(p.read_bytes()).hexdigest() for p in files}),f,indent=2)
        f.write("\n")
    with new(output,"paired.csv") as f:
        writer=csv.DictWriter(f,fieldnames=list(contrasts[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(contrasts)


if __name__=="__main__":
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("--root",type=Path,required=True)
    arg.add_argument("--output",type=Path,required=True)
    arg.add_argument("--registry",type=Path)
    a=arg.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    analyze(a.root,a.output,a.registry)
