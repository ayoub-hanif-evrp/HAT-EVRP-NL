"""Generate shared exact-evaluation classical teacher routes and comparators."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from experiments.v4_stage1 import ROOT, PROTOCOL, FOUNDATION, new, read, rows, write
from rf_nco.charging import Status
from rf_nco.classical import Classical
from rf_nco.v4_data import restore
from rf_nco.validate import validate_solution


LEARNING=ROOT/"configs/v4_learning.json"


def cohort(split, device, conf):
    design=conf["gpu_design" if device=="gpu" else "cpu_fallback"]
    names=("training","training_reserve") if split=="training" else (split,)
    available=(row for name in names for row in rows(ROOT/"data/v4"/name/"instances.jsonl")
               if row["status"]=="WITNESSED" and row["size"] in design["sizes"])
    amount=design["train_instances" if split=="training" else "validation_instances"]
    selected=[]
    for row in available:
        if row["locked"]:
            raise ValueError("Training code tried to access a locked input")
        selected.append(row)
        if len(selected)==amount:
            break
    if len(selected)!=amount:
        raise ValueError("Insufficient registered designs")
    return selected


def validation_cohort(device, conf, *, reserve=False):
    selected = cohort("validation", device, conf)
    if not reserve:
        return selected
    if device != "cpu":
        raise ValueError("The held-back development subset is defined for the CPU pilot")
    included = {r["id"] for r in selected}
    sizes = conf["cpu_fallback"]["sizes"]
    return [r for r in cohort("validation", "gpu", conf) if r["id"] not in included and r["size"] in sizes]


def solve_teacher(i, row, conf, *, wall=None):
    start=perf_counter()
    policy=conf["teacher"]
    result=Classical(i).solve(wall_s=policy["wall_s"][str(row["size"])] if wall is None else wall,
                              seed=row["seed"],starts=policy["starts"],move_evaluations=policy["move_evals"])
    components=None
    if result.status==Status.FEASIBLE:
        objective=validate_solution(i,result.paths)
        components=dict(travel_h=objective.travel_h,service_h=objective.service_h,charge_h=objective.charge_h,
                        wait_h=objective.wait_h,vehicles=len(objective.routes),objective_h=objective.objective_h)
    return dict(id=i.name,sha256=i.fingerprint(),status=result.status.value,evaluations=result.evaluations,
                orders=result.orders,routes=[[asdict(stop) for stop in r] for r in result.paths],
                components=components,wall_s=perf_counter()-start,first_feasible_s=result.first_feasible_s,
                accepted_moves=result.accepted_moves,reason=result.reason)


def main():
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("--split",choices=("training","validation"),required=True)
    arg.add_argument("--device",choices=("cpu","gpu"),default="gpu")
    arg.add_argument("--output",type=Path,required=True)
    arg.add_argument("--shards",type=int,default=1)
    arg.add_argument("--shard",type=int,default=0)
    args=arg.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    conf,protocol,foundation=read(LEARNING),read(PROTOCOL),read(FOUNDATION)
    counts=Counter()
    start=perf_counter()
    with new(args.output,"teacher.jsonl") as journal:
        for index,row in enumerate(cohort(args.split,args.device,conf)):
            if index%args.shards!=args.shard:
                continue
            i=restore(row,protocol,foundation)
            budget=conf["decoding"]["wall_s"][str(row["size"])] if args.split=="validation" else None
            result=solve_teacher(i,row,conf,wall=budget)
            counts[result["status"]]+=1
            write(journal,result)
            journal.flush()
    with new(args.output,"summary.json") as f:
        json.dump(dict(counts=counts,wall_s=perf_counter()-start,protocol_sha256=sha256(LEARNING.read_bytes()).hexdigest(),
                       shard=args.shard,device_scope=args.device),f,indent=2)
        f.write("\n")
    print(counts)


if __name__=="__main__":
    main()
