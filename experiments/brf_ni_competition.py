"""Compare the trained policy against matched insertion and strong exact-search baselines."""

from argparse import ArgumentParser, Namespace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
from time import perf_counter
from zipfile import ZipFile

import torch

from experiments.brf_ni_fit import initialize, model_from
from experiments.brf_ni_training_data import setup
from experiments.v4_pilot import models as v4_models
from experiments.v4_stage1 import ROOT, dataset, new, read, rows, write
from experiments.v4_teacher import LEARNING, solve_teacher
from rf_nco.decode import decode
from rf_nco.insertion import Insertion
from rf_nco.insertion_policy import InsertionProblem, MODES, construct
from rf_nco.reconstruct import search
from rf_nco.v4_data import restore


COMPETITION=ROOT/"configs/brf_ni_stage4.json"
SPLIT="brf_ni_competition"


def checkpoints(root,conf):
    manifest=read(root/"weights_manifest.json")
    with ZipFile(root/"inference_weights.zip") as archive:
        models={}
        for mode in MODES:
            for index in range(len(conf["pilot_seeds"])):
                key=f"{mode}_{index}.pt"
                raw=archive.read(key)
                checksum=sha256(raw).hexdigest()
                if checksum!=manifest["models"][key]:
                    raise ValueError(f"Inference checkpoint hash mismatch: {key}")
                models[mode,index]=(model_from(BytesIO(raw),conf),checksum)
    return models


def study(args,conf,settings,protocol,foundation):
    initialize()
    models=checkpoints(args.models,conf)
    v4conf=read(LEARNING)
    previous=v4_models(ROOT/"results/v4/stage3","continuation",v4conf,v4conf["cpu_fallback"],"cpu")
    rivals=[("classical_search",None),("classical_regret",None),*(('v4_dc_rf',i) for i in range(3))]
    matrix=[*rivals,*((f"{mode}_{search_mode}",i) for mode,i in models for search_mode in ("greedy","search"))]
    with new(args.output,"outcomes.jsonl") as stream:
        for index,case in enumerate(rows(args.manifest)):
            if index%args.shards!=args.shard:
                continue
            if case["locked"]:
                raise ValueError("Locked outcomes are outside development")
            if case["status"]!="WITNESSED":
                continue
            instance=restore(case,protocol,foundation)
            wall=settings["budget_s"][str(case["size"])]
            schedule=list(matrix)
            Random(case["seed"]).shuffle(schedule)
            for method,seed_index in schedule:
                checksum=None
                if method=="classical_search":
                    result=solve_teacher(instance,case,{"teacher":conf["teacher"]},wall=wall)
                    stats=result["components"] or {}
                    result.update(objective_h=stats.get("objective_h"),charge_h=stats.get("charge_h"),
                                  covered=len(instance.customers) if stats else None)
                elif method=="classical_regret":
                    result=Insertion(instance).solve(space="insertion",rule="regret",wall_s=wall,
                                                     seed=case["seed"],starts=settings["classical_starts"],observe=True)
                elif method=="v4_dc_rf":
                    v4seed=v4conf["seeds"][seed_index]
                    model,checksum=previous["DC-RF",v4seed]
                    result,_=decode(instance,model,"DC-RF",width=4,expansion_cap=6,wall_s=wall,deadline_load_bound=True)
                    complete=result["result"] or {}
                    result.update(objective_h=complete.get("objective_h"),charge_h=complete.get("charge_h"),
                                  covered=result["best_cover"],orders=complete.get("orders",[]))
                else:
                    mode,algorithm=method.split("_")
                    model,checksum=models[mode,seed_index]
                    started=perf_counter()
                    problem=InsertionProblem(instance,conf)
                    available=wall-(perf_counter()-started)
                    if algorithm=="search":
                        result=search(problem,model,mode,wall_s=available,seed=case["seed"]+100003*seed_index,settings=settings)
                    else:
                        result=construct(problem,model,mode,wall_s=available)
                    result["wall_s"]=perf_counter()-started
                write(stream,dict(id=instance.name,sha256=instance.fingerprint(),method=method,seed_index=seed_index,
                                  model_sha256=checksum,primary=case["primary"],size=case["size"],energy=case["energy"],
                                  budget_s=wall,construction_starts=settings["construction_starts"] if method.endswith("_search") and method!="classical_search" else None,
                                  **{k:v for k,v in result.items() if k not in {"id","sha256"}}))
                stream.flush()


def main():
    arg=ArgumentParser(description=__doc__)
    arg.add_argument("command",choices=("register","compare"))
    arg.add_argument("--models",type=Path,default=ROOT/"results/brf_ni/stage3")
    arg.add_argument("--manifest",type=Path)
    arg.add_argument("--output",type=Path,required=True)
    arg.add_argument("--shard",type=int,default=0)
    arg.add_argument("--shards",type=int,default=1)
    arg.add_argument("--cap-audit",action="store_true")
    args=arg.parse_args()
    conf,protocol,foundation=setup()
    settings=read(COMPETITION)
    if args.cap_audit:
        settings["construction_starts"]=read(ROOT/"configs/brf_ni_stage4_cap_audit.json")["construction_starts"]
    protocol["splits"][SPLIT]=settings["development"]
    args.output.mkdir(parents=True,exist_ok=False)
    if args.command=="register":
        value=dataset(Namespace(output=args.output,split=SPLIT),protocol,foundation)
        with new(args.output,"summary.json") as stream:
            json.dump(value,stream,indent=2)
            stream.write("\n")
    else:
        study(args,conf,settings,protocol,foundation)


if __name__=="__main__":
    main()
