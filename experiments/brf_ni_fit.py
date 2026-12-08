"""Fit matched insertion policies and retain complete-solution validation checkpoints."""

from argparse import ArgumentParser
from functools import lru_cache
from hashlib import sha256
import json
from random import Random
from pathlib import Path
from statistics import mean
from time import perf_counter, process_time

import numpy as np
import torch

from experiments.brf_ni_training_data import setup
from experiments.v4_stage1 import new, rows, write
from rf_nco.insertion_policy import InsertionPolicy, InsertionProblem, MODES, construct, view
from rf_nco.v4_data import restore


def initialize():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)


def model_from(path, config):
    model=InsertionPolicy(config["model"])
    model.load_state_dict(torch.load(path,weights_only=True,map_location="cpu")["model"])
    return model.eval()


def pack(samples,mode):
    node_max=max(len(row["kind"]) for row in samples)
    action_max=max(len(row["action"]) for row in samples)
    arrays=[view(tuple(row[k] for k in ("action","dense","front","fm","back","bm","scalar")),mode) for row in samples]
    dimensions=arrays[0]
    count=len(samples)
    static=np.zeros((count,node_max,samples[0]["static"].shape[-1]),np.float32)
    kind=np.zeros((count,node_max),np.int64)
    node_mask=np.zeros((count,node_max),bool)
    masks=np.zeros((count,action_max),bool)
    target=np.zeros((count,action_max),np.float32)
    proof=masks.copy()
    out=[np.zeros((count,action_max,*d.shape[1:]),d.dtype) for d in dimensions]
    for index,(sample,values) in enumerate(zip(samples,arrays,strict=True)):
        n=len(sample["kind"])
        a=len(sample["action"])
        static[index,:n],kind[index,:n],node_mask[index,:n]=sample["static"],sample["kind"],True
        masks[index,:a],target[index,:a],proof[index,:a]=True,sample["target"],sample["proven"]
        for dst,source in zip(out,values,strict=True):
            dst[index,:a]=source
    return tuple(torch.from_numpy(x) for x in (static,kind,node_mask,*out,masks,target,proof))


def loss(logits,target,proof,weight):
    positive=target>0
    known=positive|proof
    normalization=torch.logsumexp(logits.masked_fill(~positive,-1e4),dim=1)
    ranked=(normalization-(logits*target).sum(dim=1)).mean()
    # Censored continuation actions never enter either normalizer.
    total=torch.logsumexp(logits.masked_fill(~known,-1e4),dim=1)
    return ranked+weight*(total-normalization).mean()


def validation_cases(root,config,protocol,foundation):
    cases=[r for r in rows(root/"validation_registry/instances.jsonl") if r["status"]=="WITNESSED" and not r["locked"]]
    if len(cases)<config["minimum_validation"]:
        raise ValueError("Insufficient independent witnessed validation cases")
    return [(r,restore(r,protocol,foundation)) for r in cases]


@torch.inference_mode()
def validate(cases,model,mode,config,*, journal=None,step=None):
    model.eval()
    all_results=[]
    for case,instance in cases:
        wall=config["actions"]["rollout_s"][str(case["size"])]
        outcome=construct(InsertionProblem(instance,config),model,mode,wall_s=wall)
        all_results.append(outcome)
        if journal is not None:
            write(journal,dict(id=instance.name,step=step,primary=case["primary"],size=case["size"],**outcome))
            journal.flush()
    winners=[r["objective_h"] for r in all_results if r["status"]=="FEASIBLE"]
    primary=sum(r["status"]=="FEASIBLE" and row["primary"] for (row,_),r in zip(cases,all_results,strict=True))
    return (len(winners),primary,-mean(winners) if winners else -1e6)


@lru_cache(maxsize=8000)
def load_case(path):
    with np.load(path,allow_pickle=False) as stored:
        return dict(stored)


def run(args):
    initialize()
    conf,protocol,foundation=setup()
    seeds=conf["pilot_seeds"]+conf["final_only_seeds"]
    seed=seeds[args.seed]
    torch.manual_seed(seed)
    rng=Random(seed)
    settings=conf["optimization"]
    training=conf["continuation"]
    model=InsertionPolicy(conf["model"])
    optimizer=torch.optim.AdamW(model.parameters(),lr=settings["learning_rate"],weight_decay=settings["weight_decay"])
    validation=validation_cases(args.root,conf,protocol,foundation)
    base_files=sorted((args.features/"teacher").glob("*.npz"))
    agg_files=sorted((args.features/"aggregate").glob("*.npz")) if args.resume else []
    if len({p.stem.rsplit("_",1)[0] for p in base_files})<conf["minimum_teacher_train"]:
        raise ValueError("Insufficient distinct labeled instances")
    first=0
    selected=(-1,-1,-1e6)
    args.output.mkdir(parents=True,exist_ok=False)
    if args.resume:
        state=torch.load(args.resume/"last.pt",weights_only=True,map_location="cpu")
        selected=tuple(torch.load(args.resume/"best.pt",weights_only=True,map_location="cpu")["score"])
        (args.output/"best.pt").write_bytes((args.resume/"best.pt").read_bytes())
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        first=state["step"]
        rng.setstate(state["rng"])
        if not agg_files:
            raise ValueError("The continuation phase needs shared on-policy targets")
    started,cpu=perf_counter(),process_time()
    recent=[]
    visited=set()
    with new(args.output,"training.jsonl") as log,new(args.output,"validation.jsonl") as journal:
        for step in range(first+1,args.stop+1):
            model.train()
            aggregate=2 if agg_files else 0
            batch=rng.sample(base_files,settings["batch"]-aggregate)+rng.sample(agg_files,aggregate)
            visited.update(p.name for p in batch)
            static,kind,node_mask,*observations,target,proof=pack([load_case(path) for path in batch],args.mode)
            optimizer.zero_grad(set_to_none=True)
            encoded=model.encode(static,kind,node_mask)
            logits=model.score(encoded,*observations)
            cost=loss(logits,target,proof,training["negative_weight"])
            cost.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),settings["clip"],error_if_nonfinite=True)
            optimizer.step()
            recent.append(float(cost.detach()))
            if step%100==0 or step==args.stop:
                write(log,dict(step=step,mean_loss=mean(recent),distinct_states_seen=len(visited),wall_s=perf_counter()-started,cpu_s=process_time()-cpu))
                recent.clear()
                log.flush()
            if step in settings["checkpoints"] or step==args.stop:
                score=validate(validation,model,args.mode,conf,journal=journal,step=step)
                if score>selected:
                    torch.save(dict(model=model.state_dict(),score=score,step=step),args.output/"best.pt")
                    selected=score
                print(dict(mode=args.mode,seed=seed,step=step,score=score,wall_s=perf_counter()-started),flush=True)
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),step=args.stop,rng=rng.getstate()),args.output/"last.pt")
    with new(args.output,"fit.json") as stream:
        json.dump(dict(mode=args.mode,seed=seed,first_step=first,end_step=args.stop,score=selected,
                       best_sha256=sha256((args.output/"best.pt").read_bytes()).hexdigest(),
                       parameters=sum(p.numel() for p in model.parameters()),label_states=len(base_files),aggregate_states=len(agg_files),
                       n_validation=len(validation),wall_s=perf_counter()-started,cpu_s=process_time()-cpu),stream,indent=2)
        stream.write("\n")


if __name__ == "__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--features",type=Path,required=True)
    parser.add_argument("--mode",choices=MODES,required=True)
    parser.add_argument("--seed",type=int,choices=range(5),required=True)
    parser.add_argument("--stop",type=int,required=True)
    parser.add_argument("--resume",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    run(parser.parse_args())
