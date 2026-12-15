"""Run the trained fragment generator on a Montoya XML with one total deadline."""

from argparse import ArgumentParser
import json
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from experiments.rl_v2_closure_study import checked_cover
from experiments.rl_v3_fit import Policy
from experiments.rl_v3_online import generate
from experiments.rl_v3_prior import ResidualRank, propose
from rf_nco.data import parse_montoya
from rf_nco.montoya_assembly import AssemblyWorker
from rf_nco.rl_v2.state import BridgeSearch, SearchState


def solve(args):
    torch.set_num_threads(1)
    instance = parse_montoya(args.instance)
    prior = args.arm=='prior-ppo'
    model = ResidualRank() if prior else Policy()
    model.load_state_dict(torch.load(args.weights,map_location='cpu',weights_only=True))
    model.eval()
    rng = Random(args.seed)
    worker = AssemblyWorker()
    start = perf_counter()
    state = SearchState(BridgeSearch(instance,args.seed),(args.seconds,),started=start)
    cutoff = state.end-.025
    events = []
    try:
        worker.start()
        state.advance(worker,until=start+args.source_seconds,deadline=start+args.source_seconds)
        while state.best and perf_counter()<cutoff:
            now = perf_counter()
            if prior and len(state.best)>=3:
                events.extend(propose(state,model,rng,min(cutoff,now+.54)))
            elif len(state.best)>=3:
                events.extend(generate(state,args.arm,model,rng,min(cutoff,now+1.35)))
            state.advance(worker,until=min(cutoff,now+(1.2 if prior else 3.)),deadline=cutoff)
    finally:
        worker.close()
    elapsed = perf_counter()-start
    if not state.best:
        return dict(status='NO_VALIDATED_COVER',elapsed=elapsed)
    record = checked_cover(instance,state.best,state.value,state.history[-1][0],args.seconds)
    return dict(result=record,events=events,elapsed=elapsed)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--weights',type=Path,required=True)
    parser.add_argument('--seconds',type=float,required=True)
    parser.add_argument('--source-seconds',type=float,required=True)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--arm',choices=['physical-ppo','pool-ppo','insertion-ppo','full-insertion-ppo','prior-ppo'],required=True)
    args=parser.parse_args()
    if not 0<args.source_seconds<args.seconds-.025:
        parser.error('Source time must fit inside the search budget')
    print(json.dumps(solve(args),allow_nan=False))
