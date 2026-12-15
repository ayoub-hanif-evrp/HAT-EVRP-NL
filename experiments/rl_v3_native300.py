"""Full-budget public development diagnostic with a shared initial trajectory."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import subprocess
from time import perf_counter

import cloudpickle
import torch

from experiments.rl_benchmark import BASELINE_PATH, baseline, check_checkpoints, read_lines
from experiments.rl_v2_closure_study import checked_cover
from experiments.rl_v3_experience import ARCHIVE, OUT
from experiments.rl_v3_prior import ResidualRank, propose
from rf_nco.data import parse_montoya
from rf_nco.montoya_assembly import AssemblyWorker
from rf_nco.rl_v2.state import BridgeSearch, SearchState

REG=json.loads(Path('configs/hat_rl_v3_native300.json').read_text())


def instance(case):
    return parse_montoya(Path('dataset/montoya-et-al-2017')/(case+'.xml'))


def source(case,seed):
    inst=instance(case)
    worker=AssemblyWorker()
    start=perf_counter()
    try:
        worker.start()
        state=SearchState(BridgeSearch(inst,seed),(REG['total_seconds'],),started=start)
        stop=start+REG['source_seconds']
        state.advance(worker,until=stop,deadline=stop)
        snap=state.snapshot()
    finally:
        worker.close()
    blob=cloudpickle.dumps(snap)
    path=ARCHIVE/f'{case}-long-source.pkl'
    path.write_bytes(blob)
    return dict(case=case,source_h=snap.value,elapsed=snap.elapsed,sha256=sha256(blob).hexdigest(),
                worker_s=perf_counter()-start)


def run(job):
    case,seed,arm=job
    torch.set_num_threads(1)
    began=perf_counter()
    t=REG['total_seconds']
    if arm=='pinned':
        record=baseline(instance(case),seed,(t,),BASELINE_PATH)
        check_checkpoints(instance(case),record)
        result=dict(verified=record['checkpoints'][-1],history=record['history'],effort=record['effort'],
                    solver_s=record['wall_s'])
    else:
        snap=cloudpickle.loads((ARCHIVE/f'{case}-long-source.pkl').read_bytes())
        actor=None
        if arm in ('ppo','warm'):
            actor=ResidualRank(REG['fit_seed'])
            if arm=='ppo':
                actor.load_state_dict(torch.load(OUT/f"prior-ppo-{REG['fit_seed']}.pt",weights_only=True))
            actor.eval()
        rng=Random(seed+117)
        worker=AssemblyWorker()
        now=perf_counter()
        state=SearchState.restore(snap,now=now)
        stop=state.end-.025
        attempts=[]
        try:
            worker.start()
            if arm=='compatible':
                state.advance(worker,until=stop,deadline=stop)
            else:
                while perf_counter()<stop:
                    begin=perf_counter()
                    attempts.extend(propose(state,actor,rng,min(stop,begin+.54)))
                    state.advance(worker,until=min(stop,begin+1.2),deadline=min(stop,begin+1.2))
        finally:
            worker.close()
        elapsed=perf_counter()-now+snap.elapsed
        v=checked_cover(state.search.i,state.best,state.value,state.history[-1][0],t)
        result=dict(verified=v,effort=state.effort(),history=state.history,solver_s=elapsed,events=attempts)
    result.update(arm=arm,case=case,seed=seed,worker_s=perf_counter()-began)
    (OUT/f'long-{case}-{arm}.json').write_text(json.dumps(result,allow_nan=False))


if __name__=='__main__':
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    rows=read_lines(Path('results/montoya_search/registry.jsonl'))
    if set(REG['cases'])!={r['id'] for r in rows if r['id'] in REG['cases'] and r['split']=='development'}:
        raise ValueError('Native case selection left the development registry')
    rev=subprocess.check_output(['git','rev-parse','HEAD'],cwd=BASELINE_PATH,text=True).strip()
    if rev!='e2d969d8b0541c24d27f3c2660b8c6e0ac084b9f' or subprocess.check_output(
            ['git','status','--porcelain','--untracked-files=no'],cwd=BASELINE_PATH):
        raise ValueError('Incorrect classical baseline')
    sources=list(zip(REG['cases'],REG['routing_seeds'],strict=True))
    with ProcessPoolExecutor(2) as pool:
        receipts=[future.result() for future in [pool.submit(source,*s) for s in sources]]
    (OUT/'long-sources.json').write_text(json.dumps(receipts))
    jobs=[(*s,arm) for s in sources for arm in REG['arms']]
    Random(88237).shuffle(jobs)
    with ProcessPoolExecutor(REG['workers']) as pool:
        for future in as_completed([pool.submit(run,j) for j in jobs]):
            future.result()
            print('300-second block arm complete',flush=True)
