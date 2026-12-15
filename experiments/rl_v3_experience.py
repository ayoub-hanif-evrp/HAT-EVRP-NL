"""Collect physical counterfactual outcomes from independent generated trajectories."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import gzip
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.rl_v2_closure_study import checked_cover
from rf_nco.montoya_assembly import AssemblyWorker
from rf_nco.rl_env import NativeDraw, generated
from rf_nco.rl_v2.fragments import intervene, partitions, route_features
from rf_nco.rl_v2.state import BridgeSearch, SearchState

CFG = Path('configs/hat_rl_v3_fragments.json')
SPEC = json.loads(CFG.read_text())
OUT = Path('results/hat_rl_v3')
ARCHIVE = Path('.rf-nco-scratch/v3-snapshots')


def schedule(routes):
    return [[(q.node,q.charge_kwh) for q in r.stops] for r in routes]


def branch(snapshot, worker, group, proposal, seconds, *, start=None):
    start = perf_counter() if start is None else start
    state = SearchState.restore(snapshot, now=start)
    end = start+seconds-.008
    status, residuals = ('continue', [])
    if proposal is not None:
        status, residuals = intervene(state,group,proposal,min(end,start+.5*seconds))
    direct = state.value
    state.advance(worker,until=end,deadline=end)
    elapsed = perf_counter()-start
    evidence = checked_cover(state.search.i,state.best,state.value,
                             max(0.,state.history[-1][0]-snapshot.elapsed),seconds)
    return dict(status=status,residuals=residuals,objective=state.value,direct=direct,
                elapsed=elapsed,verified=evidence)


def collect(n):
    import cloudpickle
    seed = SPEC['namespace']+n
    rng = Random(seed)
    draw = NativeDraw(seed,SPEC['sizes'][n%3],('ordinary','intensive','no_charge')[(n//3)%3],
                      ('uniform','clustered','mixed','corridor')[(n//3+n)%4], bool(n%2))
    instance = generated(draw)
    state = SearchState(BridgeSearch(instance,seed), (300.,))
    worker = AssemblyWorker()
    began = perf_counter()
    records = []
    try:
        worker.start()
        for stage,age in enumerate(SPEC['ages_s']):
            state.advance(worker,until=state.started+age,deadline=state.started+age)
            snapshot = state.snapshot()
            blob = cloudpickle.dumps(snapshot,protocol=5)
            path = ARCHIVE/f'{n:02}-{stage}.pkl.gz'
            path.write_bytes(gzip.compress(blob,compresslevel=1,mtime=0))
            digest = sha256(blob).hexdigest()
            del blob
            clone = SearchState.restore(snapshot)
            group, candidates = partitions(clone,rng)
            ranked = sorted(candidates,key=lambda p:-p['margin'])
            selected = ranked[:6]+rng.sample(ranked[6:],min(6,len(ranked[6:])))
            if len(selected)<SPEC['interventions_per_state']:
                raise ValueError(f'Only {len(selected)} distinct partitions')
            actions = list(enumerate([None,*selected]))
            rng.shuffle(actions)
            returns = {k:branch(snapshot,worker,group,p,SPEC['branch_s']) for k,p in actions}
            labels = [(route_features(clone.search,r.order), r.cost-clone.search.p.lower(r.order))
                      for r in rng.sample(list(clone.search.pool.columns.values()),min(48,len(clone.search.pool.columns)))]
            records.append(dict(stage=stage,elapsed=snapshot.elapsed,source=snapshot.value,group=group,
                                snapshot=str(path),sha256=digest,candidates=selected,
                                branches=[returns[k] for k in range(len(actions))],route_labels=labels,
                                hindsight=[(t,v,[r.order for r in routes]) for t,v,routes in snapshot.witnesses]))
            state = SearchState.restore(snapshot)
    finally:
        worker.close()
    result = dict(index=n,seed=seed,size=draw.customers,fingerprint=instance.fingerprint(),
                  split='train' if n<SPEC['train_instances'] else 'development',
                  states=records,worker_s=perf_counter()-began)
    tmp = OUT/f'case-{n:02}.tmp'
    tmp.write_bytes(gzip.compress(json.dumps(result,allow_nan=False).encode(),mtime=0))
    tmp.replace(OUT/f'case-{n:02}.json.gz')
    return n


if __name__ == '__main__':
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[name]='1'
    OUT.mkdir(exist_ok=True)
    ARCHIVE.mkdir(parents=True,exist_ok=True)
    receipt = OUT/'protocol.sha256'
    digest = sha256(CFG.read_bytes()).hexdigest()
    if receipt.exists() and receipt.read_text().strip()!=digest:
        raise ValueError('Study registration changed')
    receipt.write_text(digest+'\n')
    with ProcessPoolExecutor(SPEC['workers']) as pool:
        jobs = [pool.submit(collect,n) for n in range(SPEC['instances'])
                if not (OUT/f'case-{n:02}.json.gz').exists()]
        for task in as_completed(jobs):
            print('complete',task.result(),flush=True)
