"""Physical on-policy refinement and timed native comparisons of frozen fits."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
import gzip
import json
import os
from pathlib import Path
from random import Random
import subprocess
from time import perf_counter

import torch

from experiments.rl_benchmark import BASELINE_PATH, baseline, check_checkpoints
from experiments.rl_v2_closure_study import checked_cover
from experiments.rl_v3_experience import ARCHIVE, OUT, SPEC, branch
from experiments.rl_v3_fit import Policy, update
from rf_nco.data import parse_montoya
from rf_nco.montoya_assembly import AssemblyWorker
from rf_nco.rl_v2.environment import AnalyticalPolicy, run_episode
from rf_nco.rl_v2.fragments import intervene, partitions, inserted_fragments
from rf_nco.rl_v2.fragment_pool import anchored_partitions
from rf_nco.rl_v2.state import BridgeSearch, SearchState

REG = json.loads(Path('configs/hat_rl_v3_online.json').read_text())


def model_for(arm,seed):
    model = Policy()
    model.load_state_dict(torch.load(OUT/f'{arm}-{seed}.pt',weights_only=True))
    return model


def menu(model,state,rng,*,anchored=False,insertion=False,full_support=False):
    generator = inserted_fragments if insertion else anchored_partitions if anchored else partitions
    group,proposals = generator(state,rng)
    if anchored and not proposals:
        group,proposals = partitions(state,rng)
    if not proposals:
        return group,[],None,None
    # Sampled support is identical for every selector. Fresh menus are built
    # inside the decision window during native comparisons.
    ordered = sorted(proposals,key=lambda p:-p['margin'])
    offers = proposals if full_support else ordered[:6]+rng.sample(ordered[6:],min(6,len(ordered[6:])))
    x = model.features(offers)[None] if model is not None else None
    dest = torch.tensor([[p['dest'] for p in offers]]) if model is not None else None
    return group,offers,x,dest


def online(job):
    import cloudpickle
    seed,arm = job
    began = perf_counter()
    rng = Random(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = model_for('ppo',seed)
    opt = torch.optim.Adam(model.parameters(),lr=.00012)
    logs = []
    worker = AssemblyWorker()
    try:
        worker.start()
        for epoch in range(REG['updates']):
            samples = []
            for _ in range(REG['states_per_update']):
                n,k = rng.randrange(SPEC['train_instances']),rng.randrange(5)
                snap = cloudpickle.loads(gzip.decompress((ARCHIVE/f'{n:02}-{k}.pkl.gz').read_bytes()))
                for _ in range(REG['physical_episodes_per_state']):
                    start = perf_counter()
                    group,offers,x,dest = menu(model,SearchState.restore(snap),rng,anchored=arm=='pool-ppo')
                    with torch.no_grad():
                        pick,seq,logp,v = model(x,dest)
                    idx = int(pick.item())
                    proposal = offers[idx-1] if idx else None
                    result = branch(snap,worker,proposal.get('group',group) if proposal else group,
                                    proposal,SPEC['branch_s'],start=start)
                    reward = 100*(snap.value-result['objective'])/snap.value
                    samples.append((x,dest,seq,logp,v,torch.tensor([reward])))
                    logs.append(dict(epoch=epoch,case=n,stage=k,selected=idx,action=seq.tolist(),
                                     reward=reward,status=result['status'],objective=result['objective']))
            # Variable action menus may have different sizes. Re-evaluate each
            # path on exactly its sampling support before the joint PPO step.
            if len(set(s[0].shape[1] for s in samples))==1:
                update(model,opt,*[torch.cat(items) for items in zip(*samples)])
            else:
                for size in sorted(set(s[0].shape[1] for s in samples)):
                    batch = [s for s in samples if s[0].shape[1]==size]
                    update(model,opt,*[torch.cat(items) for items in zip(*batch)])
    finally:
        worker.close()
    torch.save(model.state_dict(),OUT/f'{arm}-{seed}.pt')
    (OUT/f'online-{arm}-{seed}.json').write_text(json.dumps(dict(worker_s=perf_counter()-began,episodes=logs)))


def native(job):
    case,fit,seed = job
    began = perf_counter()
    torch.set_num_threads(1)
    inst = parse_montoya(Path('dataset/montoya-et-al-2017')/(case+'.xml'))
    age,cut = SPEC['native_source_s'],SPEC['native_residual_s']
    pinned = baseline(inst,seed,(age+cut,),BASELINE_PATH)
    check_checkpoints(inst,pinned)
    worker = AssemblyWorker()
    models = {arm:model_for(arm,fit) for arm in ('supervised','myopic','ppo','physical-ppo','pool-ppo','insertion-ppo')}
    models['full-insertion-ppo'] = models['insertion-ppo']
    arms = [*REG['arms'],'insertion-ppo','insertion-analytical','full-insertion-ppo','full-insertion-analytical']
    Random(seed).shuffle(arms)
    records = {}
    try:
        worker.start()
        source = SearchState(BridgeSearch(inst,seed),(300.,))
        source.advance(worker,until=source.started+age,deadline=source.started+age)
        snap = source.snapshot()
        for arm in arms:
            now = perf_counter()
            stop = now+cut-.025
            status = 'continue'
            if arm=='shared-continue':
                run = run_episode(inst,seed,snap.cuts,AnalyticalPolicy('continue',seed),
                                  snapshot=snap,remaining_limit=cut,respect_residual_horizon=True,
                                  observation_clock_only=True)
                routes,cost,history = run.result.routes,run.result.objective_h,run.result.history
            else:
                state = SearchState.restore(snap,now=now)
                if arm!='uninterrupted-compatible':
                    model = models.get(arm,models['supervised'])
                    status = generate(state,arm,model,Random(seed+117),now+cut*.45)
                state.advance(worker,until=stop,deadline=stop)
                routes,cost,history = state.best,state.value,state.history
            elapsed = perf_counter()-now
            record = checked_cover(inst,routes,cost,max(0.,history[-1][0]-snap.elapsed),cut)
            records[arm] = dict(verified=record,seconds=elapsed,status=status)
    finally:
        worker.close()
    (OUT/f'native-{case}-{fit}.json').write_text(json.dumps(dict(case=case,seed=seed,fit=fit,
        pinned=pinned,source=snap.value,arms=records,worker_s=perf_counter()-began),allow_nan=False))


def generate(state,arm,model,rng,deadline):
    events = []
    for _ in range(8):
        if perf_counter()>=deadline:
            break
        analytic = arm.endswith('analytical')
        group,proposals,x,dest = menu(None if analytic else model,state,rng,anchored=arm.startswith('pool-'),
                                      insertion='insertion-' in arm, full_support=arm.startswith('full-'))
        if not proposals:
            events.append('empty')
            break
        with torch.no_grad():
            if analytic:
                pick = 1+max(range(len(proposals)),key=lambda j:proposals[j]['margin'])
            elif arm=='bandit':
                q = model.rank(model.encoder((x-model.center)/model.scale)).flatten()
                pick = 1+int(q.argmax()) if q.max()>0 else 0
            else:
                pick = int(model(x,dest,greedy=True)[0].item())
        if not pick:
            events.append('continue')
            break
        p = proposals[pick-1]
        status,_ = intervene(state,p.get('group',group),p,deadline)
        events.append(status)
    return events


def physical_development(seed,*,insertion=False):
    import cloudpickle
    began = perf_counter()
    torch.set_num_threads(1)
    kinds = ('insertion-ppo',) if insertion else ('physical-ppo','pool-ppo')
    models = {arm:model_for(arm,seed) for arm in kinds}
    worker = AssemblyWorker()
    rows = []
    try:
        worker.start()
        for n in range(SPEC['train_instances'],SPEC['instances']):
            for k in range(5):
                snapshot = cloudpickle.loads(gzip.decompress((ARCHIVE/f'{n:02}-{k}.pkl.gz').read_bytes()))
                arms = ['uninterrupted-compatible','physical-ppo','pool-ppo','analytical','pool-analytical']
                if insertion:
                    arms = ['uninterrupted-compatible','insertion-ppo','insertion-analytical']
                Random(seed+n+k).shuffle(arms)
                for arm in arms:
                    start = perf_counter()
                    state = SearchState.restore(snapshot,now=start)
                    cut = SPEC['branch_s']
                    events = []
                    if arm!='uninterrupted-compatible':
                        events = generate(state,arm,models.get(arm),Random(seed+113*n+k),start+cut*.45)
                    direct = state.value
                    stop = start+cut-.008
                    state.advance(worker,until=stop,deadline=stop)
                    elapsed = perf_counter()-start
                    v = checked_cover(state.search.i,state.best,state.value,
                                      max(0.,state.history[-1][0]-snapshot.elapsed),cut)
                    rows.append(dict(case=n,stage=k,arm=arm,source=snapshot.value,direct=direct,
                                     verified=v,events=events,elapsed=elapsed))
    finally:
        worker.close()
    record = json.dumps(dict(seed=seed,worker_s=perf_counter()-began,rows=rows),allow_nan=False)
    label = 'insertion' if insertion else 'physical'
    (OUT/f'{label}-dev-{seed}.json.gz').write_bytes(gzip.compress(record.encode(),mtime=0))


if __name__=='__main__':
    parser = ArgumentParser()
    parser.add_argument('mode',choices=('online','native','development'))
    mode = parser.parse_args().mode
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    if mode=='native':
        revision = subprocess.check_output(['git','rev-parse','HEAD'],cwd=BASELINE_PATH,text=True).strip()
        dirty = subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=BASELINE_PATH)
        if revision!='e2d969d8b0541c24d27f3c2660b8c6e0ac084b9f' or dirty:
            raise ValueError('Unexpected frozen B0 revision')
    jobs = ([(seed,arm) for arm in ('physical-ppo','pool-ppo') for seed in REG['fit_seeds']]
            if mode=='online' else [(case,fit,seed) for case in SPEC['native_diagnostic']
            for fit,seed in zip(REG['fit_seeds'],REG['native_seeds'])])
    if mode=='development':
        jobs = REG['fit_seeds']
    function = {'online':online,'native':native,'development':physical_development}[mode]
    with ProcessPoolExecutor(3) as pool:
        for result in as_completed([pool.submit(function,j) for j in jobs]):
            result.result()
            print('completed',mode,flush=True)
