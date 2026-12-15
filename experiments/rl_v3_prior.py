"""Physical PPO fine-tuning of a residual correction to analytical fragment ranking."""

from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import gzip
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

import cloudpickle
import torch
from torch import nn
from torch.distributions import Categorical

from experiments.rl_v2_closure_study import checked_cover
from experiments.rl_v3_experience import ARCHIVE, OUT, SPEC, branch
from experiments.rl_v3_fit import Policy
from experiments.rl_v3_online import model_for
from rf_nco.montoya_assembly import AssemblyWorker
from rf_nco.rl_env import NativeDraw, generated
from rf_nco.rl_v2.fragments import inserted_fragments, intervene
from rf_nco.rl_v2.state import BridgeSearch, SearchState


REG = json.loads(Path('configs/hat_rl_v3_rank_prior.json').read_text())


class ResidualRank(nn.Module):
    def __init__(self,seed=None):
        super().__init__()
        self.base=model_for('supervised',seed) if seed is not None else Policy()
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.correction=nn.Sequential(nn.Linear(13,32),nn.Tanh(),nn.Linear(32,1))
        nn.init.zeros_(self.correction[-1].weight)
        nn.init.zeros_(self.correction[-1].bias)
        self.value=nn.Sequential(nn.Linear(13,32),nn.Tanh(),nn.Linear(32,1))

    def observe(self,offers):
        raw=self.base.features(offers)
        x=(raw-self.base.center)/self.base.scale
        gap=torch.tensor([p['margin'] for p in offers])
        # Both incumbent opportunity and an explicit zero-gain continuation
        # enter the same distribution. The certified lower bound alone prunes.
        prior=torch.cat((torch.zeros(1),(gap-.5*raw[:,-1])))
        prior=(prior-prior.mean())/prior.std(unbiased=False).clamp_min(.03)
        return torch.cat((torch.zeros_like(x[:1]),x)),prior

    def forward(self,x,prior):
        return Categorical(logits=prior+self.correction(x).flatten()),self.value(x.mean(0)).squeeze()


@lru_cache(maxsize=3)
def load_snap(n,k):
    return cloudpickle.loads(gzip.decompress((ARCHIVE/f'{n:02}-{k}.pkl.gz').read_bytes()))


def draw(state,rng):
    group,offers=inserted_fragments(state,rng)
    return group,[p for p in offers if p['margin']>1e-8]


def fit(seed):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng=Random(seed+991)
    model=ResidualRank(seed)
    opt=torch.optim.Adam((p for p in model.parameters() if p.requires_grad),lr=.001)
    start=perf_counter()
    history=[]
    worker=AssemblyWorker()
    try:
        worker.start()
        for epoch in range(REG['training_updates']):
            traces=[]
            for _ in range(REG['batch']):
                n,k=rng.randrange(SPEC['train_instances']),rng.randrange(5)
                snap=load_snap(n,k)
                state=SearchState.restore(snap)
                for trial in range(8):
                    group,offers=draw(state,rng)
                    if offers:
                        break
                if not offers:
                    history.append(dict(epoch=epoch,case=n,stage=k,status='empty-support'))
                    continue
                with torch.no_grad():
                    x,prior=model.observe(offers)
                    dist,v=model(x,prior)
                    action=dist.sample()
                    old=dist.log_prob(action)
                pick=int(action)
                result=branch(snap,worker,group,offers[pick-1] if pick else None,.4)
                reward=100*(snap.value-result['objective'])/snap.value
                traces.append((x,prior,action,old,v,torch.tensor(reward)))
                history.append(dict(epoch=epoch,case=n,stage=k,status=result['status'],selected=pick,
                                    draws=trial+1,count=len(offers),objective=result['objective'],reward=reward))
            if not traces:
                continue
            targets=torch.stack([r[-1] for r in traces])
            adv=targets-torch.stack([r[-2] for r in traces])
            adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(.01)
            for _ in range(3):
                losses=[]
                for a,(x,prior,action,old,_,reward) in zip(adv,traces):
                    d,value=model(x,prior)
                    ratio=(d.log_prob(action)-old).exp()
                    losses.append(-torch.min(ratio*a,ratio.clamp(.8,1.2)*a)+
                                  .25*((value-reward)/targets.std(unbiased=False).clamp_min(.05)).square())
                opt.zero_grad()
                torch.stack(losses).mean().backward()
                nn.utils.clip_grad_norm_(model.parameters(),.5)
                opt.step()
    finally:
        worker.close()
    torch.save(model.state_dict(),OUT/f'prior-ppo-{seed}.pt')
    (OUT/f'prior-fit-{seed}.json').write_text(json.dumps(dict(worker_s=perf_counter()-start,history=history)))


def propose(fork,actor,rng,switch):
    events=[]
    for _ in range(12):
        if perf_counter()>=switch:
            break
        group,offers=draw(fork,rng)
        if not offers:
            continue
        if actor is None:
            pick=1+max(range(len(offers)),key=lambda i:offers[i]['margin'])
        else:
            with torch.no_grad():
                d,_=actor(*actor.observe(offers))
                pick=int(d.logits.argmax())
        if not pick:
            events.append('continue')
            break
        status,_=intervene(fork,group,offers[pick-1],switch)
        events.append(status)
    return events


def evaluate(n):
    torch.set_num_threads(1)
    start=perf_counter()
    seed=REG['fresh_namespace']+n
    inst=generated(NativeDraw(seed,(80,160,320)[n%3],('ordinary','intensive','no_charge')[(n//3)%3],
                              ('uniform','mixed','clustered')[(n+n//3)%3],bool(n%2)))
    state=SearchState(BridgeSearch(inst,seed),(300.,))
    worker=AssemblyWorker()
    results=[]
    try:
        worker.start()
        end=state.started+REG['source_seconds']
        state.advance(worker,until=end,deadline=end)
        snap=state.snapshot()
        for fit_seed in REG['seeds']:
            warm=ResidualRank(fit_seed)
            model=ResidualRank(fit_seed)
            model.load_state_dict(torch.load(OUT/f'prior-ppo-{fit_seed}.pt',weights_only=True))
            arms=REG['arms'].copy()
            Random(seed+fit_seed).shuffle(arms)
            for arm in arms:
                now=perf_counter()
                fork=SearchState.restore(snap,now=now)
                rng=Random(seed+fit_seed)
                cut=REG['residual_seconds']
                switch=now+.45*cut
                events=[]
                if arm!='continue':
                    actor = {'analytical':None,'warm':warm,'ppo':model}[arm]
                    events = propose(fork,actor,rng,switch)
                fork.advance(worker,until=now+cut-.012,deadline=now+cut-.012)
                elapsed=perf_counter()-now
                evidence=checked_cover(inst,fork.best,fork.value,max(0.,fork.history[-1][0]-snap.elapsed),cut)
                results.append(dict(arm=arm,seed=fit_seed,events=events,elapsed=elapsed,verified=evidence))
    finally:
        worker.close()
    raw=json.dumps(dict(case=n,seed=seed,fingerprint=inst.fingerprint(),source=snap.value,
                        worker_s=perf_counter()-start,results=results),allow_nan=False)
    (OUT/f'prior-dev-{n:02}.json.gz').write_bytes(gzip.compress(raw.encode(),mtime=0))


if __name__=='__main__':
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    for func,jobs,width in ((fit,REG['seeds'],3),(evaluate,range(REG['fresh_instances']),5)):
        with ProcessPoolExecutor(width) as pool:
            for future in as_completed([pool.submit(func,j) for j in jobs]):
                future.result()
                print(func.__name__,'complete',flush=True)
