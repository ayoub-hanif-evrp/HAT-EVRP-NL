"""Counterfactual strategic supervision and physical PPO for short fragment insertions."""

from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

import cloudpickle
import torch
from torch import nn

from experiments.rl_v3_experience import ARCHIVE, OUT, SPEC, branch
from experiments.rl_v3_fit import update
from experiments.rl_v3_online import menu,model_for,physical_development
from rf_nco.montoya_assembly import AssemblyWorker
from rf_nco.rl_v2.state import SearchState

REG = json.loads(Path('configs/hat_rl_v3_insertion.json').read_text())


def fit(seed):
    start = perf_counter()
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = Random(seed)
    model = model_for('supervised',seed)
    for p in model.macro[-1].parameters():
        nn.init.zeros_(p)
    opt = torch.optim.Adam(model.parameters(),lr=.00018)
    worker = AssemblyWorker()
    records=[]
    try:
        worker.start()
        for epoch in range(REG['updates']):
            batch,labels = [],[]
            for _ in range(REG['states_per_update']):
                n,k=rng.randrange(SPEC['train_instances']),rng.randrange(5)
                snap=cloudpickle.loads(gzip.decompress((ARCHIVE/f'{n:02}-{k}.pkl.gz').read_bytes()))
                group,offers,x,dest=menu(model,SearchState.restore(snap),rng,insertion=True)
                with torch.no_grad():
                    picked,seq,old,v=model(x,dest)
                choices={'continue':0,'random':1+rng.randrange(len(offers)),
                         'analytical':1+max(range(len(offers)),key=lambda j:offers[j]['margin']),
                         'on-policy':int(picked)}
                names=list(choices)
                rng.shuffle(names)
                outcomes={}
                for name in names:
                    idx=choices[name]
                    outcomes[name]=branch(snap,worker,group,offers[idx-1] if idx else None,REG['branch_s'])
                raw=100*(snap.value-outcomes['on-policy']['objective'])/snap.value
                batch.append((x,dest,seq,old,v,torch.tensor([raw])))
                # Paired signed targets include failed branches. Keep terminal
                # PPO reward in its original objective units.
                for name in ('analytical','random'):
                    delta=100*(outcomes['continue']['objective']-outcomes[name]['objective'])/snap.value
                    labels.append((x,choices[name]-1,delta))
                records.append(dict(case=n,stage=k,epoch=epoch,choices=choices,source=snap.value,
                                    offers=offers,outcomes=outcomes))
            for size in sorted(set(s[0].shape[1] for s in batch)):
                data=[s for s in batch if s[0].shape[1]==size]
                update(model,opt,*[torch.cat(items) for items in zip(*data)])
            losses=[]
            for x,i,delta in labels:
                h=model.encoder((x-model.center)/model.scale)
                prediction=model.rank(h[:,i]).squeeze()
                losses.append(nn.functional.smooth_l1_loss(prediction,torch.tensor(delta)))
                if abs(delta)>1e-6:
                    losses.append(.1*nn.functional.cross_entropy(model.macro(h.mean(1)),torch.tensor([int(delta>0)])))
            opt.zero_grad()
            torch.stack(losses).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(),.5)
            opt.step()
    finally:
        worker.close()
    torch.save(model.state_dict(),OUT/f'insertion-ppo-{seed}.pt')
    record=dict(seed=seed,worker_s=perf_counter()-start,rows=records)
    (OUT/f'insertion-fit-{seed}.json.gz').write_bytes(gzip.compress(json.dumps(record).encode(),mtime=0))
    physical_development(seed,insertion=True)


if __name__=='__main__':
    for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
        os.environ[name]='1'
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(fit,REG['seeds']))
