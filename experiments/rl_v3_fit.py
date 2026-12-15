"""Train fragment routing policies on physically evaluated partition trajectories."""

from copy import deepcopy
import gzip
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from experiments.rl_v3_experience import OUT, SPEC
from experiments.rl_v2_replay_analysis import paired_interval


def network(width, output):
    return nn.Sequential(nn.Linear(width,48),nn.Tanh(),nn.Linear(48,32),nn.Tanh(),nn.Linear(32,output))


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = network(13,32)
        self.macro = network(32,2)
        self.rank = nn.Linear(32,1)
        self.micro = nn.ModuleList(network(32,4) for _ in range(3))
        self.critic = network(32,1)
        self.residual = network(6,1)
        self.register_buffer('center',torch.zeros(13))
        self.register_buffer('scale',torch.ones(13))

    def features(self, proposals):
        with torch.no_grad():
            rows = [r for p in proposals for r in p['routes']]
            predicted = self.residual(torch.tensor(rows,dtype=torch.float32)).flatten().clamp_min(0)
            pieces = predicted.split([len(p['routes']) for p in proposals])
        return torch.tensor([[*p['features'], float(v.sum())] for p,v in zip(proposals,pieces)])

    def forward(self,x,dest,*,actions=None,greedy=False):
        h = self.encoder((x-self.center)/self.scale)
        active = torch.ones_like(dest[:,:,0],dtype=torch.bool)
        pooled = h.mean(dim=1)
        op_dist = Categorical(logits=self.macro(pooled))
        macro = (actions[:,0] if actions is not None else
                 op_dist.logits.argmax(-1) if greedy else op_dist.sample())
        seq,logs,values = [macro],[op_dist.log_prob(macro)],[self.critic(pooled).squeeze(-1)]
        for step,head in enumerate(self.micro):
            pooled = (h*active.unsqueeze(-1)).sum(1)/active.sum(1,keepdim=True)
            compatible = active.unsqueeze(-1) & (dest[:,:,step,None]==torch.arange(4))
            logits = self.rank(h).expand(-1,-1,4).masked_fill(~compatible,-1e9).amax(1)+head(pooled)
            dist = Categorical(logits=logits)
            choice = (actions[:,step+1] if actions is not None else
                      dist.logits.argmax(-1) if greedy else dist.sample())
            active = active & (dest[:,:,step]==choice[:,None])
            seq.append(choice)
            logs.append(dist.log_prob(choice)*macro)
            values.append(self.critic(pooled).squeeze(-1))
        pick = (active.long().argmax(1)+1)*macro
        return pick,torch.stack(seq,1),torch.stack(logs,1),torch.stack(values,1)


def data():
    cases = []
    for path in sorted(OUT.glob('case-*.json.gz')):
        cases.append(json.loads(gzip.decompress(path.read_bytes())))
    if len(cases)!=SPEC['instances']:
        raise ValueError('Incomplete experience library')
    return [(case['index'],s) for case in cases for s in case['states']]


def tensors(model, data):
    x = torch.stack([model.features(s['candidates']) for _,s in data])
    dest = torch.tensor([[p['dest'] for p in s['candidates']] for _,s in data])
    rewards = torch.tensor([[100*(s['source']-b['objective'])/s['source'] for b in s['branches']] for _,s in data])
    return x,dest,rewards


def update(model,opt,x,dest,seq,old,values,returns,myopic=False):
    mask = torch.cat((torch.ones_like(seq[:,:1]),seq[:,:1].expand(-1,3)),dim=1).bool()
    targets = returns[:,None].expand_as(old).clone()
    if myopic:
        targets[:,:3] = 0.
        targets[:,0] = torch.where(seq[:,0]==0,returns,0.)
    advantage = (targets-values)[mask]
    advantage = (advantage-advantage.mean())/advantage.std(unbiased=False).clamp_min(.001)
    for _ in range(3):
        _,_,logp,v = model(x,dest,actions=seq)
        ratio = (logp-old)[mask].exp()
        actor = -torch.minimum(ratio*advantage,ratio.clamp(.8,1.2)*advantage).mean()
        error = (v-targets)[mask]/targets[mask].std(unbiased=False).clamp_min(.05)
        loss = actor+.25*error.square().mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(),.5,error_if_nonfinite=True)
        opt.step()
    return float(loss.detach())


def train(seed, rows, hindsight):
    torch.manual_seed(seed)
    train_n = sum(case<SPEC['train_instances'] for case,_ in rows)
    base = Policy()
    labels = [(f,y) for _,s in rows[:train_n] for f,y in s['route_labels'] if np.isfinite(y)]
    route_x = torch.tensor([f for f,_ in labels])
    route_y = torch.tensor([y for _,y in labels])
    opt = torch.optim.Adam(base.residual.parameters(),lr=.002)
    for _ in range(360):
        ix = torch.randint(len(labels),(128,))
        loss = (base.residual(route_x[ix]).flatten()-route_y[ix]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    test_routes = [(f,y) for _,s in rows[train_n:] for f,y in s['route_labels'] if np.isfinite(y)]
    with torch.no_grad():
        yt = torch.tensor([y for _,y in test_routes])
        residual = base.residual(torch.tensor([f for f,_ in test_routes])).flatten().clamp_min(0)
        mae = float((yt-residual).abs().mean())
    x,dest,reward = tensors(base,rows)
    base.center.copy_(x[:train_n].mean((0,1)))
    base.scale.copy_(x[:train_n].flatten(0,1).std(0).clamp_min(.01))
    cf = reward-reward[:,:1]
    opt = torch.optim.Adam(base.parameters(),lr=.001)
    if hindsight:
        examples = torch.stack([base.features(row['pair']) for row in hindsight])
        for _ in range(80):
            ix = torch.randint(len(examples),(48,))
            quality = base.rank(base.encoder((examples[ix]-base.center)/base.scale)).squeeze(-1)
            loss = nn.functional.softplus(quality[:,0]-quality[:,1]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    for _ in range(240):
        ix = torch.randint(train_n,(48,))
        h = base.encoder((x[ix]-base.center)/base.scale)
        predictions = base.rank(h).squeeze(-1)
        target = cf[ix,1:]
        best = cf[ix].argmax(1)
        seq = torch.cat(((best>0).long()[:,None],dest[ix,(best-1).clamp_min(0)]),1)
        _,_,logp,_ = base(x[ix],dest[ix],actions=seq)
        loss = (predictions-target).square().mean()-.10*logp.sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    models = {'supervised':base}
    log = {}
    for arm in ('myopic','ppo'):
        torch.manual_seed(seed+19)
        model = deepcopy(base)
        opt = torch.optim.Adam(model.parameters(),lr=.00035)
        trajectory = []
        for _ in range(SPEC['updates_per_fit']):
            ix = torch.randint(train_n,(SPEC['batch_episodes'],))
            with torch.no_grad():
                pick,seq,old,v = model(x[ix],dest[ix])
                ret = reward[ix,pick]
            loss = update(model,opt,x[ix],dest[ix],seq,old,v,ret,myopic=arm=='myopic')
            trajectory.append([float(ret.mean()),float(pick.bool().float().mean()),loss])
        models[arm] = model
        log[arm] = trajectory
    scores = {}
    outcomes = {}
    with torch.no_grad():
        for arm in ('analytical','bandit',*models):
            if arm=='analytical':
                pick = torch.tensor([1+np.argmax([p['margin'] for p in s['candidates']]) for _,s in rows])
            elif arm=='bandit':
                q = base.rank(base.encoder((x-base.center)/base.scale)).squeeze(-1)
                pick = torch.cat((torch.zeros(len(q),1),q),1).argmax(1)
            else:
                pick,*_ = models[arm](x,dest,greedy=True)
            gains = cf[torch.arange(len(rows)),pick]
            outcomes[arm] = gains[train_n:].tolist()
            scores[arm] = paired_interval({str(k): [float(gains[j]) for j,(n,_) in enumerate(rows) if n==k]
                                           for k in range(SPEC['train_instances'],SPEC['instances'])})
    for arm,m in models.items():
        torch.save(m.state_dict(),OUT/f'{arm}-{seed}.pt')
    return dict(seed=seed,training_trace=log,scores=scores,development_gains=outcomes,hindsight_pairs=len(hindsight),
                held_out_route_mae_h=mae,zero_residual_mae_h=float(yt.abs().mean()))


if __name__=='__main__':
    torch.set_num_threads(1)
    start = perf_counter()
    rows = data()
    from experiments.rl_v3_hindsight import mine
    hindsight = mine()
    for seed in SPEC['fit_seeds']:
        report = train(seed,rows,hindsight)
        (OUT/f'fit-{seed}.json').write_text(json.dumps(report,allow_nan=False))
        print(seed,report['scores']['ppo'],flush=True)
    (OUT/'fit-time.json').write_text(json.dumps({'worker_s':perf_counter()-start}))
