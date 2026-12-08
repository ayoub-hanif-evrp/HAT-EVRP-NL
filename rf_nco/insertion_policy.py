"""One insertion policy with scalar, forward and bidirectional observations."""

from dataclasses import dataclass
from functools import lru_cache
from math import fsum, log
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from . import _pwl
from .bidirectional import Bidirectional
from .charging import Status
from .insertion import BudgetExhausted, Insertion, Route
from .policy import Features, STATIC, attainable
from .validate import TIME_TOL_H, validate_route, validate_solution


MODES = ("scalar", "forward", "bidirectional")
ACTION_FEATURES = 12


@dataclass(frozen=True, slots=True)
class Gap:
    route: int
    k: int
    left: int
    right: int
    early: float
    late: float
    load: float
    old_h: float


@dataclass(frozen=True, slots=True)
class Placement:
    customer: int
    gap: Gap
    optimistic: float

    @property
    def key(self):
        return self.customer,self.gap.route,self.gap.k


class InsertionProblem:
    def __init__(self, instance, config):
        self.i=instance
        self.config=config
        self.evaluator=Insertion(instance)
        self.resources=Bidirectional(instance,forward=self.evaluator.engine)
        self.features=Features(instance)
        self.H,self.B=instance.horizon_h,instance.battery_kwh
        self.capacity=instance.payload_kg
        self.tokens=config["model"]["tokens"]
        self.route_gaps=lru_cache(maxsize=512)(self._route_gaps)
        self.front_tokens=lru_cache(maxsize=1024)(self._front_tokens)
        self.rear_tokens=lru_cache(maxsize=1024)(self._rear_tokens)
        self.clock=np.asarray(instance.travel_h)
        self.draw=np.asarray(instance.energy_kwh)
        self.service=np.asarray([n.service_h for n in instance.nodes])
        self.start,self.latest=np.asarray([n.window_h or (0.,self.H) for n in instance.nodes]).T
        self.loads=np.asarray([n.demand_kg for n in instance.nodes])

    def _route_gaps(self, order):
        edge = (0,*order,0)
        elapsed = [0.]
        for j,k in zip(edge,edge[1:-1]):
            elapsed.append(max(self.start[k],elapsed[-1]+self.clock[j,k])+self.service[k])
        latest = [self.H]
        for j,k in zip(reversed(edge[1:-1]),reversed(edge[2:])):
            latest.append(min(self.latest[j],latest[-1]-self.clock[j,k]-self.service[j]))
        return tuple(zip(edge[:-1],edge[1:],elapsed,reversed(latest),strict=True))

    def menu(self, plans, remaining, *, size=None):
        gaps = [Gap(r,k,left,right,early,late,route.load_kg,route.plan.duration_h)
                for r,route in enumerate(plans) for k,(left,right,early,late) in enumerate(self.route_gaps(route.order))]
        if len(plans) < self.evaluator.slots:
            gaps.append(Gap(len(plans),0,0,0,0.,self.H,0.,0.))
        if not gaps or not remaining:
            return []
        ids=np.asarray(sorted(remaining))
        left,right,early,late,load=np.asarray([(g.left,g.right,g.early,g.late,g.load) for g in gaps]).T
        left,right=left.astype(int),right.astype(int)
        prev=self.clock[left[None,:],ids[:,None]]
        nxt=self.clock[ids[:,None],right[None,:]]
        start=np.maximum(self.start[ids,None],early[None,:]+prev)
        due=np.minimum(self.latest[ids,None],late[None,:]-nxt-self.service[ids,None])
        feasible=(start<=due+TIME_TOL_H)&(self.loads[ids,None]+load[None,:]<=self.capacity)
        increment=prev+nxt-self.clock[left,right][None,:]+self.service[ids,None]
        increment[:, np.asarray([gap.route==len(plans) for gap in gaps])] += self.i.vehicle_cost_h
        rank=np.argsort(np.where(feasible,increment,np.inf),axis=1,kind="stable")
        k=min(rank.shape[1],self.config["actions"]["gaps_per_customer"])
        # Preserve one candidate per remaining customer before allocating spare menu slots.
        limit=size or self.config["actions"]["prediction_menu"]
        out=[]
        for pos in range(k):
            indices=[(row,col) for row,col in enumerate(rank[:,pos]) if feasible[row,col]]
            indices.sort(key=lambda pair: (increment[pair],ids[pair[0]]))
            for row,col in indices[:max(0,limit-len(out))]:
                out.append(Placement(int(ids[row]),gaps[col],float(increment[row,col])))
            if len(out)>=limit:
                break
        return out

    def _front_tokens(self, prefix):
        status, front, reason=self.resources.forward_prefix(prefix)
        if status!=Status.FEASIBLE:
            raise ValueError((self.i.name,prefix,status,reason))
        resource=attainable(self.i,SimpleNamespace(frontier=front),count=self.tokens)
        return [(t/self.H,q/self.B) for t,q in resource]

    def _rear_tokens(self, suffix):
        right=suffix[0] if suffix else 0
        if right==0:
            return [(1.,0.)]
        status,pieces,reason=self.resources.backward_pieces(suffix[1:],right)
        if status!=Status.FEASIBLE:
            raise ValueError((self.i.name,suffix,status,reason))
        bound=max(p.hi for p in pieces)
        sample=list(dict.fromkeys((bound,0.,*[p.hi for p in pieces], *np.linspace(0,bound,self.tokens+1))))[:self.tokens]
        values=[]
        for z in sample:
            piece=_pwl.at(pieces,z)
            if piece is None:
                continue
            late=min(self.latest[right],self.H-piece.at(z)-self.service[right])
            if late+TIME_TOL_H>=self.start[right]:
                values.append((late/self.H,(self.B-z)/self.B))
        return values

    def observations(self,plans,menu,mode):
        if mode not in (*MODES,"all"):
            raise ValueError("Unknown observation mode")
        shape=(len(menu),self.tokens,2)
        forward,back=np.zeros(shape,np.float32),np.zeros(shape,np.float32)
        fm,bm=np.zeros(shape[:2],bool),np.zeros(shape[:2],bool)
        actions=np.zeros((len(menu),3),np.int64)
        dense=np.zeros((len(menu),ACTION_FEATURES),np.float32)
        scalar=np.zeros((len(menu),2),np.float32)
        checks={}
        for c,move in enumerate(menu):
            j=move.customer
            g=move.gap
            route=plans[g.route].order if g.route<len(plans) else ()
            if g.k==0:
                t,q=0.,self.B
            else:
                if g.route not in checks:
                    path=plans[g.route].plan.stops
                    physical=validate_route(self.i,path,order=route)
                    checks[g.route]={s.node:(physical.departure_h[n],physical.departure_kwh[n])
                                     for n,s in enumerate(path) if s.node in self.i.customers}
                t,q=checks[g.route][g.left]
            scalar[c]=t/self.H,q/self.B
            fs=[scalar[c]] if mode=="scalar" else self.front_tokens(route[:g.k])
            bs=self.rear_tokens(route[g.k:]) if mode in ("bidirectional","all") else [(g.late/self.H,0.)]
            # If the exact suffix is only at a numerical boundary, keep its analytical clock as one observed token.
            bs=bs or [(g.late/self.H,0.)]
            forward[c,:len(fs)],fm[c,:len(fs)]=fs,True
            back[c,:len(bs)],bm[c,:len(bs)]=bs,True
            actions[c]=(j,g.left,g.right)
            dense[c]=(self.clock[g.left,j]/self.H,self.clock[j,g.right]/self.H,
                      self.draw[g.left,j]/self.B,self.draw[j,g.right]/self.B,
                      self.start[j]/self.H,self.latest[j]/self.H,self.service[j]/self.H,
                      g.late/self.H,g.load/self.capacity,g.old_h/self.H,move.optimistic/self.H,
                      float(g.route==len(plans)))
        return actions,dense,forward,fm,back,bm,scalar


class InsertionPolicy(nn.Module):
    def __init__(self,settings):
        super().__init__()
        width=settings["width"]
        self.static=nn.Linear(STATIC,width)
        self.kind=nn.Embedding(3,width)
        block=nn.TransformerEncoderLayer(width,settings["heads"],settings["ff_width"],dropout=0.,
                                         batch_first=True,norm_first=True,activation="gelu")
        self.encoder=nn.TransformerEncoder(block,settings["layers"],enable_nested_tensor=False)
        self.query=nn.Linear(3*width+ACTION_FEATURES,width)
        self.pair=nn.Sequential(nn.Linear(8,width),nn.GELU(),nn.Linear(width,width))
        self.bias=nn.Sequential(nn.Linear(8,16),nn.GELU(),nn.Linear(16,1))
        self.output=nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,1))

    def encode(self, static, kind, nodes):
        return self.encoder(self.static(static)+self.kind(kind),src_key_padding_mask=~nodes)

    def score(self, encoded, action, dense, forward, fm, back, bm, legal):
        batch=torch.arange(encoded.shape[0],device=encoded.device)[:,None,None]
        feature=encoded[batch,action].flatten(-2)
        query=self.query(torch.cat((feature,dense),dim=-1))
        t,q=forward.unbind(-1)
        late,required=back.unbind(-1)
        start=torch.maximum(t+dense[...,0,None],dense[...,4,None])
        arrival=start+dense[...,6,None]+dense[...,1,None]
        energy=q-dense[...,2,None]-dense[...,3,None]
        t,q,late,required,slack,adequacy,customer,range_margin=torch.broadcast_tensors(
            t[...,None],q[...,None],late[:,:,None,:],required[:,:,None,:],
            late[:,:,None,:]-arrival[...,None],energy[...,None]-required[:,:,None,:],
            (dense[...,5,None]-start)[...,None], (q-dense[...,2,None])[...,None])
        pair=torch.stack((t,q,late,required,slack,adequacy,customer,range_margin),dim=-1)
        token=self.pair(pair)
        logits=(token*query[:,:,None,None,:]).sum(-1)/(query.shape[-1]**.5)+self.bias(pair).squeeze(-1)
        mask=fm[...,None]&bm[:,:,None,:]
        logits=logits.masked_fill(~mask,-1e4).flatten(-2).softmax(-1).reshape_as(logits)
        pooled=(logits[...,None]*token).sum(dim=(2,3))
        return self.output(torch.cat((query,pooled),dim=-1)).squeeze(-1).masked_fill(~legal,-1e4)


def view(observation,mode):
    action,dense,front,fm,back,bm,scalar=observation
    if mode=="scalar":
        front=scalar[:,None,:]
        fm=np.ones(front.shape[:2],bool)
    if mode!="bidirectional":
        back=np.stack((dense[:,7],np.zeros(len(dense),np.float32)),axis=-1)[:,None,:]
        bm=np.ones(back.shape[:2],bool)
    return action,dense,front,fm,back,bm


@torch.inference_mode()
def construct(problem, model, mode, *, wall_s, initial=(), observe=None, exploration=None):
    started=perf_counter()
    deadline=started+wall_s
    i=problem.i
    try:
        plans=problem.evaluator.seed(initial,deadline)
    except BudgetExhausted:
        return dict(status="TIMEOUT",covered=0,wall_s=perf_counter()-started)
    pending=set(i.customers).difference(*(p.order for p in plans))
    device=next(model.parameters()).device
    encode=lambda data: torch.as_tensor(data,device=device)[None]
    f=problem.features
    embedding=model.encode(encode(f.static),encode(f.kind),torch.ones((1,f.n),dtype=torch.bool,device=device))
    trace=[]
    counters={"attempted":0,"proven_infeasible":0,"menu_actions":0,"rounds":0}
    status="NO_PLACEMENT"
    while pending:
        if perf_counter()>=deadline:
            status="TIMEOUT"
            break
        moves=problem.menu(plans,pending)
        if not moves:
            break
        counters["rounds"]+=1
        counters["menu_actions"]+=len(moves)
        data=view(problem.observations(plans,moves,mode),mode)
        scores=model.score(embedding,*(encode(x) for x in data),torch.ones((1,len(moves)),dtype=torch.bool,device=device))[0]
        ranked=scores.argsort(descending=True,stable=True).tolist()
        if exploration is not None:
            rng,temperature,count=exploration
            head=ranked[:count]
            measured=scores[head].tolist()
            rank={action:value-temperature*log(-log(max(1e-12,rng.random()))) for action,value in zip(head,measured,strict=True)}
            ranked[:len(head)]=sorted(head,key=rank.__getitem__,reverse=True)
        if observe is not None:
            observe(tuple(p.order for p in plans),tuple(moves[k].key for k in ranked[:8]))
        selected=None
        for index in ranked[:problem.config["actions"]["attempts_per_decision"]]:
            move=moves[index]
            j,r,k=move.key
            old=plans[r].order if r<len(plans) else ()
            order=(*old[:k],j,*old[k:])
            counters["attempted"]+=1
            price=problem.evaluator.engine.solve(order,deadline=deadline)
            if price.status==Status.ERROR:
                raise RuntimeError(price.reason)
            if price.status==Status.TIMEOUT:
                status="TIMEOUT"
                break
            if price.status==Status.FEASIBLE:
                selected=Route(order,price,fsum(i.nodes[j].demand_kg for j in order))
                break
            counters["proven_infeasible"]+=1
        if selected is None:
            break
        if r==len(plans):
            plans.append(selected)
        else:
            plans[r]=selected
        pending.remove(j)
        trace.append((j,r,k))
    result=validate_solution(i,[r.plan.stops for r in plans]) if not pending else None
    return dict(status="FEASIBLE" if result else status,covered=len(i.customers)-len(pending),
                objective_h=result.objective_h if result else None,charge_h=result.charge_h if result else None,
                wait_h=result.wait_h if result else None,vehicles=len(plans),wall_s=perf_counter()-started,
                orders=[r.order for r in plans],trace=trace,effort=counters,
                stops=[[(s.node,s.charge_kwh) for s in r.plan.stops] for r in plans] if result else None)
