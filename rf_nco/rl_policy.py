"""Edge-biased attention and a joint route-group pointer likelihood."""

from math import sqrt

import numpy as np
import torch
from torch import nn

from .rl_group import EDGE_GENERIC, EDGE_WIDTH, GLOBAL_WIDTH, MAX_ROUTES, ROUTE_GENERIC, ROUTE_WIDTH, legal_group_cap


def batch(observations, device='cpu'):
    size = max(len(o[3]) for o in observations)
    count = len(observations)
    route = np.zeros((count,size,ROUTE_WIDTH),dtype=np.float32)
    edge = np.zeros((count,size,size,EDGE_WIDTH),dtype=np.float32)
    context = np.zeros((count,GLOBAL_WIDTH),dtype=np.float32)
    lengths = np.zeros((count,size),dtype=np.int64)
    caps = np.zeros(count,dtype=np.int64)
    for j,(r,e,c,l) in enumerate(observations):
        n = len(l)
        route[j,:n],edge[j,:n,:n],context[j],lengths[j,:n] = r,e,c,l
        caps[j] = legal_group_cap(l)
    return tuple(torch.as_tensor(x,device=device) for x in (route,edge,context,lengths,caps))


class Attention(nn.Module):
    def __init__(self,width,heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width,3*width)
        self.edge = nn.Linear(EDGE_WIDTH,heads,bias=False)
        self.out = nn.Linear(width,width)
        self.feed = nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))

    def forward(self,x,edge,valid):
        batch_size, rows, width = x.shape
        dim = width//self.heads
        q,k,v = self.qkv(self.norm(x)).view(batch_size,rows,3,self.heads,dim).permute(2,0,3,1,4)
        logits = (q@k.transpose(-2,-1))/sqrt(dim)+self.edge(edge).permute(0,3,1,2)
        weights = logits.masked_fill(~valid[:,None,None,:],-1e9).softmax(-1)
        x = x+self.out((weights@v).transpose(1,2).reshape(batch_size,rows,width))
        return x+self.feed(x)


class RoutePolicy(nn.Module):
    def __init__(self,mode='resource',width=64):
        super().__init__()
        if mode not in ('resource','blind','scalar'):
            raise ValueError(f'Unknown feature treatment {mode}')
        self.mode = mode
        self.enc = nn.Linear(ROUTE_WIDTH,width)
        self.global_enc = nn.Linear(GLOBAL_WIDTH,width)
        self.layers = nn.ModuleList(Attention(width,4) for _ in range(2))
        self.key = nn.Linear(width,width,bias=False)
        self.query = nn.Linear(3*width,width)
        self.pair_score = nn.Linear(EDGE_WIDTH,1,bias=False)
        self.stop = nn.Linear(width,1)
        self.value = nn.Sequential(nn.Linear(2*width,width),nn.Tanh(),nn.Linear(width,1))

    def encode(self,route,edge,context,lengths):
        valid = lengths>0
        if self.mode=='blind':
            route = torch.cat((route[...,:ROUTE_GENERIC],torch.zeros_like(route[...,ROUTE_GENERIC:])),dim=-1)
        if self.mode!='resource':
            keep = EDGE_GENERIC if self.mode=='blind' else EDGE_GENERIC+3
            edge = torch.cat((edge[...,:keep],torch.zeros_like(edge[...,keep:])),dim=-1)
        x = self.enc(route)
        for layer in self.layers:
            x = layer(x,edge,valid)
        pooled = (x*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
        context = self.global_enc(context)
        value = self.value(torch.cat((pooled,context),dim=-1)).squeeze(-1)
        return x,edge,pooled,context,value

    def forward(self,inputs,actions=None,*,greedy=False,generator=None):
        route,edge,context,lengths,cap = inputs
        x,edge,pooled,context,value = self.encode(route,edge,context,lengths)
        b,n,width = x.shape
        valid = lengths>0
        selected = torch.zeros_like(valid)
        active = torch.ones(b,dtype=torch.bool,device=x.device)
        logp,entropy = x.new_zeros(b),x.new_zeros(b)
        chosen = []
        key = self.key(x)
        affinity = self.pair_score(edge).squeeze(-1)
        row = torch.arange(b,device=x.device)
        if n<2:
            raise ValueError('A route-group decision requires at least two routes')
        for step in range(MAX_ROUTES):
            count = selected.sum(1).clamp(min=1)
            selected_mean = (x*selected.unsqueeze(-1)).sum(1)/count[:,None]
            query = self.query(torch.cat((pooled,context,selected_mean),dim=-1)).tanh()
            scores = (query[:,None,:]*key).sum(-1)/sqrt(width)
            scores = scores+(affinity*selected[:,None,:]).sum(-1)/count[:,None]
            room = cap-(lengths*selected).sum(1)
            legal = valid & ~selected & (lengths<=room[:,None]) & active[:,None]
            if step==0:
                distinct = ~torch.eye(n,dtype=torch.bool,device=x.device)[None,:,:]
                partners = (lengths[:,:,None]+lengths[:,None,:]<=cap[:,None,None]) & valid[:,None,:] & distinct
                legal = legal & partners.any(2)
            stop_legal = ~active if step<2 else torch.ones_like(active)
            mask = torch.cat((legal,stop_legal[:,None]),dim=1)
            logits = torch.cat((scores,self.stop(query)),dim=1).masked_fill(~mask,-1e9)
            lp = logits.log_softmax(dim=1)
            probabilities = lp.exp()
            if actions is None:
                move = lp.argmax(1) if greedy else torch.multinomial(probabilities,1,generator=generator).squeeze(1)
            else:
                recorded = actions[:,step]
                move = torch.where(recorded<0,n,recorded)
                if not torch.all(mask[row,move]):
                    raise ValueError('Recorded action is outside its frozen legal mask')
            logp = logp+lp[row,move]*active
            entropy = entropy-(probabilities*lp).sum(1)*active
            chosen.append(torch.where(active & (move<n),move,-1))
            active = active & (move<n)
            selected = selected | ((torch.arange(n,device=x.device)[None,:]==move[:,None]) & active[:,None])
        action = torch.stack(chosen,dim=1)
        return action,logp,entropy/selected.sum(1).clamp(min=1),value
