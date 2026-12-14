"""Factorized deep policy over operators, targets, efforts and deferred chain steps."""

from math import sqrt

import numpy as np
import torch
from torch import nn

from ..rl_policy import Attention
from .features import CONTEXT, EDGE_GENERIC, EDGE_WIDTH, EFFORTS, OPERATORS, ROW_GENERIC, ROW_WIDTH


def pack_menus(menus, device='cpu'):
    count, width = len(menus), max(len(menu.targets) for menu in menus)
    rows = np.zeros((count, width, ROW_WIDTH), dtype=np.float32)
    edges = np.zeros((count, width, width, EDGE_WIDTH), dtype=np.float32)
    groups = np.full((count, width), -1, dtype=np.int64)
    effort = np.zeros((count, width, EFFORTS), dtype=bool)
    contexts = np.stack([menu.context for menu in menus])
    for j, menu in enumerate(menus):
        n = len(menu.targets)
        rows[j, :n], edges[j, :n, :n] = menu.rows, menu.edges
        groups[j, :n], effort[j, :n] = menu.operators, menu.efforts
    return tuple(torch.as_tensor(x, device=device) for x in (rows, edges, contexts, groups, effort))


def choose(logits, legal, forced, *, greedy, generator):
    if not torch.all(legal.any(1)):
        raise ValueError('A categorical policy head has no valid actions')
    lp = logits.masked_fill(~legal, -torch.inf).log_softmax(dim=1)
    distribution = lp.exp()
    row = torch.arange(len(logits), device=logits.device)
    if forced is None:
        action = lp.argmax(1) if greedy else torch.multinomial(distribution, 1, generator=generator).squeeze(1)
    else:
        action = forced
        if torch.any((action < 0) | (action >= logits.size(1))) or not torch.all(legal[row, action]):
            raise ValueError('The recorded action violates the stored policy mask')
    entropy = -(distribution * lp.masked_fill(~legal, 0.)).sum(1)
    return action, lp[row, action], entropy


class EjectionActorCritic(nn.Module):
    def __init__(self, *, descriptor_masked=False, width=64):
        super().__init__()
        self.descriptor_masked = descriptor_masked
        self.embedding = nn.Linear(ROW_WIDTH, width)
        self.status = nn.Sequential(nn.Linear(CONTEXT, width), nn.LayerNorm(width), nn.Tanh())
        self.operator = nn.Embedding(len(OPERATORS), width)
        self.layer = Attention(width, 4)
        self.group_score = nn.Linear(3 * width, 1)
        self.target_key = nn.Linear(width, width, bias=False)
        self.target_query = nn.Linear(3 * width, width)
        self.effort = nn.Sequential(nn.Linear(3 * width, width), nn.Tanh(), nn.Linear(width, EFFORTS))
        self.value = nn.Sequential(nn.Linear(2 * width, width), nn.Tanh(), nn.Linear(width, 1))

    def encode(self, inputs):
        rows, edges, context, groups, effort = inputs
        if self.descriptor_masked:
            rows = torch.cat((rows[..., :ROW_GENERIC], torch.zeros_like(rows[..., ROW_GENERIC:])), -1)
            edges = torch.cat((edges[..., :EDGE_GENERIC], torch.zeros_like(edges[..., EDGE_GENERIC:])), -1)
            context = torch.cat((context[:, :14], torch.zeros_like(context[:, 14:15]), context[:, 15:]), -1)
        valid = groups >= 0
        h = self.status(context)
        x = self.embedding(rows) + self.operator(groups.clamp(min=0))
        x = self.layer(x, edges, valid)
        avg = (x * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        value = self.value(torch.cat((avg, h), -1)).squeeze(-1)
        membership = (groups[..., None] == torch.arange(len(OPERATORS), device=groups.device)).to(x.dtype)
        counts = membership.sum(1)
        op_mean = membership.transpose(1, 2) @ x / counts[..., None].clamp(min=1)
        all_ops = self.operator.weight[None].expand(x.size(0), -1, -1)
        logits = self.group_score(torch.cat((op_mean, all_ops, h[:, None].expand_as(all_ops)), -1)).squeeze(-1)
        return x, h, avg, value, counts > 0, logits

    def forward(self, inputs, actions=None, *, greedy=False, generator=None):
        _, _, _, groups, efforts = inputs
        x, context, avg, value, op_mask, logits = self.encode(inputs)
        chosen_op, op_logp, op_entropy = choose(logits, op_mask, None if actions is None else actions[:, 0],
                                                 greedy=greedy, generator=generator)
        op = self.operator(chosen_op)
        query = self.target_query(torch.cat((context, avg, op), -1))
        target_scores = (self.target_key(x) * query[:, None]).sum(-1) / sqrt(x.size(-1))
        target, target_logp, target_entropy = choose(target_scores, groups == chosen_op[:, None],
                                                      None if actions is None else actions[:, 1],
                                                      greedy=greedy, generator=generator)
        row = torch.arange(len(groups), device=groups.device)
        intensity = self.effort(torch.cat((x[row, target], context, op), -1))
        effort, effort_logp, effort_entropy = choose(intensity, efforts[row, target],
                                                      None if actions is None else actions[:, 2],
                                                      greedy=greedy, generator=generator)
        return (torch.stack((chosen_op, target, effort), 1),
                op_logp + target_logp + effort_logp, op_entropy + target_entropy + effort_entropy, value)

    def pointer_log_probabilities(self, inputs, operator):
        """Score a single legal pointer menu without sampling an action."""
        x, context, avg, _, _, _ = self.encode(inputs)
        group = inputs[3]
        op = self.operator.weight[operator].expand(x.size(0), -1)
        query = self.target_query(torch.cat((context, avg, op), -1))
        scores = (self.target_key(x) * query[:, None]).sum(-1) / sqrt(x.size(-1))
        return scores.masked_fill(group != operator, -torch.inf).log_softmax(1)
