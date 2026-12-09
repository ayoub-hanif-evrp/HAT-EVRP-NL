"""Matched candidate-conditioned policies for time and charge observations."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
import torch
from torch import nn

from .instance import Kind
from .validate import validate_prefix


STATIC = 25
DYNAMIC = 8
TOKEN = 6
COMPAT = 16
MODES = ("N-S", "N-E", "DC-RF")


@dataclass(slots=True)
class Observation:
    last: np.ndarray
    pending: np.ndarray
    legal: np.ndarray
    context: np.ndarray
    tokens: np.ndarray
    valid: np.ndarray
    compatibility: np.ndarray

    def tensors(self, device):
        return tuple(torch.as_tensor(getattr(self, field), device=device) for field in self.__slots__)


def attainable(instance, state, count=12):
    """Sample thresholds but expose only the actual energy of their witnesses."""
    f = state.frontier
    maximum = f.pieces[-1].hi
    neighbors = [(abs((b.time_hi-b.time_lo)/max(b.hi-b.lo, 1e-12)
                      -(a.time_hi-a.time_lo)/max(a.hi-a.lo, 1e-12)), a.hi)
                 for a, b in zip(f.pieces, f.pieces[1:])]
    uniform = np.linspace(0, maximum, max(2, (count+2)//2))[1:-1]
    limits = [0.0, maximum, *uniform, *(q for _, q in sorted(neighbors, reverse=True)),
              *np.linspace(0, maximum, count+1)[1:-1]]
    tokens = []
    used = set()
    for threshold in limits:
        witness = f.witness(float(threshold))
        if witness is None:
            continue
        elapsed = f.minimum_time(float(threshold))
        actual = witness[1]
        key = round(elapsed, 10), round(actual, 8)
        if key in used:
            continue
        used.add(key)
        tokens.append((elapsed, actual))
        if len(tokens) == count:
            break
    if not tokens:
        raise ValueError("A reachable state has no attainable witness")
    return tokens


def scalar(instance, state, mode):
    f = state.frontier
    targets = (0.0,) if mode == "N-S" else (0.0, f.pieces[-1].hi)
    if mode == "N-S" and state.closure is not None:
        last = max(index for index, s in enumerate(state.closure.stops) if s.node == f.order[-1])
        checked = validate_prefix(instance, state.closure.stops[:last+1], order=f.order)
        return [(checked.departure_h[-1], checked.departure_kwh[-1])]
    return list(dict.fromkeys((f.minimum_time(q), f.witness(q)[1]) for q in targets))


class Features:
    def __init__(self, instance, station_options=3):
        self.i = i = instance
        self.n = len(i.nodes)
        self.battery, self.horizon = i.battery_kwh, i.horizon_h
        self.fleet = i.fleet_limit or len(i.customers)
        self.travel = np.asarray(i.travel_h) / self.horizon
        self.energy = np.asarray(i.energy_kwh) / self.battery
        self.windows = np.asarray([node.window_h or (0.0, self.horizon) for node in i.nodes])/self.horizon
        self.service = np.asarray([n.service_h for n in i.nodes])/self.horizon
        self.demand = np.asarray([n.demand_kg for n in i.nodes])/i.payload_kg
        self.customers = np.asarray(i.customers)
        self.kind = np.asarray([{Kind.DEPOT: 0, Kind.CUSTOMER: 1, Kind.STATION: 2}[node.kind] for node in i.nodes])
        self.stations = np.asarray(i.stations, dtype=int)
        self.exit_energy = self.energy[:, (0, *i.stations)].min(axis=1)
        self.static = np.zeros((self.n, STATIC), np.float32)
        coords = np.asarray([(n.x_km, n.y_km) for n in i.nodes])
        self.static[:, :2] = (coords-coords[0])/max(np.ptp(coords, axis=0).max(), 1e-6)
        self.static[:, 2:9] = np.column_stack([self.demand, self.windows, self.service,
                                             self.travel[0], self.energy[0], self.exit_energy])
        self.static[:, 9] = self.fleet/len(i.customers)
        self.static[:, 10] = i.vehicle_cost_h/self.horizon
        self.static[:, 11] = min(2, len(i.stations)/len(i.customers))
        self.choice = np.zeros((self.n, self.n, 0), dtype=int)
        if len(self.stations):
            detour = self.travel[:, self.stations][:, None, :] + self.travel[self.stations].T[None, :, :]
            legal = (self.energy[:, self.stations][:, None, :] <= 1) & (self.energy[self.stations].T[None, :, :] <= 1)
            detour = np.where(legal, detour, np.inf)
            self.choice = self.stations[np.argsort(detour, axis=2, kind="stable")[:, :, :station_options]]
        self.curves = {}
        for station in i.stations:
            curve = i.nodes[station].curve
            x = np.asarray(curve.energy_kwh)/self.battery
            y = np.asarray(curve.cumulative_h)/self.horizon
            self.curves[station] = x, y
            self.static[station, 12:] = np.interp(np.linspace(0, 1, 13), x, y)

    def _compatibility(self, last, time, soc):
        energy = self.energy[last, :, None]
        travel = np.broadcast_to(self.travel[last, :, None], (self.n, len(time)))
        earliest, latest = self.windows.T[:, :, None]
        arrival = time + travel
        start = np.maximum(earliest, arrival)
        post = start + self.service[:, None]
        margin = soc - energy
        need_exit = self.exit_energy[:, None]
        result = np.zeros((self.n, len(time), COMPAT))
        result[:, :, :9] = np.stack((margin, travel, start, latest-start, start-arrival, post,
                                     margin-need_exit, (margin >= 0) & (start <= latest),
                                     np.broadcast_to(need_exit <= 1, margin.shape)), axis=-1)
        station = self.choice[last]
        if not station.size:
            return result
        rows = np.arange(self.n)[:, None]
        reach = soc[None, None, :] - self.energy[last, station, None]
        onward = self.energy[station, rows, None]
        exit_target = np.minimum(1, onward + self.exit_energy[:, None, None])
        target = np.maximum(reach, onward)
        charge = np.zeros_like(reach)
        extra = np.zeros_like(reach)
        for station_id in np.unique(station):
            index = station == station_id
            x, y = self.curves[station_id]
            before = np.interp(reach[index], x, y)
            charge[index] = np.interp(target[index], x, y)-before
            extra[index] = np.interp(np.maximum(reach[index], exit_target[index]), x, y)-before
        leg = self.travel[last, station, None] + self.travel[station, rows, None]
        arrival = time + leg + charge
        start = np.maximum(earliest[:, None, :], arrival)
        usable = (reach >= -1e-12) & (onward <= 1) & (start <= latest[:, None, :])
        selected = np.argmin(np.where(usable, arrival, np.inf), axis=1)[:, None, :]
        take = lambda value: np.take_along_axis(np.broadcast_to(value, reach.shape), selected, axis=1)[:, 0]
        best = take(usable)
        result[:, :, 9:] = np.stack((best, np.where(best, take(reach), 0), np.where(best, take(onward), 0),
                                     np.where(best, take(charge), 0), np.where(best, take(extra), 0),
                                     np.where(best, take(latest[:, None, :]-start), 0),
                                     np.where(best, take(leg), 0)), axis=-1)
        return np.clip(result, -3, 3)

    def observe(self, samples, mode, count=12):
        count = count if mode == "DC-RF" else (2 if mode == "N-E" else 1)
        records = len(samples)
        last = np.zeros(records, dtype=np.int64)
        pending = np.zeros((records, self.n), bool)
        legal = pending.copy()
        context = np.zeros((records, DYNAMIC), np.float32)
        token = np.zeros((records, count, TOKEN), np.float32)
        valid = np.zeros((records, count), bool)
        compat = np.zeros((records, self.n, count, COMPAT), np.float32)
        for index, (state, actions) in enumerate(samples):
            open_order = state.frontier.order
            last[index] = open_order[-1] if open_order else 0
            pending[index, list(state.unserved)] = True
            legal[index, list(actions)] = True
            context[index] = (state.cap_kg/self.i.payload_kg, state.vehicles_left/self.fleet,
                              state.closed_h/(self.fleet*self.horizon), len(open_order)/len(self.customers),
                              len(state.unserved)/len(self.customers), self.demand[pending[index]].sum()/self.fleet,
                              int(state.closure is not None), len(state.closed)/self.fleet)
            raw = attainable(self.i, state, count) if mode == "DC-RF" else scalar(self.i, state, mode)
            time, soc = np.asarray(raw).T / np.asarray([[self.horizon], [self.battery]])
            stop = len(raw)
            valid[index, :stop] = True
            token[index, :stop, 0] = time
            token[index, :stop, 1] = soc
            token[index, :stop, 2] = time == min(time)
            token[index, :stop, 3] = soc == max(soc)
            # These local scales describe only the observed tokens, including in the scalar arms.
            token[index, :stop, 4] = time-min(time)
            token[index, :stop, 5] = max(soc)-soc
            compat[index, :, :stop] = self._compatibility(last[index], time, soc)
        return Observation(last, pending, legal, context, token, valid, compat)


class Policy(nn.Module):
    def __init__(self, design):
        super().__init__()
        width, heads = design["width"], design["heads"]
        self.width, self.heads, self.head_width = width, heads, width//heads
        self.static = nn.Linear(STATIC, width)
        self.kind = nn.Embedding(3, width)
        block = nn.TransformerEncoderLayer(width, heads, design["ff_width"], dropout=0,
                                           batch_first=True, norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(block, design["layers"], enable_nested_tensor=False)
        self.context = nn.Sequential(nn.Linear(2*width+DYNAMIC, width), nn.GELU(), nn.LayerNorm(width))
        self.token = nn.Sequential(nn.Linear(TOKEN, width), nn.GELU())
        self.query = nn.Linear(2*width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.bias = nn.Sequential(nn.Linear(COMPAT, 16), nn.GELU(), nn.Linear(16, heads))
        self.compatibility = nn.Linear(COMPAT, width)
        self.score = nn.Sequential(nn.Linear(3*width, width), nn.GELU(), nn.Linear(width, 1))
        self.close = nn.Sequential(nn.Linear(2*width, width), nn.GELU(), nn.Linear(width, 1))

    def encode(self, static, kind):
        return self.encoder((self.static(static) + self.kind(kind))[None])[0]

    def forward(self, embedding, last, pending, legal, context, tokens, valid, compatibility):
        states, nodes, count = compatibility.shape[:3]
        pooled = pending.to(embedding.dtype) @ embedding / pending.sum(-1, keepdim=True).clamp(min=1)
        c = self.context(torch.cat((embedding[last], pooled, context), dim=-1))
        h = embedding.expand(states, -1, -1)
        hc = torch.cat((h, c[:, None, :].expand(-1, nodes, -1)), dim=-1)
        z = self.token(tokens)
        q = self.query(hc).reshape(states, nodes, self.heads, self.head_width)
        k = self.key(z).reshape(states, count, self.heads, self.head_width)
        v = self.value(z).reshape(states, 1, count, self.heads, self.head_width)
        scores = torch.einsum("snhd,smhd->snmh", q, k)/sqrt(self.head_width) + self.bias(compatibility)
        alpha = scores.masked_fill(~valid[:, None, :, None], -torch.inf).softmax(dim=2)
        g = self.compatibility(compatibility).reshape(states, nodes, count, self.heads, self.head_width)
        resource = (alpha[..., None]*(v+g)).sum(dim=2).flatten(start_dim=2)
        logits = self.score(torch.cat((hc, resource), dim=-1)).squeeze(-1)
        summary = (z*valid[..., None]).sum(dim=1)/valid.sum(dim=1, keepdim=True)
        close = self.close(torch.cat((c, summary), dim=-1))
        return torch.cat((close, logits[:, 1:]), dim=-1).masked_fill(~legal, -torch.inf)
