"""Independent stationary-walk enumeration and charging-cell linear programs."""

from dataclasses import dataclass
from itertools import product
from math import fsum, inf
from time import perf_counter

import numpy as np
from scipy.optimize import linprog

from rf_nco.charging import Status
from rf_nco.validate import TIME_TOL_H


@dataclass(frozen=True, slots=True)
class Reference:
    status: Status
    duration_h: float = inf
    walks: int = 0
    cells: int = 0


def direct_clock(instance, walk):
    """Optimistic clock that omits battery and charging from the concrete walk."""
    now = 0.0
    for a, b in zip(walk, walk[1:]):
        now += instance.travel_h[a][b]
        node = instance.nodes[b]
        if node.window_h is not None:
            early, late = node.window_h
            if now > late + TIME_TOL_H:
                return inf
            now = max(early, now)
        now += node.service_h
    return now


def segments(curve):
    for a, b, u, v in zip(curve.energy_kwh, curve.energy_kwh[1:], curve.cumulative_h, curve.cumulative_h[1:]):
        slope = (v-u)/(b-a)
        yield a, b, slope, u-slope*a


def price_walk(i, path, threshold, upper, deadline):
    e = i.energy_kwh
    B = i.battery_kwh
    stations = [k for k, node in enumerate(path) if node in i.stations]
    m = len(stations)
    if not m:
        draw = fsum(e[a][b] for a,b in zip(path,path[1:]))
        time = direct_clock(i,path)
        return min(upper,time) if B-draw >= threshold-1e-10 and time <= i.horizon_h+TIME_TOL_H else upper, 0, True
    station_indices = {at:k for k,at in enumerate(stations)}
    needed = [0.0]*m
    last, draw = 0, 0.0
    for k, (a,b) in enumerate(zip(path,path[1:]),1):
        draw += e[a][b]
        if k in station_indices:
            needed[last] = draw
            last += 1
            draw = 0.0
    if draw+threshold > B+1e-10:
        return upper, 0, True
    bounds = [(0.0,B)]*m
    bounds[-1] = max(0.0, min(B, draw+threshold)), B
    station_cells = []
    for k, at in enumerate(stations):
        curve = tuple(segments(i.nodes[path[at]].curve))
        station_cells.append(tuple((before,after) for j,before in enumerate(curve) for after in curve[j:]
                                   if k or before[0]-1e-11 <= B-needed[k] <= before[1]+1e-11))
    objective = np.zeros(m+len(path)-1)
    objective[-1] = 1.0
    count = 0
    for cell in product(*station_cells):
        if deadline is not None and perf_counter() >= deadline:
            return upper,count,False
        box = bounds.copy()
        A, b_ub = [], []
        for j, at in enumerate(stations):
            before, after = cell[j]
            lower, higher = box[j]
            box[j] = max(lower,after[0]),min(higher,after[1])
            row = np.zeros_like(objective)
            row[j] = -1
            offset = B-needed[j] if j == 0 else -needed[j]
            if j:
                row[j-1] = 1
                lower,higher = box[j-1]
                box[j-1] = max(lower,before[0]-offset),min(higher,before[1]-offset)
            A.append(row)
            b_ub.append(-offset)
        if any(a > b for a,b in box):
            continue
        for k, (a,b) in enumerate(zip(path,path[1:]),1):
            node = i.nodes[b]
            a_h,b_h = node.window_h or (0.0,i.horizon_h)
            lo = a_h+node.service_h
            hi = min(i.horizon_h+TIME_TOL_H,b_h+node.service_h+TIME_TOL_H,upper)
            box.append((lo,hi))
            tr = i.travel_h[a][b]+node.service_h
            row = np.zeros_like(objective)
            row[m+k-1] = -1
            if k > 1:
                row[m+k-2] = 1
            if k in station_indices:
                j = station_indices[k]
                before,after = cell[j]
                offset = B-needed[j] if j == 0 else -needed[j]
                row[j] = after[2]
                if j:
                    row[j-1] = -before[2]
                tr += after[3]-before[3]-before[2]*offset
            A.append(row)
            b_ub.append(-tr)
        if any(a>b for a,b in box):
            continue
        count += 1
        result=linprog(objective,A_ub=np.array(A),b_ub=np.array(b_ub),bounds=box,method="highs",
                       options={"primal_feasibility_tolerance":1e-9,"dual_feasibility_tolerance":1e-9,
                                "time_limit":max(0.001,deadline-perf_counter()) if deadline is not None else 60.0})
        if result.status == 0:
            upper=min(upper,float(result.fun))
        elif result.status != 2:
            return upper,count,False
    return upper,count,True


def solve(i, order, *, close=True, threshold=0.0, deadline=None):
    order=tuple(order)
    if fsum(i.nodes[j].demand_kg for j in order)>i.payload_kg:
        return Reference(Status.PROVEN_INFEASIBLE)
    required=(*order,0) if close else order
    straight=(0,*required)
    direct=direct_clock(i,straight)
    if direct>i.horizon_h+TIME_TOL_H:
        return Reference(Status.PROVEN_INFEASIBLE)
    if i.battery_kwh-fsum(i.energy_kwh[a][b] for a,b in zip(straight,straight[1:])) >= threshold-1e-10:
        return Reference(Status.FEASIBLE,direct,1)
    stack=[((0,),0,0.0,0.0)]
    best,walks,cells=inf,0,0
    while stack:
        if deadline is not None and perf_counter()>=deadline:
            return Reference(Status.TIMEOUT,best,walks,cells)
        path,index,peak,energy=stack.pop()
        tail=required[index:]
        if direct_clock(i,(*path,*tail))>min(best+1e-10,i.horizon_h+TIME_TOL_H):
            continue
        a=path[-1]
        for node in (*i.stations,tail[0]):
            if node==a:
                continue
            raw_t=peak+i.travel_h[a][node]+i.nodes[node].service_h
            raw_e=energy+i.energy_kwh[a][node]
            if raw_t>i.horizon_h+TIME_TOL_H or raw_e>i.battery_kwh+1e-10:
                continue
            follow=(*path,node)
            if node in i.stations:
                stack.append((follow,index,raw_t,0.0))
            elif index+1<len(required):
                stack.append((follow,index+1,raw_t,raw_e))
            else:
                walks+=1
                now,n,finished=price_walk(i,follow,threshold,best,deadline)
                cells+=n
                if not finished:
                    return Reference(Status.TIMEOUT,best,walks,cells)
                best=now
    return Reference(Status.FEASIBLE if best<inf else Status.PROVEN_INFEASIBLE,best,walks,cells)
