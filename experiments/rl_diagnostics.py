"""Replay a fixed sampled route-group menu and its actual exchange candidates."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from itertools import islice
import json
from math import fsum, isfinite
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.rl_benchmark import CONFIG, LEARNED, load_policy, model_choose
from rf_nco.montoya_assembly import AssemblyWorker
from rf_nco.montoya_pricing import EPS, MontoyaPricing
from rf_nco.rl_env import GroupSession, classical_choice, generated, registry
from rf_nco.rl_group import GroupSearch
from rf_nco.validate import TIME_TOL_H, validate_solution


def clock_call(fn):
    start = perf_counter()
    value = fn()
    return value,perf_counter()-start


def clone(session,seed):
    result = GroupSearch(session.search.i,seed)
    result.initialize()
    result.singletons.update(session.search.singletons)
    result.pool.columns.update(session.search.pool.columns)
    return result


def serialized(routes):
    return [[(s.node,s.charge_kwh) for s in r.stops] for r in routes]


def best_cost(i,proposal):
    return validate_solution(i,[r.stops for r in proposal]).literature_h


def candidates(i, source, groups):
    # Identical exchange proposals, order of evaluation and combined thresholds across the three relaxations.
    models = (MontoyaPricing(i,resource=False),MontoyaPricing(i,endpoint_access=False),MontoyaPricing(i))
    output = []
    seen = set()
    for name,indices in groups:
        x,y = [source[j] for j in indices[:2]]
        threshold = x.cost+y.cost
        # Pick evenly across the generator to include both merge and exchange moves.
        search = GroupSearch(i,0)
        search.customers = tuple(j for route in (x,y) for j in route.order)
        stream = tuple(dict.fromkeys(tuple(o for o in pair if o) for pair in search.exchange(x.order,y.order)))
        stride = max(1,len(stream)//12)
        for orders in islice(stream,0,None,stride):
            key = tuple(sorted(orders)),threshold
            if key in seen:
                continue
            seen.add(key)
            bounds = [clock_call(lambda m=m: sum(m.lower(o) for o in orders)) for m in models]
            l0,l1,l2 = [v for v,_ in bounds]
            if l0>l1+TIME_TOL_H or l1>l2+TIME_TOL_H:
                raise ValueError('Fixed-order bound hierarchy violated')
            exact,exact_time = clock_call(lambda: [models[1].price(o,perf_counter()+.08) for o in orders])
            cost = fsum(r.cost for r in exact) if all(r is not None for r in exact) else None
            if cost is not None and l2>cost+TIME_TOL_H:
                raise ValueError('An admissible combined route bound exceeded a physically feasible cost')
            output.append(dict(group=name,orders=orders,threshold_h=threshold,
                               bounds_h=[v if isfinite(v) else None for v,_ in bounds],
                               bound_s=[t for _,t in bounds],bound_reject=[v>=threshold-EPS for v,_ in bounds],
                               feasible_h=cost,priced_s=exact_time,
                               potentially_improving=cost is not None and cost<threshold-EPS))
    return output


def run(draw):
    i = generated(draw)
    with GroupSession(i,40971,51823,(10,)) as session:
        before,last = session.current
        observation = session.observe()
        selectors = [('geography','B2'),('resource','B3'),*((f'random-{j}','B1') for j in range(4))]
        groups = []
        results = []
        for index,(label,arm) in enumerate(selectors):
            action = classical_choice(observation,arm,Random(137719+index))
            ids = tuple(sorted(session.shuffle[j] for j in action))
            groups.append((label,ids))
            engine = clone(session,74171)
            raw,wall = clock_call(lambda:engine.rebuild(before,ids,perf_counter()+.5,session.worker))
            cost = best_cost(i,raw) if raw else last
            pool_only = clone(session,74171)
            union = frozenset(j for k in ids for j in before[k].order)
            pool,elapsed = clock_call(lambda:pool_only.pool.assemble(before,perf_counter()+min(.5,wall),900,session.worker,region=union))
            pool_cost = min(last,best_cost(i,pool)) if pool else last
            results.append(dict(selector=label,ids=ids,regional_h=cost,pool_only_h=pool_cost,wall_s=wall,
                                pool_s=elapsed,new_columns=engine.counts['regional_new_columns'],
                                group_reconstruction=engine.attempts,
                                solution=serialized(raw) if raw else None))
        recorded = candidates(i,before,groups)
        return dict(draw=asdict(draw),id=i.name,fingerprint=i.fingerprint(),initial_h=last,
                    initial_solution=serialized(before),sample=results,
                    hindsight_best_h=min(row['regional_h'] for row in results),candidates=recorded)


def action_replay(job):
    import torch
    from rf_nco.rl_policy import RoutePolicy

    draw,manifest = job
    i = generated(draw)
    torch.set_num_threads(1)
    with GroupSession(i,40971,51823,(10,)) as session:
        observation = session.observe()
        routes = tuple(session.current[0][j].order for j in session.shuffle)
        choices = []
        for arm,models in manifest['models'].items():
            for name,digest in models:
                trained,seed,decisions = load_policy(arm,Path(name),digest)
                torch.manual_seed(seed)
                initial = RoutePolicy(LEARNED[arm]).eval()
                before = tuple(routes[j] for j in model_choose(initial,observation))
                after = tuple(routes[j] for j in model_choose(trained,observation))
                choices.append(dict(arm=arm,fit_seed=seed,decisions=decisions,initial_path=before,trained_path=after,
                                    changed_group=set(before)!=set(after)))
        return dict(draw=asdict(draw),fingerprint=i.fingerprint(),choices=choices)


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--weights',type=Path)
    args = p.parse_args()
    spec = json.loads(CONFIG.read_text(encoding='utf-8'))
    draws = list(registry(spec,'development'))[:12]
    frozen = json.loads(args.weights.read_text(encoding='utf-8')) if args.weights else None
    with args.output.open('x',encoding='utf-8',newline='\n') as stream, ProcessPoolExecutor(args.workers) as pool:
        tasks = {pool.submit(action_replay,(draw,frozen)) if frozen else pool.submit(run,draw):draw for draw in draws}
        for future in as_completed(tasks):
            try:
                record = future.result()
            except Exception as error:
                record = dict(draw=asdict(tasks[future]),error=repr(error))
            stream.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
            stream.flush()
