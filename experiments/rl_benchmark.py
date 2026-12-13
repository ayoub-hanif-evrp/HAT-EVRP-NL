"""Matched native, generated and development evaluations for route-group search."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
from inspect import getsource
import json
from math import fsum
import os
from pathlib import Path
import pickle
from random import Random
import subprocess
import sys
from time import perf_counter

from rf_nco._legacy.charging import check_route as check_wh_route
from rf_nco.charging import legacy_view
from rf_nco.data import parse_montoya
from rf_nco.instance import Kind
from rf_nco.rl_env import GroupSession, classical_choice, generated, registry
from rf_nco.validate import Stop, TIME_TOL_H, validate_solution


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT/'configs/hat_rl.json'
BASELINE_PATH = Path(os.environ.get('LOCALAPPDATA',str(ROOT))) / 'HAT-EVRP-NL/research-archives/e2d969d-pre-hat-rl/baseline-worktree'
ANALYTICAL = {'B3':(.55,.30,.15),'B3a':(.30,.55,.15),'B3b':(.40,.20,.40)}
LEARNED = {'R':'resource','G':'blind','M':'resource'}


def read_lines(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def pack(result):
    checkpoints = []
    for seconds,chosen,effort in result.checkpoints:
        record = dict(cut_s=seconds,status='NO_VALIDATED_COVER',objective_h=None,time_to_best_s=None,effort=effort)
        if chosen is not None:
            elapsed,cost,routes = chosen
            record.update(status='FEASIBLE',time_to_best_s=elapsed,objective_h=cost,
                          schedules=[[(s.node,s.charge_kwh) for s in route.stops] for route in routes])
        checkpoints.append(record)
    return dict(checkpoints=checkpoints,effort=result.effort,history=result.history,wall_s=result.wall_s)


def peak_rss_bytes():
    import sys

    if sys.platform=='win32':
        import ctypes as c
        from ctypes import wintypes as w

        class ProcessMemory(c.Structure):
            _fields_ = [('bytes',w.DWORD),('faults',w.DWORD)] + [(name,c.c_size_t) for name in
                ('peak_rss','rss','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]

        process = c.WinDLL('kernel32',use_last_error=True).GetCurrentProcess
        process.restype = w.HANDLE
        measure = c.WinDLL('psapi',use_last_error=True).GetProcessMemoryInfo
        measure.argtypes = (w.HANDLE,c.POINTER(ProcessMemory),w.DWORD)
        counters = ProcessMemory()
        counters.bytes = c.sizeof(counters)
        return counters.peak_rss if measure(process(),c.byref(counters),counters.bytes) else None
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform=='darwin' else peak*1024


PINNED_DRIVER = getsource(peak_rss_bytes) + '''
import json, pickle, sys
from rf_nco.montoya_search import MontoyaSearch
i,seed,cuts=pickle.load(sys.stdin.buffer)
r=MontoyaSearch(i,seed).solve(cuts)
rows=[]
for cut,witness,effort in r.checkpoints:
    row=dict(cut_s=cut,status='NO_VALIDATED_COVER',objective_h=None,time_to_best_s=None,effort=effort)
    if witness:
        elapsed,value,routes=witness
        row.update(status='FEASIBLE',objective_h=value,time_to_best_s=elapsed,
                   schedules=[[(s.node,s.charge_kwh) for s in x.stops] for x in routes])
    rows.append(row)
print(json.dumps(dict(checkpoints=rows,effort=r.effort,history=r.history,wall_s=r.wall_s,peak_rss_bytes=peak_rss_bytes()),allow_nan=False))
'''


def baseline(i,seed,cuts,path):
    answer = subprocess.run([sys.executable,'-c',PINNED_DRIVER],input=pickle.dumps((i,seed,cuts)),
                            cwd=path,capture_output=True,timeout=cuts[-1]+30,check=True)
    return json.loads(answer.stdout)


@lru_cache(maxsize=12)
def load_policy(arm, path, expected_hash):
    import torch
    from rf_nco.rl_policy import RoutePolicy

    torch.set_num_threads(1)
    if expected_hash is not None and sha256(path.read_bytes()).hexdigest()!=expected_hash:
        raise ValueError('Frozen weight file checksum mismatch')
    record = torch.load(path,map_location='cpu',weights_only=True)
    if record['arm']!=arm:
        raise ValueError('Checkpoint treatment and benchmark label disagree')
    model = RoutePolicy(LEARNED[arm])
    model.load_state_dict(record['model'])
    model.eval()
    return model,record['seed'],record['decisions']


def model_choose(model,observation):
    import torch
    from rf_nco.rl_policy import batch

    with torch.inference_mode():
        path, *_ = model(batch((observation,)),greedy=True)
    return tuple(int(j) for j in path[0] if j>=0)


def shared(i,seed,cuts,arm,model):
    start = perf_counter()
    with GroupSession(i,seed,seed+72891,cuts,started=start) as session:
        rng = Random(seed+38883)
        while session.current is not None:
            observation = session.observe()
            commenced = perf_counter()
            if commenced>=session.end:
                session.advance(None)
                continue
            selected = (model_choose(model,observation) if model is not None else
                        classical_choice(observation,'B3' if arm in ANALYTICAL else arm,rng,ANALYTICAL.get(arm,(.55,.30,.15))))
            session.choice_time += perf_counter()-commenced
            session.advance(selected)
    return pack(session.outcome()) | {'groups':session.search.attempts,'actions':session.selection_trace,'peak_rss_bytes':peak_rss_bytes(),
                                    'first_decision_h':session.first_cost}


def check_checkpoints(i,result):
    wh = None
    for record in result['checkpoints']:
        if record['status']!='FEASIBLE':
            continue
        value = record['objective_h']
        witness = record['schedules']
        checked = validate_solution(i,[tuple(Stop(*x) for x in route) for route in witness])
        if abs(checked.literature_h-value)>TIME_TOL_H or record['time_to_best_s']>=record['cut_s']:
            raise ValueError('A saved checkpoint has the wrong cost or missed its cutoff')
        if wh is None:
            wh = legacy_view(i)
        replay = [check_wh_route(wh,tuple((j,q*1000 if i.nodes[j].kind==Kind.STATION else None) for j,q in route))
                  for route in witness]
        independent = fsum(ch.duration_hours-fsum(i.nodes[j].service_h for j,_ in route)
                           for ch,route in zip(replay,witness,strict=True))
        if not all(ch.feasible for ch in replay) or abs(independent-value)>TIME_TOL_H:
            raise ValueError('Independent Wh simulation disagrees with the checkpoint')
        record.update(charging_h=checked.charge_h,travel_h=checked.travel_h,wh_objective_h=independent,
                      charged_routes=sum(route.charge_h>TIME_TOL_H for route in checked.routes))


def run(job):
    descriptor,index,seed,arm,cuts,pin,frozen = job
    began = perf_counter()
    if isinstance(descriptor,dict):
        name,size = descriptor['id'],descriptor['size']
        path = ROOT/'dataset/montoya-et-al-2017'/f'{name}.xml'
        if sha256(path.read_bytes()).hexdigest()!=descriptor['input_sha256']:
            raise ValueError('Native XML does not match its registration')
        i = parse_montoya(path)
        if i.fingerprint()!=descriptor['fingerprint']:
            raise ValueError('Native XML fingerprint differs')
        population = descriptor['split']
        draw = None
    else:
        i = generated(descriptor)
        name,size,population,draw = i.name,len(i.customers),'generated',asdict(descriptor)
    model = None
    fit_seed = fit_decisions = None
    if arm in LEARNED:
        file,checksum = frozen[arm][index]
        model,fit_seed,fit_decisions = load_policy(arm,Path(file),checksum)
    ready = perf_counter()
    result = baseline(i,seed,cuts,pin) if arm=='B0' else shared(i,seed,cuts,arm,model)
    ended = perf_counter()
    check_checkpoints(i,result)
    return result | dict(id=name,size=size,split=population,draw=draw,seed=seed,fit_seed=fit_seed,fit_decisions=fit_decisions,
                         arm=arm,fingerprint=i.fingerprint(),import_parse_model_s=ready-began,
                         end_to_end_worker_s=ended-began,offline_validation_s=perf_counter()-ended,
                         terminal_overrun_s=max(0.,result['wall_s']-cuts[-1]))


def plan(args,spec):
    pinned_sha = subprocess.check_output(['git','rev-parse','HEAD'],cwd=args.baseline,text=True).strip()
    if pinned_sha!=spec['baseline'] or subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=args.baseline):
        raise ValueError('The frozen baseline worktree changed')
    frozen = {}
    if args.freeze:
        release = json.loads(args.freeze.read_text(encoding='utf-8'))
        frozen = release['models']
        analytical = release['strongest_shared']
        resource = release['strongest_resource']
    else:
        analytical = 'B3'
        resource = 'B3'
    native = read_lines(ROOT/'results/montoya_search/registry.jsonl')
    if args.population=='dev-screen':
        cases = list(registry(spec,'development'))[:18]
        seeds,cuts,arms = spec['inference_seeds'][:2],(10,),('B1','B2',*ANALYTICAL)
    elif args.population=='early-probe':
        cases = list(registry(spec,'development'))[:12]
        seeds,cuts,arms = spec['inference_seeds'],(10,),('B0','B2',resource,*LEARNED)
    elif args.population=='development':
        cases = list(registry(spec,'development'))[:args.dev_count]
        seeds,cuts,arms = spec['inference_seeds'][:2],tuple(spec['development_cuts_s']),('B0','B1','B2',resource,*LEARNED)
    elif args.population=='development-probe':
        cases = list(registry(spec,'development'))[:spec['validation_count']]
        seeds,cuts,arms = spec['inference_seeds'][:2],tuple(spec['development_cuts_s']),('B0',analytical,*LEARNED)
    elif args.population=='serial-timing':
        cases = [row for size in (80,160,320) for row in sorted(
            (r for r in native if r['split']=='evaluation' and r['size']==size),
            key=lambda r:sha256(('serial-hat-rl-v1'+r['id']).encode()).digest())[:4]]
        seeds,cuts,arms = spec['inference_seeds'][:1],(10,60),('B0',analytical,*LEARNED)
    elif args.population=='native':
        cases = native
        seeds,cuts,arms = spec['inference_seeds'],tuple(spec['native_cuts_s']),('B0',analytical,*LEARNED)
    else:
        cases = list(registry(spec,'test'))
        seeds,cuts,arms = spec['inference_seeds'],tuple(spec['fresh_cuts_s']),(analytical,*LEARNED)
    if any(arm in LEARNED for arm in arms) and not frozen:
        raise ValueError('Evaluation requires a prospectively frozen checkpoint manifest')
    small_full = {r['id'] for size in (10,20,40) for r in sorted((r for r in native if r['size']==size),
                  key=lambda r:sha256(('small-hat-rl-v1'+r['id']).encode()).digest())[:spec['native_small_full_cases_per_size']]}
    def budget(row):
        if args.population=='native' and row['size']<80 and row['id'] not in small_full:
            return tuple(spec['native_small_cuts_s'])
        return cuts
    jobs = [(row,j,seed,arm,budget(row),args.baseline,frozen) for row in cases for j,seed in enumerate(seeds) for arm in dict.fromkeys(arms)
            if args.population!='native' or row['size']>=80 or arm in ('B0','R')]
    Random(40973).shuffle(jobs)
    return jobs


def job_name(job):
    row,_,seed,arm,*_ = job
    return (row['id'] if isinstance(row,dict) else f'generated-{row.seed}'),seed,arm


def execute(args):
    spec = json.loads(CONFIG.read_text(encoding='utf-8'))
    jobs = plan(args,spec)
    if args.resume and args.output.exists():
        completed = {(r['id'],r['seed'],r['arm']) for r in read_lines(args.output)}
        jobs = [job for job in jobs if job_name(job) not in completed]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('a' if args.resume else 'x',encoding='utf-8',newline='\n') as output:
        def save(job,fn):
            try:
                row = fn()
            except Exception as error:
                name,seed,arm = job_name(job)
                descriptor,_,_,_,cuts,*_ = job
                size = descriptor['size'] if isinstance(descriptor,dict) else descriptor.customers
                split = descriptor['split'] if isinstance(descriptor,dict) else 'generated'
                draw = None if isinstance(descriptor,dict) else asdict(descriptor)
                row = dict(id=name,seed=seed,arm=arm,size=size,split=split,draw=draw,cuts_s=cuts,error=repr(error))
            output.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            output.flush()

        if args.workers==1:
            for job in jobs:
                save(job,lambda:run(job))
        else:
            with ProcessPoolExecutor(args.workers) as executor:
                pending = {executor.submit(run,job):job for job in jobs}
                for future in as_completed(pending):
                    save(pending[future],future.result)


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('population',choices=('dev-screen','early-probe','development','development-probe','native','fresh','serial-timing'))
    parser.add_argument('--baseline',type=Path,default=BASELINE_PATH)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--freeze',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--dev-count',type=int,default=120)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if args.population=='serial-timing' and args.workers!=1:
        parser.error('Serial timing requires --workers 1')
    execute(args)
