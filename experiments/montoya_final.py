"""Execute the final Montoya campaign and its matched development controls."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.montoya_matrix import DATA, ROOT
from rf_nco.data import parse_montoya
from rf_nco.montoya_search import MontoyaSearch
from rf_nco.validate import TIME_TOL_H, validate_solution


CONFIG = ROOT/'configs/montoya_final.json'
ABLATION = ROOT/'configs/montoya_final_ablation.json'
ARMS = {
    'prepared': dict(endpoint_access=False,regional=False),
    'access': dict(regional=False),
    'complete': {},
    'stock': dict(prepared=False,endpoint_access=False,regional=False),
}


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def settings():
    return json.loads(CONFIG.read_text(encoding='utf-8'))


def ablation_population(registry):
    spec=json.loads(ABLATION.read_text(encoding='utf-8'))
    selected=[]
    for n in spec['sizes']:
        pool=(r for r in registry if r['split']=='evaluation' and r['size']==n)
        order=sorted(pool,key=lambda r:sha256((spec['salt']+r['id']).encode()).digest())
        selected.extend(order[:spec['instances_per_size']])
    return selected,spec


def jobs(registry, setting, args):
    ids = set(args.ids or ())
    mode = args.mode
    if mode in ('development','single'):
        chosen = [r for r in registry if r['split']=='development']
        methods = args.arms or list(ARMS)
        cuts = tuple(args.budgets or ([1,10,60] if mode=='development' else [setting['single_worker_seconds']]))
        seeds = setting['development_seeds'] if mode=='development' else setting['development_seeds'][:1]
    elif mode=='ablation':
        chosen,spec=ablation_population(registry)
        methods, cuts, seeds = spec['arms'],tuple(spec['budgets_s']),spec['seeds']
    elif mode=='discovery':
        chosen = [r for r in registry if r['id'] in setting['long_discovery_ids']]
        methods = ['complete']
        cuts = (300,setting['long_discovery_s'])
        seeds = setting['confirmation_seeds'][2:3]
    else:
        chosen = registry
        methods = ['complete']
        cuts = tuple(setting['confirmation_budgets_s'])
        seeds = setting['confirmation_seeds']
    if ids:
        chosen = [r for r in chosen if r['id'] in ids]
    results = [(row,seed,arm,cuts) for row in chosen for seed in seeds for arm in methods]
    Random(915729).shuffle(results)
    return results[args.shard::args.shards]


def run(job):
    row,seed,arm,budgets = job[:4]
    path = DATA/f'{row["id"]}.xml'
    if sha256(path.read_bytes()).hexdigest()!=row['input_sha256']:
        raise ValueError('Original Montoya source digest changed')
    instance = parse_montoya(path)
    if instance.fingerprint()!=row['fingerprint']:
        raise ValueError('Instance fingerprint changed')
    model = MontoyaSearch(instance,seed,**ARMS[arm])
    if len(job)>4:
        path = job[4]/f'{row["id"]}_{seed}_{arm}.jsonl'
        with path.open('x',encoding='utf-8',newline='\n') as writer:
            def observe(cut,witness,effort):
                writer.write(json.dumps(dict(budget_s=cut,best_h=witness[1] if witness else None,
                                             time_to_best_s=witness[0] if witness else None))+'\n')
                writer.flush()
            result=model.solve(budgets,observe=observe)
    else:
        result=model.solve(budgets)
    checkpoints=[]
    for budget,chosen,effort in result.checkpoints:
        record=dict(budget_s=budget,effort=effort,status='NO_VALIDATED_COVER',best_h=None,time_to_best_s=None)
        if chosen is not None:
            elapsed,cost,routes=chosen
            check=validate_solution(instance,[r.stops for r in routes])
            if not elapsed<budget or abs(check.literature_h-cost)>TIME_TOL_H:
                raise ValueError('Objective disagrees or solution exceeded its budget')
            record.update(status='FEASIBLE',best_h=cost,time_to_best_s=elapsed,travel_h=check.travel_h,
                          charging_h=check.charge_h,pinned_gap_pct=100*(cost/row['pinned_upper_h']-1.),
                          schedules=[[(s.node,s.charge_kwh) for s in r.stops] for r in routes])
        checkpoints.append(record)
    return dict(id=row['id'],size=row['size'],split=row['split'],seed=seed,arm=arm,wall_s=result.wall_s,
                overrun_s=max(0.,result.wall_s-budgets[-1]),history=result.history,effort=result.effort,
                fingerprint=row['fingerprint'],checkpoints=checkpoints)


def execute(args):
    design=settings()
    registry=rows(ROOT/design['registry'])
    pending=jobs(registry,design,args)
    if args.resume:
        completed={(r['id'],r['seed'],r['arm']) for path in args.resume for r in rows(path) if 'error' not in r}
        pending=[job for job in pending if (job[0]['id'],job[1],job[2]) not in completed]
    if not pending:
        raise ValueError('No requested jobs remain')
    if args.progress:
        args.progress.mkdir(parents=True,exist_ok=False)
        pending=[(*job,args.progress) for job in pending]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8',newline='\n') as writer:
        def save(job, runner):
            row,seed,arm,budgets=job[:4]
            try:
                record=runner()
            except Exception as error:
                record=dict(id=row['id'],size=row['size'],split=row['split'],seed=seed,arm=arm,
                            budgets_s=budgets,error=repr(error))
            writer.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')
            writer.flush()

        if args.workers==1:
            for job in pending:
                save(job,lambda:run(job))
        else:
            with ProcessPoolExecutor(args.workers) as executor:
                futures={executor.submit(run,job):job for job in pending}
                for future in as_completed(futures):
                    save(futures[future],future.result)


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('development','single','ablation','confirmation','discovery'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--ids',nargs='+')
    parser.add_argument('--arms',choices=ARMS,nargs='+')
    parser.add_argument('--budgets',type=int,nargs='+')
    parser.add_argument('--progress',type=Path)
    parser.add_argument('--resume',type=Path,nargs='+')
    parser.add_argument('--workers',type=int,default=16)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--shard',type=int,default=0)
    execute(parser.parse_args())
