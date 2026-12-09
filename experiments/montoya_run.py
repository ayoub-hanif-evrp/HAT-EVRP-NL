"""Run independent CPU trials and preserve revalidated anytime incumbents."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.montoya_matrix import DATA, protocol
from rf_nco.data import parse_montoya
from rf_nco.montoya_search import MontoyaSearch
from rf_nco.validate import TIME_TOL_H, validate_solution


def run(job):
    row, seed, method, cuts, *progress = job
    path=DATA/f'{row["id"]}.xml'
    input_clock=perf_counter()
    if sha256(path.read_bytes()).hexdigest()!=row['input_sha256']:
        raise ValueError((row['id'],'Original XML digest changed'))
    instance=parse_montoya(path)
    if instance.fingerprint()!=row['fingerprint']:
        raise ValueError((row['id'],'Instance fingerprint changed'))
    load_s=perf_counter()-input_clock
    solver=MontoyaSearch(instance,seed,resource=method=='screen')
    if progress:
        name=progress[0]/f'{row["id"]}_{method}_{seed}.jsonl'
        with name.open('x',encoding='utf-8',newline='\n') as stream:
            def observe(cut, incumbent, effort):
                event=dict(budget_s=cut,time_to_best_s=incumbent[0] if incumbent else None,
                           best_h=incumbent[1] if incumbent else None,effort=effort)
                stream.write(json.dumps(event,separators=(',',':'))+'\n')
                stream.flush()
            result=solver.solve(cuts,observe=observe)
    else:
        result=solver.solve(cuts)
    checkpoints=[]
    for budget,chosen,effort in result.checkpoints:
        record=dict(budget_s=budget,effort=effort,status='NO_VALIDATED_COVER',best_h=None,time_to_best_s=None)
        if chosen is not None:
            elapsed,objective,routes=chosen
            check=validate_solution(instance,[r.stops for r in routes])
            if abs(check.literature_h-objective)>TIME_TOL_H or elapsed>=budget:
                raise ValueError((row['id'],'Inconsistent objective or budget'))
            record.update(status='FEASIBLE',best_h=objective,time_to_best_s=elapsed,routes=len(routes),
                          travel_h=check.travel_h,charging_h=check.charge_h,
                          pinned_gap_pct=100*(objective/row['pinned_upper_h']-1),
                          schedules=[[(s.node,s.charge_kwh) for s in r.stops] for r in routes])
        checkpoints.append(record)
    return dict(id=row['id'],size=row['size'],split=row['split'],seed=seed,method=method,fingerprint=row['fingerprint'],
                startup_xml_s=load_s,wall_s=result.wall_s,overrun_s=max(0.,result.wall_s-cuts[-1]),
                history=result.history,checkpoints=checkpoints,effort=result.effort)


def campaign_jobs(records, settings):
    evaluation=settings['evaluation']
    observed=[r for r in records if r['split']=='evaluation']
    long_ids=set()
    for size in settings['sizes']:
        sample=sorted((r for r in observed if r['size']==size),
                      key=lambda r:sha256((evaluation['long_ablation_salt']+r['id']).encode()).digest())
        long_ids.update(r['id'] for r in sample[:evaluation['long_ablation_per_size']])
    jobs=[(r,seed,'screen',tuple(settings['budgets_s'])) for seed in evaluation['solver_seeds'] for r in records]
    jobs.extend((r,seed,'control',tuple(settings['budgets_s'] if r['id'] in long_ids else evaluation['ablation_budgets_s']))
                for seed in evaluation['ablation_seeds'] for r in observed)
    Random(20261209).shuffle(jobs)
    return jobs


def cli():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--registry',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--split',choices=('development','evaluation','all'),default='all')
    parser.add_argument('--methods',nargs='+',choices=('screen','control'))
    parser.add_argument('--budgets',type=int,nargs='+')
    parser.add_argument('--seeds',type=int,nargs='+')
    parser.add_argument('--workers',type=int,default=12)
    parser.add_argument('--ids',nargs='+')
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--campaign',action='store_true')
    parser.add_argument('--progress-dir',type=Path)
    args=parser.parse_args()
    records=[json.loads(line) for line in args.registry.read_text(encoding='utf-8').splitlines()]
    if len(records)!=120:
        raise ValueError('Expected complete registry')
    records=[r for r in records if args.split in ('all',r['split']) and (args.ids is None or r['id'] in args.ids)]
    records=sorted(records,key=lambda r:(-r['size'],r['id']))
    if args.campaign:
        jobs=campaign_jobs(records,protocol())
    elif args.budgets and args.seeds and args.methods:
        jobs=[(r,seed,method,tuple(sorted(set(args.budgets)))) for r in records for seed in args.seeds for method in args.methods]
    else:
        parser.error('Use --campaign or specify --methods, --budgets and --seeds')
    jobs=jobs[args.shard::args.shards]
    if not jobs:
        raise ValueError('Empty job matrix')
    if args.progress_dir:
        args.progress_dir.mkdir(parents=True,exist_ok=False)
        jobs=[(*job,args.progress_dir) for job in jobs]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf-8',newline='\n') as stream, ProcessPoolExecutor(args.workers) as executor:
        futures={executor.submit(run,job):job for job in jobs}
        for future in as_completed(futures):
            row,seed,method,*_=futures[future]
            try:
                result=future.result()
            except Exception as exc:
                result=dict(id=row['id'],split=row['split'],size=row['size'],seed=seed,method=method,error=repr(exc))
            stream.write(json.dumps(result,separators=(',',':'),allow_nan=False)+'\n')
            stream.flush()


if __name__=='__main__':
    cli()
