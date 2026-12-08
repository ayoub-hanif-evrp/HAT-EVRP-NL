"""Evaluate coordinated repair, frozen policies, and original published benchmarks."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.brf_ni_competition import checkpoints
from experiments.brf_ni_fit import initialize
from experiments.coordinated_repair import BRF, setup, plan_record
from experiments.v4_stage1 import ROOT, new, rows, write
from rf_nco.charging import FixedOrderResult, Status
from rf_nco.classical import Classical
from rf_nco.coordinated_repair import ExactRepair, Plan, TOL, checked_plan
from rf_nco.data import official_files, parse_montoya
from rf_nco.insertion_policy import MODES, InsertionProblem, construct
from rf_nco.repair_neighbors import best_local, geographic, resource_group
from rf_nco.validate import Stop, validate_route, validate_solution
from rf_nco.v4_data import restore


def retained_orders(incumbent, removed):
    pending = set(removed)
    return tuple(tuple(j for j in order if j not in pending) for order in incumbent.orders)


def local_search(instance, incumbent, deadline):
    solver=Classical(instance)
    physical=[validate_route(instance,path,order=order) for order,path in zip(incumbent.orders,incumbent.paths,strict=True)]
    plans=[(order, FixedOrderResult(Status.FEASIBLE,path,check.duration_h))
           for order,path,check in zip(incumbent.orders,incumbent.paths,physical,strict=True)]
    best=incumbent

    def accept(candidate):
        nonlocal best
        trial=checked_plan(instance,[order for order,_ in candidate],[result.stops for _,result in candidate])
        if perf_counter()>=deadline:
            return False
        if trial.objective_h<best.objective_h-TOL:
            best=trial
        return True

    _,accepted=solver._improve(plans,solver.cap,deadline,float('inf'),False,accept=accept)
    return best,dict(eval_prices=solver.evaluations,improving_steps=accepted)


def learned_repair(instance, incumbent, partial, model, mode, brf, settings, deadline, seed):
    problem=InsertionProblem(instance,brf)
    initial=tuple(r for r in partial if r)
    best=incumbent
    toss=Random(seed)
    counts=Counter()
    for attempt in range(settings['neural_starts']):
        remaining=deadline-perf_counter()
        if remaining<=0:
            break
        exploration=(toss,settings['noise_temperature'],settings['rank_exploration']) if attempt else None
        outcome=construct(problem,model,mode,wall_s=remaining,initial=initial,exploration=exploration)
        counts['attempts']+=1
        counts[outcome['status']]+=1
        if perf_counter()>=deadline:
            counts['late_attempts']+=1
            break
        counts['exact_prices']+=outcome.get('effort',{}).get('attempted',0)
        if outcome.get('objective_h') is not None and outcome['objective_h']<best.objective_h-TOL:
            trial=checked_plan(instance,outcome['orders'],[[Stop(*s) for s in route] for route in outcome['stops']])
            if perf_counter()>=deadline:
                counts['late_candidates']+=1
                break
            best=trial
            counts['improvements']+=1
    return best,dict(counts)


def contest(args, conf,brf,protocol,foundation):
    initialize()
    models=checkpoints(BRF,brf)
    seeds=[(mode,index) for mode in MODES for index in range(len(brf['pilot_seeds']))]
    settings=conf['competition']
    batch=list(rows(args.manifest))
    sources={r['id']:r for path in sorted(args.root.glob('incumbents_[0-9]/incumbents.jsonl')) for r in rows(path)}
    if len(sources)!=len(batch):
        raise ValueError('The incumbent matrix is incomplete')
    with new(args.output,'competition.jsonl') as stream:
        for index,row in enumerate(batch):
            if index%args.shards!=args.shard:
                continue
            source=sources[row['id']]
            if source['status']!='FEASIBLE':
                write(stream,dict(id=row['id'],primary=row['primary'],status=source['status'],methods={}))
                continue
            if row['locked']:
                raise ValueError('Forbidden locked input')
            instance=restore(row,protocol,foundation)
            if source['sha256']!=instance.fingerprint():
                raise ValueError('The incumbent does not match the input')
            incumbent=checked_plan(instance,source['orders'],[[Stop(**s) for s in route] for route in source['routes']])
            n=str(row['size'])
            wall=settings['wall_s'][n]
            count=settings['removals'][n]
            start=perf_counter()
            selected,selection=resource_group(instance,incumbent,count,start+settings['selection_s'][n])
            selector_time=perf_counter()-start
            start=perf_counter()
            geo=geographic(instance,incumbent.orders,count,row['seed'])
            geo_time=perf_counter()-start
            schedule=[('relocate_swap',None),('classical_search',None),('analytic_resource',None),('analytic_geography',None),*seeds]
            Random(row['seed']).shuffle(schedule)
            results={}
            for method,seed in schedule:
                removed=geo if method=='analytic_geography' else selected
                surcharge=geo_time if method=='analytic_geography' else selector_time
                if method in ('relocate_swap','classical_search'):
                    surcharge=0.
                    removed=()
                started=perf_counter()
                deadline=started+wall-surcharge
                checksum=None
                if method=='relocate_swap':
                    plan,stats=best_local(instance,incumbent,deadline)
                elif method=='classical_search':
                    plan,stats=local_search(instance,incumbent,deadline)
                else:
                    partial=retained_orders(incumbent,removed)
                    if seed is None:
                        partial += ((),)*((instance.fleet_limit if settings['open_unused_slots'] else len(partial))-len(partial))
                        plan,complete,effort=ExactRepair(instance).solve(partial,removed,deadline=deadline,incumbent=incumbent)
                        stats=dict(exhausted_neighborhood=complete,**effort)
                    else:
                        model,checksum=models[method,seed]
                        seed_value=row['seed']+100003*seed
                        plan,stats=learned_repair(instance,incumbent,partial,model,method,brf,settings,deadline,seed_value)
                elapsed=surcharge+perf_counter()-started
                label=method if seed is None else f'{method}_{seed}'
                results[label]=dict(removed=removed,model_sha256=checksum,wall_s=elapsed,reported_overrun_s=max(0.,elapsed-wall),
                                    selection_s=surcharge,improved=plan.objective_h<incumbent.objective_h-TOL,
                                    result=plan_record(plan),stats=stats)
            write(stream,dict(id=row['id'],sha256=instance.fingerprint(),size=row['size'],primary=row['primary'],
                              energy=row['energy'],status='FEASIBLE',budget_s=wall,selection=selection,
                              incumbent=plan_record(incumbent),methods=results))
            stream.flush()


def benchmark(args,conf):
    config=conf['published']
    with (ROOT/'data/source/montoya_nafstad_2025.csv').open(encoding='utf-8',newline='') as handle:
        references={row['instance_id']:row for row in csv.DictReader(handle)}
    directory=ROOT/'dataset/montoya-et-al-2017'
    files=[file for file in official_files(directory) if file.stem in references]
    if len(files)!=len(references) or {int(r['size']) for r in references.values()}!=set(config['sizes']):
        raise ValueError('Reference coverage differs from the published-design matrix')
    with new(args.output,'benchmark.jsonl') as stream:
        for index,file in enumerate(files):
            if index%args.shards!=args.shard:
                continue
            instance=parse_montoya(file)
            reference=references[file.stem]
            if len(instance.customers)!=int(reference['size']):
                raise ValueError('Benchmark size mismatch')
            for wall in config['wall_s']:
                best=None
                milestones=[]
                started=perf_counter()
                deadline=started+wall
                solver=Classical(instance)

                def accept(candidate):
                    nonlocal best
                    orders=tuple(order for order,_ in candidate)
                    paths=tuple(plan.stops for _,plan in candidate)
                    check=validate_solution(instance,paths)
                    elapsed=perf_counter()-started
                    if elapsed>=wall:
                        return False
                    value=check.literature_h
                    if best is None or value<best[0]-TOL:
                        best=(value,Plan(orders,paths,check.objective_h))
                        milestones.append((elapsed,value))
                    return True

                solver.solve(wall_s=max(0.,deadline-perf_counter()),seed=850520000+index,
                             starts=config['starts'],move_evaluations=config['move_evals'],accept=accept)
                elapsed=perf_counter()-started
                dual,primal=float(reference['dual_h']),float(reference['primal_h'])
                kind='PUBLISHED_AT_REPORTED_PRECISION' if dual==primal and float(reference['reported_gap_pct'])==0 else 'PUBLISHED_BOUNDS'
                value=best[0] if best is not None else None
                write(stream,dict(id=instance.name,source_sha256=sha256(file.read_bytes()).hexdigest(),size=len(instance.customers),
                                  budget_s=wall,wall_s=elapsed,observed_overrun_s=max(0.,elapsed-wall),scope=kind,
                                  published_dual_h=dual,published_primal_h=primal,native_objective_h=value,
                                  gap_to_published_primal_pct=100*(value/primal-1) if value is not None else None,
                                  gap_over_published_dual_pct=100*(value/dual-1) if value is not None else None,
                                  reference_solver_time_s=float(reference['time_s']),milestones=milestones,
                                  status='FEASIBLE' if best else 'NO_COVER_WITHIN_BUDGET',exact_prices=solver.evaluations,
                                  result=plan_record(best[1]) if best else None))
                stream.flush()


def relocate_review(args, protocol, foundation):
    """Replay the one-step control with relocation to an unused vehicle included."""
    registered={r['id']:r for r in rows(args.root/'registry/instances.jsonl') if not r['locked']}
    with new(args.output,'relocate.jsonl') as stream:
        for file in sorted(args.root.glob('compare_[0-9]/competition.jsonl')):
            for row in rows(file):
                if not row['methods']:
                    continue
                instance=restore(registered[row['id']],protocol,foundation)
                baseline=row['incumbent']
                incumbent=checked_plan(instance,baseline['orders'],[[Stop(**s) for s in route] for route in baseline['paths']])
                started=perf_counter()
                plan,stats=best_local(instance,incumbent,started+row['budget_s'])
                elapsed=perf_counter()-started
                result=dict(removed=[],model_sha256=None,wall_s=elapsed,reported_overrun_s=max(0.,elapsed-row['budget_s']),
                            selection_s=0.,improved=plan.objective_h<incumbent.objective_h-TOL,
                            result=plan_record(plan),stats=stats)
                write(stream,dict(id=row['id'],sha256=instance.fingerprint(),budget_s=row['budget_s'],method=result))
                stream.flush()


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('compare','benchmark','relocate-review'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--root',type=Path)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--shards',type=int,default=1)
    parser.add_argument('--shard',type=int,default=0)
    args=parser.parse_args()
    conf,brf,protocol,foundation=setup()
    args.output.mkdir(parents=True,exist_ok=False)
    if args.command=='compare':
        contest(args,conf,brf,protocol,foundation)
    elif args.command=='relocate-review':
        relocate_review(args,protocol,foundation)
    else:
        benchmark(args,conf)
