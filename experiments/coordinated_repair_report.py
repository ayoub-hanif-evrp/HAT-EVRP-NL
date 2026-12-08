"""Independently validate the plans and reproduce the paired statistical summaries."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.coordinated_repair import BRF, CONFIG, setup
from experiments.v4_stage1 import ROOT, new, rows
from rf_nco.coordinated_repair import checked_plan
from rf_nco.data import parse_montoya
from rf_nco.validate import Stop, TIME_TOL_H, validate_solution
from rf_nco.v4_data import restore


ARMS=('relocate_swap','classical_search','analytic_resource','analytic_geography','scalar','forward','bidirectional')


def validate(i,row):
    paths=[[Stop(**s) for s in route] for route in row['paths']]
    plan=checked_plan(i,row['orders'],paths)
    if abs(plan.objective_h-row['objective_h'])>TIME_TOL_H:
        raise ValueError((i.name,'Objective validation failed'))
    return plan


def verify_movers(partial,result,retain_order):
    before={j:r for r,route in enumerate(partial) for j in route}
    after={j:r for r,route in enumerate(result.orders) for j in route}
    moved={j for j,r in before.items() if after[j]!=r}
    if retain_order:
        for r,route in enumerate(partial):
            stayed=tuple(j for j in route if j not in moved)
            retained=tuple(j for j in result.orders[r] if j in stayed)
            if stayed!=retained:
                raise ValueError('A retained customer order changed')
    return len(moved)


def audits(root,protocol,foundation):
    reports={}
    lookup={r['id']:r for r in rows(BRF/'validation_registry/instances.jsonl') if not r['locked']}
    initial={}
    for f in sorted(root.glob('audit_[0-9]/audit.jsonl')):
        for row in rows(f):
            key=row['id'],row['mode']
            i=restore(lookup[row['id']],protocol,foundation)
            initial[key]=i,row['partial']
            if row['result'] and verify_movers(row['partial'],validate(i,row['result']),True)!=row['minimum']:
                raise ValueError('Incorrect initial reassignment count')
    for phase in ('extended','assignment'):
        previous=reports
        reports={}
        for file in sorted(root.glob(f'{phase}_[0-9]/{phase}.jsonl')):
            for row in rows(file):
                key=row['id'],row['mode']
                i,partial=initial[key]
                for scope in ('anchored','unrestricted'):
                    record=row[scope]
                    if record['witness']:
                        actual=verify_movers(partial,validate(i,record['witness']),scope=='anchored')
                        if actual!=record['upper_bound'] or actual<record['lower_bound']:
                            raise ValueError((key,scope,'Incorrect repair bound'))
                    if record['upper_bound'] is not None and not record['witness']:
                        raise ValueError('A claimed upper bound requires a physical witness')
                    if key in previous:
                        old=previous[key][scope]
                        if record['lower_bound']<old['lower_bound'] or (old['upper_bound'] is not None and
                                (record['upper_bound'] is None or record['upper_bound']>old['upper_bound'])):
                            raise ValueError((key,scope,'Audit refinement weakened a known bound'))
                if key in reports:
                    raise ValueError((key,phase,'Duplicate audit record'))
                reports[key]=row
        if set(initial)!=set(reports) or len(initial)!=36:
            raise ValueError((phase,'Incomplete historical failure audit'))
    unresolved={key for key,row in reports.items() if not row['unrestricted']['exact']}
    for final in rows(root/'final_audit/final.jsonl'):
        record=final['unrestricted']
        cases=[(final['id'],mode) for mode in final['modes']]
        if len({tuple(map(tuple,initial[key][1])) for key in cases})!=1:
            raise ValueError('The resumed audit combined different partial allocations')
        for key in cases:
            unresolved.remove(key)
            i,partial=initial[key]
            old=reports[key]['unrestricted']
            if not old['lower_bound']<=record['lower_bound']<=record['upper_bound']<=old['upper_bound']:
                raise ValueError((key,'The resumed audit weakened a known bound'))
            if verify_movers(partial,validate(i,record['witness']),False)!=record['upper_bound']:
                raise ValueError((key,'Incorrect resumed reassignment count'))
            reports[key]['unrestricted']=record
    if unresolved:
        raise ValueError('Missing resumed audit record')
    anchored=Counter(str(r['anchored']['minimum']) for r in reports.values() if r['anchored']['minimum'] is not None)
    remaining=[dict(id=r['id'],mode=r['mode'],lower=r['anchored']['lower_bound'],upper=r['anchored']['upper_bound'])
               for r in reports.values() if r['anchored']['minimum'] is None]
    relaxed=Counter(str(r['unrestricted']['lower_bound']) for r in reports.values() if r['unrestricted']['exact'])
    free_bounds=[dict(id=r['id'],mode=r['mode'],lower=r['unrestricted']['lower_bound'],upper=r['unrestricted']['upper_bound'])
                 for r in reports.values() if not r['unrestricted']['exact']]
    return dict(cases=len(reports),anchored_optima=dict(sorted(anchored.items())),anchored_unresolved=remaining,
                unrestricted_optima=dict(sorted(relaxed.items())),unrestricted_unresolved=free_bounds,
                unrestricted_with_upper=sum(r['unrestricted']['upper_bound'] is not None for r in reports.values()))


def keys(method):
    return [f'{method}_{seed}' for seed in range(3)] if method in ARMS[-3:] else [method]


def paired(cases, method, control, count):
    def cost(row, name):
        return mean(row['methods'][key]['result']['objective_h'] for key in keys(name))
    effects=np.array([100*(1-cost(row,method)/cost(row,control)) for row in cases])
    indices=np.random.default_rng(850510811).integers(len(effects),size=(count,len(effects)))
    limit=1e-7
    return dict(cases=len(cases),mean_saving_pct=float(effects.mean()),
                ci95_pct=np.quantile(effects[indices].mean(axis=1),[.025,.975]).tolist(),
                wins=int((effects>limit).sum()),ties=int((abs(effects)<=limit).sum()),losses=int((effects< -limit).sum()))


def study(root,conf,protocol,foundation):
    registered={r['id']:r for r in rows(root/'registry/instances.jsonl') if not r['locked']}
    journals=[row for f in sorted(root.glob('compare_[0-9]/competition.jsonl')) for row in rows(f)]
    if len(journals)!=len(registered) or {r['id'] for r in journals}!=set(registered):
        raise ValueError('Missing or duplicate evaluation instances')
    review=list(rows(root/'relocate_review/relocate.jsonl'))
    relocate={r['id']:r for r in review}
    if len(relocate)!=len(review) or set(relocate)!={r['id'] for r in journals if r['methods']}:
        raise ValueError('Missing or duplicate relocate/swap review')
    supplied=[]
    times=[]
    for r in journals:
        if not r['methods']:
            continue
        i=restore(registered[r['id']],protocol,foundation)
        if r['sha256']!=i.fingerprint() or set(r['methods'])!={k for arm in ARMS for k in keys(arm)}:
            raise ValueError('Missing arm or mismatched registration')
        base=validate(i,r['incumbent'])
        upgraded=relocate[r['id']]
        old=validate(i,r['methods']['relocate_swap']['result'])
        if upgraded['sha256']!=r['sha256'] or upgraded['budget_s']!=r['budget_s'] or (
                upgraded['method']['stats']['exhausted_neighborhood'] and
                upgraded['method']['result']['objective_h']>old.objective_h+TIME_TOL_H):
            raise ValueError((r['id'],'Relocate/swap review did not preserve the original feasible moves'))
        r['methods']['relocate_swap']=upgraded['method']
        resource=r['methods']['analytic_resource']['removed']
        for method,result in r['methods'].items():
            final=validate(i,result['result'])
            if final.objective_h>base.objective_h+TIME_TOL_H:
                raise ValueError('A candidate replaced a strictly better incumbent')
            if any(method.startswith(arm) for arm in ARMS[-3:]) and result['removed']!=resource:
                raise ValueError('Neural and analytical removal sets differ')
            times.append(result['reported_overrun_s'])
        supplied.append(r)
    groups={}
    contrast=[]
    for scope,cases in (('all',supplied),('primary',[r for r in supplied if r['primary']])):
        metrics={}
        for method in ARMS:
            values=[(r,r['methods'][key]) for r in cases for key in keys(method)]
            gain=[100*(1-d['result']['objective_h']/r['incumbent']['objective_h']) for r,d in values]
            metrics[method]=dict(trials=len(gain),improvements=sum(d['improved'] for r,d in values),
                                 mean_incumbent_saving_pct=mean(gain),median_wall_s=median(d['wall_s'] for r,d in values),
                                 exhausted_neighborhood=sum(d['stats'].get('exhausted_neighborhood',False) for r,d in values))
        for method,control in [('analytic_resource','analytic_geography'),('analytic_resource','relocate_swap'),
                               ('analytic_resource','classical_search'),*((m,'analytic_resource') for m in ARMS[-3:])]:
            value=paired(cases,method,control,conf['analysis']['bootstrap_trials'])
            contrast.append(dict(scope=scope,method=method,control=control,**value))
        groups[scope]=metrics
    gate=next(x for x in contrast if x['scope']=='primary' and x['method']=='bidirectional')
    beyond=[r['id'] for r in supplied if r['methods']['relocate_swap']['stats']['exhausted_neighborhood']
            and r['methods']['relocate_swap']['result']['objective_h']-r['methods']['analytic_resource']['result']['objective_h']>TIME_TOL_H]
    return dict(statuses=dict(Counter(r['status'] for r in journals)),groups=groups,paired=contrast,
                beyond_certified_relocate_swap=beyond,valid_plans=len(times),maximum_cooperative_overrun_s=max(times),
                cooperative_overruns_above_1ms=sum(t>.001 for t in times),
                neural_gate_passed=gate['mean_saving_pct']>=conf['analysis']['minimum_neural_improvement_pct'] and gate['ci95_pct'][0]>0)


def benchmarks(root):
    folder=ROOT/'dataset/montoya-et-al-2017'
    ref=ROOT/'data/source/montoya_reference_snapshot.csv'
    with ref.open(encoding='utf-8',newline='') as f:
        other={r['instance_id']:float(r['reference_h']) for r in csv.DictReader(f) if r['reference_h']}
    original=[r for f in sorted(root.glob('benchmark_[0-9]/benchmark.jsonl')) for r in rows(f)]
    if len(original)!=120 or len({(r['id'],r['budget_s']) for r in original})!=120:
        raise ValueError('Incomplete published benchmark matrix')
    for r in original:
        if r['result'] is None:
            continue
        source=folder/f"{r['id']}.xml"
        if sha256(source.read_bytes()).hexdigest()!=r['source_sha256']:
            raise ValueError((r['id'],'Benchmark source has changed'))
        i=parse_montoya(source)
        plan=validate(i,r['result'])
        native=validate_solution(i,plan.paths).literature_h
        if abs(native-r['native_objective_h'])>TIME_TOL_H or any(t>=r['budget_s'] for t,_ in r['milestones']):
            raise ValueError('Benchmark objective or deadline violated')
    group=[]
    for size,wall in sorted({(r['size'],r['budget_s']) for r in original}):
        sample=[r for r in original if (r['size'],r['budget_s'])==(size,wall)]
        complete=[r for r in sample if r['result']]
        exactly=[r for r in complete if r['scope']=='PUBLISHED_AT_REPORTED_PRECISION']
        open_bounds=[r for r in complete if r['scope']=='PUBLISHED_BOUNDS']
        group.append(dict(size=size,wall_budget_s=wall,instances=len(sample),covers=len(complete),
                          published_exact_pairs=len(exactly),published_open_pairs=len(open_bounds),
                          exact_matches_rounded=sum(abs(r['native_objective_h']-r['published_primal_h'])<=.005001 for r in exactly),
                          exact_mean_gap_pct=mean(r['gap_to_published_primal_pct'] for r in exactly) if exactly else None,
                          open_mean_above_dual_pct=mean(r['gap_over_published_dual_pct'] for r in open_bounds) if open_bounds else None,
                          mean_gap_to_better_published_upper_pct=mean(100*(r['native_objective_h']/min(r['published_primal_h'],other.get(r['id'],float('inf')))-1)
                                                                    for r in complete) if complete else None,
                          median_wall_s=median(r['wall_s'] for r in sample),
                          maximum_cooperative_overrun_s=max(r['observed_overrun_s'] for r in sample)))
    return group


def main():
    arg=ArgumentParser(description=__doc__)
    arg.add_argument('--root',type=Path,required=True)
    arg.add_argument('--output',type=Path,required=True)
    a=arg.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    conf,_,protocol,foundation=setup()
    data=dict(audit=audits(a.root,protocol,foundation),competition=study(a.root,conf,protocol,foundation),
              published=benchmarks(a.root),protocol_sha256=sha256(CONFIG.read_bytes()).hexdigest())
    with new(a.output,'summary.json') as f:
        json.dump(data,f,indent=2)
        f.write('\n')
    with new(a.output,'paired.csv') as f:
        writer=csv.DictWriter(f,fieldnames=data['competition']['paired'][0].keys(),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data['competition']['paired'])


if __name__=='__main__':
    main()
