"""Revalidate both campaigns and summarize the final solver and matched components."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from math import fsum
from pathlib import Path
from statistics import mean, median
import csv
import json

import numpy as np

from experiments.montoya_final import ablation_population, rows, settings
from experiments.montoya_matrix import DATA, ROOT, read_csv
from experiments.montoya_report import ROUNDING_H, write_table
from rf_nco._legacy.charging import check_route as check_wh_route
from rf_nco.charging import legacy_view
from rf_nco.data import parse_montoya
from rf_nco.instance import Kind
from rf_nco.validate import TIME_TOL_H, Stop, validate_solution


def references(registry):
    kancharla=read_csv('montoya_kancharla_appendix.csv')
    taverna=read_csv('montoya_taverna_appendix.csv')
    if set(kancharla)!=set(registry) or set(taverna)!={n for n,r in registry.items() if r['size']<=80}:
        raise ValueError('Literature references do not match the native instance files')
    indexed={}
    for name,row in registry.items():
        supplied={**row['references_h'],'kancharla_alns':float(kancharla[name]['alns_best_h'])}
        if name in taverna:
            record=taverna[name]
            supplied.update({f'appendix_{key[:-2]}':float(record[key]) for key in
                             ('heuristic_upper_h','froger_milp_upper_h','taverna_upper_h') if record[key]})
        indexed[name]=supplied,min(supplied.values())
    return indexed


def expected(registry,mode,design):
    if mode=='confirmation':
        return {(r['id'],seed,'complete'):tuple(design['confirmation_budgets_s'])
                for r in registry for seed in design['confirmation_seeds']}
    if mode=='discovery':
        return {(name,design['confirmation_seeds'][2],'complete'):(300,design['long_discovery_s'])
                for name in design['long_discovery_ids']}
    chosen,spec=ablation_population(registry)
    return {(r['id'],seed,arm):tuple(spec['budgets_s']) for r in chosen for seed in spec['seeds'] for arm in spec['arms']}


def validate(root, entries, design, mode, checkers, pinned, *, incomplete=False):
    source = rows(root)
    keys = expected(list(entries.values()),mode,design)
    actual={}
    for value in source:
        key=value['id'],value['seed'],value['arm']
        if key not in keys or key in actual:
            raise ValueError((key,'Unexpected or duplicate trial'))
        actual[key]=value
    if set(actual)!=set(keys) and not incomplete:
        raise ValueError((mode,'Incomplete experiment matrix',len(actual),len(keys)))
    results=[]
    for key,value in sorted(actual.items()):
        entry=entries[value['id']]
        ref,reviewed=pinned[value['id']]
        if entry['split']!=value['split'] or entry['size']!=value['size'] or 'error' in value:
            raise ValueError((key,'Failed experiment or changed instance identity',value.get('error')))
        if value['id'] not in checkers:
            path=DATA/f'{value["id"]}.xml'
            if sha256(path.read_bytes()).hexdigest()!=entry['input_sha256']:
                raise ValueError((value['id'],'Changed source XML'))
            checkers[value['id']]=parse_montoya(path),{}
        i,verified=checkers[value['id']]
        if value['fingerprint']!=entry['fingerprint'] or i.fingerprint()!=entry['fingerprint']:
            raise ValueError((key,'Changed instance fingerprint'))
        history=value['history']
        if any(a[0]>=b[0] or a[1]<=b[1] for a,b in zip(history,history[1:])):
            raise ValueError((key,'Nonmonotone incumbent history'))
        if tuple(r['budget_s'] for r in value['checkpoints'])!=keys[key]:
            raise ValueError((key,'Wrong budgets'))
        for cut in value['checkpoints']:
            objective=cut['best_h']
            time=cut['time_to_best_s']
            witness=next((r for r in reversed(history) if r[0]<cut['budget_s']),None)
            row=dict(experiment=mode,id=value['id'],size=value['size'],split=value['split'],seed=value['seed'],arm=value['arm'],
                     budget_s=cut['budget_s'],status=cut['status'],objective_h=objective,time_to_best_s=time,
                     terminal_wall_s=value['wall_s'],terminal_overrun_s=value['overrun_s'],pinned_upper_h=entry['pinned_upper_h'],
                     expanded_upper_h=reviewed,published_dual_h=entry['published_dual_h'])
            for counter in ('oracle_solver_executions','continuous_calls','pricing_requests','gap_bounds','local_candidates',
                            'assembly_improvements','regional_assemblies','regional_improvements'):
                row[counter]=cut['effort'].get(counter,0)
            if objective is None:
                if witness is not None or cut['status']=='FEASIBLE':
                    raise ValueError((key,'Omitted validated checkpoint'))
            else:
                if [time,objective]!=witness or cut['status']!='FEASIBLE':
                    raise ValueError((key,'Checkpoint and validated incumbent trace differ'))
                route=tuple(tuple(Stop(*s) for s in r) for r in cut['schedules'])
                if route not in verified:
                    verified[route]=validate_solution(i,route).literature_h
                if abs(verified[route]-objective)>TIME_TOL_H:
                    raise ValueError((key,'Independent simulator disagrees'))
                row.update(pinned_gap_pct=100*(objective/entry['pinned_upper_h']-1),expanded_gap_pct=100*(objective/reviewed-1),
                           matches_published=entry['published_closed_at_precision'] and abs(objective-entry['published_dual_h'])<=ROUNDING_H,
                           improves_expanded=objective<reviewed-ROUNDING_H,
                           below_published_dual=entry['published_dual_h'] is not None and objective<entry['published_dual_h']-ROUNDING_H)
                for name,upper in ref.items():
                    row[f'gap_{name}_pct']=100*(objective/upper-1)
            results.append(row)
    return source,results


def summaries(trials):
    groups=defaultdict(list)
    for r in trials:
        for split in ('all',r['split']):
            groups[r['experiment'],split,r['arm'],r['size'],r['budget_s']].append(r)
    output=[]
    for (experiment,scope,arm,size,budget), group in sorted(groups.items()):
        feasible=[r for r in group if r['objective_h'] is not None]
        by_id=defaultdict(list)
        for r in feasible:
            by_id[r['id']].append(r)
        best=[min(g,key=lambda r:r['objective_h']) for g in by_id.values()]
        out=dict(experiment=experiment,scope=scope,arm=arm,size=size,budget_s=budget,trajectories=len(group),
                 feasible=len(feasible),instances=len({r['id'] for r in group}),covered_instances=len(best),
                 median_time_to_best_s=median(r['time_to_best_s'] for r in feasible) if feasible else None,
                 median_exact_prices=median(r['oracle_solver_executions']+r['continuous_calls'] for r in group),
                 published_matches=sum(r['matches_published'] for r in best),improvements=sum(r['improves_expanded'] for r in best))
        for label in ('pinned','expanded'):
            out[f'mean_{label}_gap_pct']=mean(mean(r[f'{label}_gap_pct'] for r in g) for g in by_id.values()) if feasible else None
            out[f'best_seed_{label}_gap_pct']=mean(r[f'{label}_gap_pct'] for r in best) if best else None
        reference_gaps=sorted({key for r in feasible for key in r if key.startswith('gap_') and key.endswith('_pct')})
        for key in reference_gaps:
            case_gaps=[[r[key] for r in group if key in r] for group in by_id.values()]
            out['mean_'+key]=mean(mean(values) for values in case_gaps if values)
        output.append(out)
    return output


def paired(trials):
    lookup={(r['id'],r['seed'],r['budget_s'],r['arm']):r for r in trials}
    report=[]
    for newer,older in (('prepared','stock'),('access','prepared'),('complete','access'),('complete','stock')):
        effects=defaultdict(lambda:defaultdict(list))
        for id,seed,cut,arm in lookup:
            if arm!=newer or (id,seed,cut,older) not in lookup:
                continue
            a,b=lookup[id,seed,cut,newer],lookup[id,seed,cut,older]
            for n in ('all',str(a['size'])):
                effects[n,cut][id].append((a,b))
        for (size,cut),pairs in sorted(effects.items()):
            obj=[]
            workload=[]
            for group in pairs.values():
                joint=[(a,b) for a,b in group if a['objective_h'] is not None and b['objective_h'] is not None]
                if joint:
                    obj.append(mean(100*(1-a['objective_h']/b['objective_h']) for a,b in joint))
                    workload.append(tuple(mean(r[position]['oracle_solver_executions'] for r in joint) for position in (0,1)))
            scores=np.asarray(obj)
            rng=np.random.default_rng(9571)
            ci=np.quantile(scores[rng.integers(len(scores),size=(10000,len(scores)))].mean(axis=1),[.025,.975]) if len(scores) else (None,None)
            count_new,count_old=(sum(v[i] for v in workload) for i in (0,1))
            report.append(dict(size=size,budget_s=cut,newer=newer,older=older,instances=len(pairs),joint_instances=len(scores),
                               mean_objective_saving_pct=mean(obj) if obj else None,ci_low=ci[0],ci_high=ci[1],
                               exact_prices_new=count_new,exact_prices_old=count_old,
                               exact_prices_change_pct=100*(count_new/count_old-1) if count_old else None))
    return report


def version_comparison(trials, prior):
    earlier=defaultdict(list)
    for run in prior:
        if run.get('method')=='screen' and run.get('split')=='evaluation':
            for r in run['checkpoints']:
                if r['best_h'] is not None:
                    earlier[run['id'],r['budget_s']].append(r['best_h'])
    current=defaultdict(list)
    for r in trials:
        if r['experiment']=='confirmation' and r['split']=='evaluation' and r['objective_h'] is not None:
            current[r['id'],r['size'],r['budget_s']].append(r['objective_h'])
    groups=defaultdict(list)
    for (name,size,cut), objectives in current.items():
        if earlier[name,cut]:
            saving=100*(1-mean(objectives)/mean(earlier[name,cut]))
            groups[str(size),cut].append(saving)
            groups['all',cut].append(saving)
    rng=np.random.default_rng(981737)
    output=[]
    for (size,cut), values in sorted(groups.items()):
        sample=np.asarray(values)
        lo,hi=np.quantile(sample[rng.integers(len(sample),size=(10000,len(sample)))].mean(axis=1),[.025,.975])
        output.append(dict(size=size,budget_s=cut,instances=len(sample),mean_objective_saving_pct=float(sample.mean()),
                           ci95_low=float(lo),ci95_high=float(hi),wins=int(sum(sample>1e-7)),
                           ties=int(sum(abs(sample)<=1e-7)),losses=int(sum(sample< -1e-7))))
    return output


def convergence(current, prior, registry, references, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    points=np.unique(np.concatenate((np.geomspace(.25,300,105),(1,10,60,300))))
    fig,panels=plt.subplots(2,3,figsize=(11,6),sharex=True,layout='constrained')
    table=[]
    for n,axis in zip(sorted({r['size'] for r in registry.values()}),panels.flat,strict=True):
        series=(('Final solver',current,'#08685d'),('Previous solver',prior,'#a65827'))
        for label,all_rows,color in series:
            runs=[r for r in all_rows if r['size']==n and r['split']=='evaluation' and
                  r.get('method','screen')=='screen' and 'history' in r]
            x,y=[],[]
            for timestamp in points:
                available=[]
                for r in runs:
                    value=next((cost for t,cost in reversed(r['history']) if t<timestamp),None)
                    if value is not None:
                        available.append(100*(value/references[r['id']][1]-1))
                if available:
                    x.append(timestamp)
                    y.append(mean(available))
                table.append(dict(solver=label,size=n,seconds=timestamp,valid=len(available),trials=len(runs),
                                  expanded_gap_pct=mean(available) if available else None))
            axis.plot(x,y,color=color,label=label,linewidth=1.7)
        axis.set_title(f'{n} customers')
        axis.set_xscale('log')
        axis.set_yscale('symlog',linthresh=.5)
        axis.axhline(0,color='.5',linewidth=.6)
        axis.grid(alpha=.24)
    for axis in panels[-1]:
        axis.set_xticks([1,10,60,300],labels=['1','10','60','300'])
    panels[0,0].legend(fontsize=8)
    fig.supxlabel('Elapsed solver time (s)')
    fig.supylabel('Mean gap to reviewed published upper bounds (%)')
    fig.savefig(output/'convergence.pdf',metadata={'CreationDate':None,'ModDate':None})
    fig.savefig(output/'convergence.png',dpi=180)
    plt.close(fig)
    return table


def save_witnesses(raw, prior, refs, entries, output):
    best={}
    for label,group in (*raw,('previous',prior)):
        for run in group:
            for cutoff in run['checkpoints']:
                cost=cutoff['best_h']
                if cost is None:
                    continue
                name=run['id']
                key=(name,label)
                merit=cost,cutoff['time_to_best_s'],run['seed']
                if key not in best or merit<best[key][0]:
                    best[key]=merit,cutoff
    comparisons=[]
    with (output/'best_schedules.jsonl').open('x',encoding='utf-8',newline='\n') as witnesses:
        for (name,label),((cost,elapsed,seed),r) in sorted(best.items()):
            references,reviewed=refs[name]
            record=dict(id=name,experiment=label,best_h=cost,time_to_best_s=elapsed,budget_s=r['budget_s'],seed=seed,
                        reviewed_upper_h=reviewed,input_sha256=entries[name]['input_sha256'],schedules=r['schedules'])
            witnesses.write(json.dumps(record,separators=(',',':'))+'\n')
            dual=entries[name]['published_dual_h']
            if cost>=reviewed-ROUNDING_H and (dual is None or cost>=dual-ROUNDING_H):
                continue
            i=parse_montoya(DATA/f'{name}.xml')
            wh=legacy_view(i)
            checks=[]
            for path in r['schedules']:
                checked=check_wh_route(wh,tuple((v,q*1000 if i.nodes[v].kind==Kind.STATION else None) for v,q in path))
                if not checked.feasible:
                    raise ValueError((name,'Second validator disagrees'))
                checks.append(checked.duration_hours)
            value=fsum(checks)-fsum(n.service_h for n in i.nodes)
            if abs(value-cost)>TIME_TOL_H:
                raise ValueError((name,'Second simulator objective differs'))
            comparisons.append({k:v for k,v in record.items() if k!='schedules'}|
                               dict(independent_wh_objective_h=value,published_dual_h=dual,
                                    reference_sources=';'.join(sorted(k for k,v in references.items() if v==reviewed))))
    return comparisons


def portfolio_observations(path, confirmation, registry, refs, checkers):
    spec=json.loads((ROOT/'configs/montoya_portfolio.json').read_text(encoding='utf-8'))
    expected={r['id'] for r in registry.values() if r['size'] in spec['population']['sizes'] or
              r['id'] in spec['population']['extra_ids']}
    prior=defaultdict(list)
    for run in confirmation:
        prior[run['id']].extend(c['best_h'] for c in run['checkpoints'] if c['best_h'] is not None)
    raw=rows(path)
    if len(raw)!=len(expected) or {r['id'] for r in raw}!=expected:
        raise ValueError('Incomplete five-seed recombination experiment')
    trials=[]
    witness=[]
    for r in sorted(raw,key=lambda x:x['id']):
        name=r['id']
        clock=spec['additional_seconds_per_instance']
        if r['seeds']!=spec['frozen_confirmation_seeds'] or r['budget_s']!=clock or abs(min(prior[name])-r['initial_h'])>TIME_TOL_H:
            raise ValueError((name,'Wrong starting incumbent, budget or seed count'))
        times=[0.,*(t for t,_ in r['milestones'])]
        costs=[r['initial_h'],*(v for _,v in r['milestones'])]
        if costs[-1]!=r['best_h'] or times[-1]>=clock or any(a<=b for a,b in zip(costs,costs[1:])):
            raise ValueError((name,'Invalid recombination trace'))
        i,cache=checkers[name]
        route=tuple(tuple(Stop(*s) for s in path) for path in r['schedules'])
        if route not in cache:
            cache[route]=validate_solution(i,route).literature_h
        if abs(r['best_h']-cache[route])>TIME_TOL_H:
            raise ValueError((name,'Recombined solution failed physical validation'))
        data={k:v for k,v in r.items() if k not in ('schedules','milestones')}
        data.update(reviewed_upper_h=refs[name][1],expanded_gap_pct=100*(r['best_h']/refs[name][1]-1),
                    saving_pct=100*(1-r['best_h']/r['initial_h']),best_extra_seconds=times[-1])
        trials.append(data)
        witness.append(dict(id=name,seed=56239,checkpoints=[dict(best_h=r['best_h'],time_to_best_s=times[-1],
                                                                budget_s=clock,schedules=r['schedules'])]))
    return trials,witness


def main(args):
    design=settings()
    registry={r['id']:r for r in rows(ROOT/design['registry'])}
    refs=references(registry)
    checkers={}
    raw=[]
    trials=[]
    for mode in ('confirmation','ablation','discovery'):
        path=getattr(args,mode)
        if path is None:
            continue
        source,values=validate(path,registry,design,mode,checkers,refs,incomplete=args.incomplete)
        raw.append((mode,source))
        trials.extend(values)
    old=rows(ROOT/'results/montoya_search/confirmation_raw.jsonl')
    args.output.mkdir(parents=True,exist_ok=False)
    witness_raw=raw
    if args.portfolio:
        observations,results=portfolio_observations(args.portfolio,dict(raw)['confirmation'],registry,refs,checkers)
        write_table(args.output/'portfolio.csv',observations)
        witness_raw=[*raw,('portfolio',results)]
    write_table(args.output/'trials.csv',trials)
    write_table(args.output/'summary.csv',summaries(trials))
    write_table(args.output/'ablation.csv',paired([r for r in trials if r['experiment']=='ablation']))
    write_table(args.output/'version_comparison.csv',version_comparison(trials,old))
    write_table(args.output/'references.csv',[dict(id=n,old_upper_h=registry[n]['pinned_upper_h'],reviewed_upper_h=p[1],**p[0])
                                              for n,p in sorted(refs.items())])
    write_table(args.output/'published_upper_checks.csv',save_witnesses(witness_raw,old,refs,registry,args.output))
    write_table(args.output/'convergence.csv',convergence(dict(raw)['confirmation'],old,registry,refs,args.output))
    with (args.output/'validation.json').open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(dict(runs={key:len(r) for key,r in witness_raw},checkpoints=len(trials),validated=sum(r['objective_h'] is not None for r in trials),
                       physical_schedules=sum(len(cache) for _,cache in checkers.values())),stream,indent=2)
        stream.write('\n')


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--confirmation',type=Path,required=True)
    parser.add_argument('--ablation',type=Path)
    parser.add_argument('--discovery',type=Path)
    parser.add_argument('--portfolio',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--incomplete',action='store_true')
    main(parser.parse_args())
