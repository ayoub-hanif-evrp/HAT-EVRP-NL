"""Revalidate the frozen Montoya campaign and produce tables and convergence figures."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.montoya_matrix import CONFIG, DATA, protocol
from experiments.montoya_run import campaign_jobs
from rf_nco._legacy.charging import check_route as check_wh_route
from rf_nco.charging import legacy_view
from rf_nco.data import parse_montoya
from rf_nco.instance import Kind
from rf_nco.validate import Stop, TIME_TOL_H, validate_solution


ROUNDING_H = .005001


def read(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def run_key(r):
    return r['id'],r['seed'],r['method']


def write_table(path, values):
    columns=list(dict.fromkeys(field for r in values for field in r))
    with path.open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=columns,lineterminator='\n')
        writer.writeheader()
        writer.writerows(values)


def check(registry, raw, settings, *, incomplete):
    expected={(r['id'],seed,method):budgets for r,seed,method,budgets in campaign_jobs(registry,settings)}
    known={r['id']:r for r in registry}
    keyed={run_key(r):r for r in raw}
    if len(keyed)!=len(raw) or not set(keyed)<=set(expected) or (not incomplete and set(keyed)!=set(expected)):
        raise ValueError('Campaign has a missing, duplicate or unexpected trial')
    instances={}
    seen={}
    rows=[]
    for key,r in sorted(keyed.items()):
        row=known[r['id']]
        if r['split']!=row['split'] or r['size']!=row['size']:
            raise ValueError((key,'Mismatched split or size'))
        budgets=expected[key]
        if 'error' in r:
            for budget in budgets:
                rows.append(dict(id=r['id'],seed=r['seed'],method=r['method'],size=r['size'],split=r['split'],
                                 budget_s=budget,trajectory_limit_s=budgets[-1],status='ERROR',error=r['error'],objective_h=None))
            continue
        if row['id'] not in instances:
            path=DATA/f'{row["id"]}.xml'
            if sha256(path.read_bytes()).hexdigest()!=row['input_sha256']:
                raise ValueError((row['id'],'Input changed'))
            instances[row['id']]=parse_montoya(path)
        i=instances[row['id']]
        if i.fingerprint()!=r['fingerprint'] or i.fingerprint()!=row['fingerprint']:
            raise ValueError((key,'Instance fingerprint changed'))
        if tuple(c['budget_s'] for c in r['checkpoints'])!=budgets:
            raise ValueError((key,'Budget mismatch'))
        history=r['history']
        if any(b[0]<a[0] or b[1]>=a[1] for a,b in zip(history,history[1:])):
            raise ValueError((key,'Non-monotone incumbent history'))
        for c in r['checkpoints']:
            known_incumbent=next((item for item in reversed(history) if item[0]<c['budget_s']),None)
            effort=c['effort']
            native=c['best_h']
            record=dict(id=r['id'],seed=r['seed'],method=r['method'],size=r['size'],split=r['split'],budget_s=c['budget_s'],
                        trajectory_limit_s=budgets[-1],status=c['status'],objective_h=native,time_to_best_s=c['time_to_best_s'],
                        pinned_upper_h=row['pinned_upper_h'],published_dual_h=row['published_dual_h'],
                        published_closed_at_precision=row['published_closed_at_precision'],
                        exact_charging_calls=effort.get('oracle_solver_executions',0)+effort.get('continuous_calls',0),
                        continuous_joins=effort.get('continuous_joins',0),direct_exact_prices=effort.get('direct_prices',0),
                        bound_calls=effort.get('gap_bounds',0),route_cache_hits=effort.get('pricing_hits',0),
                        search_move_candidates=effort.get('local_candidates',0),search_improving_moves=effort.get('local_moves',0),
                        split_starts=effort.get('splits',0),ruin_starts=effort.get('ruins',0),
                        assembly_calls=effort.get('assemblies',0),assembly_improvements=effort.get('assembly_improvements',0),
                        xml_startup_s=r['startup_xml_s'],final_wall_s=r['wall_s'],final_overrun_ms=r['overrun_s']*1000,
                        first_cover_s=history[0][0] if history else None)
            if native is not None:
                if known_incumbent!=[c['time_to_best_s'],native]:
                    raise ValueError((key,'Checkpoint does not match incumbent trace'))
                schedules=tuple(tuple(Stop(*s) for s in route) for route in c['schedules'])
                identity=r['id'],schedules
                if identity not in seen:
                    seen[identity]=validate_solution(i,schedules).literature_h
                if abs(seen[identity]-native)>TIME_TOL_H:
                    raise ValueError((key,'Native objective differs from independent simulation'))
                record.update(routes=c['routes'],travel_h=c['travel_h'],charging_h=c['charging_h'],
                              pinned_gap_pct=100*(native/row['pinned_upper_h']-1))
                for source,value in sorted(row['references_h'].items()):
                    record[source+'_gap_pct']=100*(native/value-1)
                dual=row['published_dual_h']
                if dual is not None:
                    record['dual_gap_pct']=100*(native/dual-1)
                    record['lower_bound_conflict']=native<dual-ROUNDING_H
                    record['published_optimum_match']=row['published_closed_at_precision'] and abs(native-dual)<=ROUNDING_H
                record['improves_pinned_upper']=native<row['pinned_upper_h']-ROUNDING_H
            elif known_incumbent is not None or c['status']=='FEASIBLE':
                raise ValueError((key,'Missing validated schedule'))
            rows.append(record)
    return rows,len(expected),len(seen)


def summaries(rows):
    grouping=defaultdict(list)
    for r in rows:
        grouping['all',r['method'],r['size'],r['budget_s']].append(r)
        grouping[r['split'],r['method'],r['size'],r['budget_s']].append(r)
    report=[]
    for (scope,method,size,cut),group in sorted(grouping.items()):
        valid=[r for r in group if r['objective_h'] is not None]
        by_id=defaultdict(list)
        for r in valid:
            by_id[r['id']].append(r)
        best=[min(runs,key=lambda r:r['objective_h']) for runs in by_id.values()]
        row=dict(scope=scope,method=method,size=size,budget_s=cut,trials=len(group),feasible=len(valid),
                 instances=len({r['id'] for r in group}),instances_feasible=len(best),
                 mean_pinned_gap_pct=mean(mean(r['pinned_gap_pct'] for r in runs) for runs in by_id.values()) if valid else None,
                 mean_best_seed_gap_pct=mean(r['pinned_gap_pct'] for r in best) if best else None,
                 median_time_to_best_s=median(r['time_to_best_s'] for r in valid) if valid else None,
                 median_exact_charging_calls=median(r['exact_charging_calls'] for r in valid) if valid else None,
                 matches_at_published_precision=sum(r.get('published_optimum_match',False) for r in best),
                 improvements_over_pinned_uppers=sum(r['improves_pinned_upper'] for r in best),
                 published_closed_among_feasible=sum(r['published_closed_at_precision'] for r in best))
        for source in ('froger_ils','wang_author_ils_sp','nafstad_primal','dual'):
            vals=[r[source+'_gap_pct'] for r in valid if source+'_gap_pct' in r]
            row['mean_'+source+'_gap_pct']=mean(vals) if vals else None
        report.append(row)
    return report


def pairs(rows, *, equal_horizon=False):
    by_key={(r['method'],r['id'],r['seed'],r['budget_s']):r for r in rows if r['split']=='evaluation'}
    effects=defaultdict(lambda:defaultdict(list))
    for name,key in by_key.items():
        method,ident,seed,cut=name
        if method!='control':
            continue
        alt=by_key.get(('screen',ident,seed,cut))
        if alt is None or (equal_horizon and alt['trajectory_limit_s']!=key['trajectory_limit_s']):
            continue
        for size in ('all',key['size']):
            effects[size,cut][ident].append((alt,key))
    report=[]
    for (size,cut), group in sorted(effects.items(),key=lambda item:(str(item[0][0]),item[0][1])):
        wins=[]
        calls=[]
        coverage=[0,0,0]
        for cell in group.values():
            valid=[]
            for candidate,control in cell:
                a,b=candidate['objective_h'],control['objective_h']
                coverage[0]+=a is not None
                coverage[1]+=b is not None
                if a is not None and b is not None:
                    coverage[2]+=1
                    valid.append((100*(1-a/b),candidate['exact_charging_calls'],control['exact_charging_calls']))
            if valid:
                wins.append(mean(x[0] for x in valid))
                calls.append(tuple(mean(x[col] for x in valid) for col in (1,2)))
        values=np.asarray(wins)
        rng=np.random.default_rng(680091)
        ci=np.quantile(values[rng.integers(len(values),size=(10000,len(values)))].mean(axis=1),[.025,.975]) if len(values) else (None,None)
        report.append(dict(size=size,budget_s=cut,instances=len(group),paired_feasible_instances=len(values),
                           trials=sum(map(len,group.values())),feasible_screen=coverage[0],feasible_control=coverage[1],
                           jointly_feasible=coverage[2],mean_saving_pct=float(values.mean()) if len(values) else None,
                           ci95_low=ci[0],ci95_high=ci[1],wins=int(sum(values>1e-6)),ties=int(sum(abs(values)<=1e-6)),
                           losses=int(sum(values< -1e-6)),
                           exact_calls_screen=sum(x[0] for x in calls),exact_calls_control=sum(x[1] for x in calls)))
    return report


def convergence(raw, registry, output, *, sizes):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    baseline={r['id']:r['pinned_upper_h'] for r in registry}
    cuts=np.geomspace(.1,300,100)
    fig,axes=plt.subplots(2,3,figsize=(11,6),sharex=True,layout='constrained')
    table=[]
    for size,axis in zip(sizes,axes.flat,strict=True):
        for method,color in (('screen','#00665e'),('control','#a15027')):
            jobs=[r for r in raw if r['split']=='evaluation' and r['size']==size and r['method']==method and 'error' not in r]
            x,y=[],[]
            for timestamp in cuts:
                eligible=[r for r in jobs if r['checkpoints'][-1]['budget_s']+TIME_TOL_H>=timestamp]
                if method=='control' and timestamp>60.:
                    continue
                gains=[]
                for r in eligible:
                    value=next((v for at,v in reversed(r['history']) if at<timestamp),None)
                    if value is not None:
                        gains.append(100*(value/baseline[r['id']]-1))
                table.append(dict(size=size,method=method,seconds=timestamp,eligible=len(eligible),covered=len(gains),
                                  mean_gap_pct=mean(gains) if gains else None))
                if gains:
                    x.append(timestamp)
                    y.append(mean(gains))
            axis.plot(x,y,label='Charging-gap screen' if method=='screen' else 'Linear screening',lw=1.9,color=color)
        axis.set_title(f'{size} customers')
        axis.set_xscale('log')
        axis.set_yscale('symlog',linthresh=.5)
        axis.axhline(0,linewidth=.65,color='.5')
        axis.grid(True,alpha=.22)
    axes[0,0].legend(loc='upper right',fontsize=8)
    for axis in axes[-1]:
        axis.set_xticks([.1,1,10,60,300],labels=['0.1','1','10','60','300'])
    fig.supxlabel('Elapsed solver time (s)')
    fig.supylabel('Mean gap to pinned published upper bounds (%)')
    fig.savefig(output/'convergence.png',dpi=180)
    fig.savefig(output/'convergence.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
    return table


def save_witnesses(path, raw, registry):
    references={r['id']:r for r in registry}
    winners={}
    for run in raw:
        if 'error' in run:
            continue
        for cutoff in run['checkpoints']:
            value=cutoff['best_h']
            if value is None:
                continue
            key=run['id'],run['method']
            merit=value,cutoff['time_to_best_s'],run['seed']
            if key not in winners or merit<winners[key][0]:
                winners[key]=merit,cutoff
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        for (name,method),((value,elapsed,seed),cutoff) in sorted(winners.items()):
            source=references[name]
            obj=dict(id=name,method=method,seed=seed,budget_s=cutoff['budget_s'],time_to_best_s=elapsed,
                     objective_h=value,pinned_upper_h=source['pinned_upper_h'],input_sha256=source['input_sha256'],
                     schedules=cutoff['schedules'])
            stream.write(json.dumps(obj,separators=(',',':'),allow_nan=False)+'\n')


def double_check_references(candidates, raw):
    lookup={run_key(r):r for r in raw}
    for r in candidates:
        source=lookup[run_key(r)]
        cutoff=next(c for c in source['checkpoints'] if c['budget_s']==r['budget_s'])
        instance=parse_montoya(DATA/f'{r["id"]}.xml')
        legacy=legacy_view(instance)
        physical=[]
        for schedule in cutoff['schedules']:
            stops=tuple((node,charge*1000 if instance.nodes[node].kind==Kind.STATION else None) for node,charge in schedule)
            simulated=check_wh_route(legacy,stops)
            if not simulated.feasible:
                raise ValueError((r['id'],'Independent Wh simulator rejected a reference comparison'))
            physical.append(simulated.duration_hours)
        cost=fsum(physical)-fsum(instance.nodes[j].service_h for j in instance.customers)
        if abs(cost-r['objective_h'])>TIME_TOL_H:
            raise ValueError((r['id'],'Independent Wh simulator disagrees with native objective'))
        r['wh_simulated_objective_h']=cost


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--registry',type=Path,required=True)
    parser.add_argument('--raw',type=Path,nargs='+',required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--incomplete',action='store_true')
    args=parser.parse_args()
    registry=read(args.registry)
    raw=[r for file in args.raw for r in read(file)]
    settings=protocol()
    rows,n,unique=check(registry,raw,settings,incomplete=args.incomplete)
    args.output.mkdir(parents=True,exist_ok=False)
    write_table(args.output/'trials.csv',rows)
    write_table(args.output/'by_size.csv',summaries(rows))
    write_table(args.output/'ablation.csv',pairs(rows))
    write_table(args.output/'ablation_equal_horizon.csv',pairs(rows,equal_horizon=True))
    write_table(args.output/'convergence.csv',convergence(raw,registry,args.output,sizes=settings['sizes']))
    save_witnesses(args.output/'best_solutions.jsonl',raw,registry)
    candidates=[r for r in rows if r.get('improves_pinned_upper',False) or r.get('lower_bound_conflict',False)]
    improvements={}
    for r in candidates:
        if r['id'] not in improvements or r['objective_h']<improvements[r['id']]['objective_h']:
            improvements[r['id']]=r
    double_check_references(improvements.values(),raw)
    write_table(args.output/'reference_checks.csv',list(improvements.values()))
    with (args.output/'summary.json').open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(dict(expected_runs=n,recorded_runs=len(raw),trial_cutoffs=len(rows),
                       unique_validated_schedules=unique,feasible_trial_cutoffs=sum(r['status']=='FEASIBLE' for r in rows),
                       error_runs=sum('error' in r for r in raw),
                       protocol_sha256=sha256(CONFIG.read_bytes()).hexdigest(),
                       registry_sha256=sha256(args.registry.read_bytes()).hexdigest(),
                       runs=[dict(file=p.name,sha256=sha256(p.read_bytes()).hexdigest()) for p in args.raw]),
                  stream,indent=2)
        stream.write('\n')


if __name__=='__main__':
    main()
