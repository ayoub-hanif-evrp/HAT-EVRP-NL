"""Freeze matched controls and analyze validated, completed HAT-RL matrices."""

from argparse import ArgumentParser
from collections import defaultdict
import csv
from hashlib import sha256
from math import isfinite
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.rl_benchmark import ANALYTICAL, CONFIG, LEARNED, ROOT, read_lines


def write_json(path,value):
    with path.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write('\n')


def flatten(runs, refs):
    output = []
    for row in runs:
        if 'error' in row:
            row = row | dict(fit_seed=None,wall_s=None,terminal_overrun_s=None,end_to_end_worker_s=None,effort={},
                             checkpoints=[dict(cut_s=cut,status='ERROR',objective_h=None,time_to_best_s=None,effort={})
                                          for cut in row['cuts_s']])
        for record in row['checkpoints']:
            name = row['id']
            cost = record['objective_h']
            ref = refs.get(name)
            out = dict(id=name,arm=row['arm'],size=row['size'],seed=row['seed'],fit_seed=row['fit_seed'],
                       split=row['split'],profile=row['draw']['profile'] if row['draw'] else 'native',
                       shifted=bool(row['draw'] and row['draw']['shifted_curves']),cut_s=record['cut_s'],
                       status=record['status'],objective_h=cost,time_to_best_s=record['time_to_best_s'],
                       wall_s=row['wall_s'],terminal_overrun_s=row['terminal_overrun_s'],
                       peak_rss_bytes=row.get('peak_rss_bytes'),
                       end_to_end_worker_s=row['end_to_end_worker_s'],
                       charging_h=record.get('charging_h'),wh_objective_h=record.get('wh_objective_h'),
                       checked_gap_pct=100*(cost/ref-1) if cost is not None and ref else None)
            out.update({key:record['effort'].get(key,0) for key in ('oracle_solver_executions','continuous_calls','gap_bounds')})
            out.update({key:row['effort'].get(key,0) for key in ('group_decisions','regional_new_columns','delayed_columns_used',
                                                               'regional_time_s','feature_seconds','selector_seconds')})
            output.append(out)
    return output


def screen(rows):
    expected = {'B1','B2',*ANALYTICAL}
    if set(r['arm'] for r in rows)!=expected:
        raise ValueError('Missing a registered selector')
    if len(rows)!=18*2*len(expected) or len({(r['id'],r['seed'],r['arm']) for r in rows})!=len(rows):
        raise ValueError('Incomplete or duplicate registered selector screen')
    baseline = {(r['id'],r['seed']):r['objective_h'] for r in rows if r['arm']=='B2'}
    output = {}
    for arm in sorted(expected):
        data = [r for r in rows if r['arm']==arm]
        successful = [r for r in data if r['objective_h'] is not None]
        ratios = [r['objective_h']/baseline[r['id'],r['seed']] for r in successful if baseline[r['id'],r['seed']] is not None]
        output[arm] = {'coverage':len(successful),'ratio_to_geographical':mean(ratios) if ratios else None}
    winner = min((a for a in expected if a!='B1'),key=lambda a:(-output[a]['coverage'],output[a]['ratio_to_geographical'],a))
    return winner,output


def freeze(args):
    design = json.loads(CONFIG.read_text(encoding='utf-8'))
    screen_records = read_lines(args.selectors)
    if any('error' in r for r in screen_records):
        raise ValueError('Resolve selector execution failures before freezing')
    winner, comparison = screen(flatten(screen_records,{}))
    weights = {}
    for arm in LEARNED:
        weights[arm] = []
        for seed in design['fit_seeds']:
            directory = args.fits/f'{arm}-{seed}'
            evidence = read_lines(directory/'training.jsonl')
            if evidence[-1]['kind']!='finished' or not evidence[-1]['actor_key_change_l2']:
                raise ValueError(f'Incomplete PPO fit {arm} {seed}')
            model = directory/'selected.pt'
            weights[arm].append((model.as_posix(),sha256(model.read_bytes()).hexdigest()))
    resource = min(ANALYTICAL,key=lambda arm:(-comparison[arm]['coverage'],comparison[arm]['ratio_to_geographical'],arm))
    manifest = dict(strongest_shared=winner,strongest_resource=resource,selector_screen=comparison,models=weights,
                    protocol_sha256=sha256(CONFIG.read_bytes()).hexdigest(),
                    selector_record_sha256=sha256(args.selectors.read_bytes()).hexdigest(),
                    inference='greedy joint path with registered per-run permutation and search seed')
    write_json(args.output,manifest)


def grouped_results(rows):
    groups = defaultdict(list)
    for row in rows:
        for split in ('all',row['split']):
            groups[row['arm'],row['size'],row['cut_s'],split].append(row)
    output = []
    for (arm,size,cut,split), group in sorted(groups.items()):
        solved = [r for r in group if r['objective_h'] is not None]
        cases = defaultdict(list)
        for row in solved:
            cases[row['id']].append(row)
        gaps = [[r['checked_gap_pct'] for r in trial if r['checked_gap_pct'] is not None] for trial in cases.values()]
        output.append(dict(arm=arm,size=size,cut_s=cut,split=split,trajectories=len(group),feasible=len(solved),
                           cases=len({r['id'] for r in group}),cases_covered=len(cases),
                           median_time_to_best_s=median(r['time_to_best_s'] for r in solved) if solved else None,
                           mean_published_gap_pct=mean(mean(s) for s in gaps if s) if any(gaps) else None,
                           mean_best_seed_published_gap_pct=mean(min(s) for s in gaps if s) if any(gaps) else None,
                           mean_wall_s=mean(r['wall_s'] for r in group if r['wall_s'] is not None) if any(r['wall_s'] is not None for r in group) else None,
                           mean_feature_seconds=mean(r['feature_seconds'] for r in group),
                           mean_selector_seconds=mean(r['selector_seconds'] for r in group),
                           mean_regional_seconds=mean(r['regional_time_s'] for r in group),
                           mean_group_decisions=mean(r['group_decisions'] for r in group),
                           median_exact_prices=median(r['oracle_solver_executions']+r['continuous_calls'] for r in group),
                           max_worker_peak_rss_bytes=max((r['peak_rss_bytes'] for r in group if r['peak_rss_bytes'] is not None),default=None),
                           max_terminal_overrun_s=max((r['terminal_overrun_s'] for r in group if r['terminal_overrun_s'] is not None),default=None)))
    return output


def contrasts(rows, constraints, which, draws):
    left = { (r['id'],r['seed']):r for r in rows if r['arm']=='R' and constraints(r) }
    results = []
    for control in which:
        right = { (r['id'],r['seed']):r for r in rows if r['arm']==control and constraints(r) }
        pairs = left.keys() & right.keys()
        if not pairs:
            continue
        cases = defaultdict(list)
        buckets = {}
        seeds = defaultdict(list)
        only_r = only_b = joint = neither = 0
        for key in sorted(pairs):
            a,b = left[key],right[key]
            x,y = a['objective_h'],b['objective_h']
            if x is None or y is None:
                only_r += x is not None
                only_b += y is not None
                neither += x is None and y is None
                continue
            joint += 1
            gain = 100*(y-x)/y
            cases[a['id']].append(gain)
            buckets[a['id']] = (a['size'],a['profile'],a['shifted'])
            seeds[a['seed']].append(gain)
        strata = defaultdict(list)
        for case,values in cases.items():
            strata[buckets[case]].append(mean(values))
        observed = [v for values in strata.values() for v in values]
        rng = np.random.default_rng(193323)
        if observed:
            sample = sum(np.take(v,rng.integers(len(v),size=(draws,len(v)))).sum(1) for v in strata.values())/len(observed)
            lo,hi = np.quantile(sample,[.025,.975]).tolist()
            null = (rng.choice([-1,1],size=(draws,len(observed)))*np.asarray(observed)).mean(1)
            p = (1+int(np.sum(null>=mean(observed))))/(1+draws)
        else:
            lo = hi = p = None
        results.append(dict(control=control,pairs=len(pairs),joint=joint,only_r=only_r,only_control=only_b,neither=neither,
                            instances=len(cases),gain_pct=mean(observed) if observed else None,
                            ci95_low=lo,ci95_high=hi,one_sided_p=p,
                            wins=sum(x>1e-7 for x in observed),ties=sum(abs(x)<=1e-7 for x in observed),losses=sum(x< -1e-7 for x in observed),
                            fit_effects={str(s):mean(v) for s,v in seeds.items()}))
    order = sorted((r for r in results if r['one_sided_p'] is not None),key=lambda r:r['one_sided_p'])
    last = 0.
    for j,item in enumerate(order):
        last = max(last,min(1.,item['one_sided_p']*(len(order)-j)))
        item['holm_p'] = last
    return results


def write_table(path,data):
    if not data:
        return
    with path.open('x',encoding='utf-8',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(data[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(data)


def anytime_metrics(data,refs):
    output = []
    for row in data:
        if 'error' in row:
            continue
        history = row['history']
        reference = refs.get(row['id'])
        for record in row['checkpoints']:
            cut = record['cut_s']
            visits = [(t,cost) for t,cost in history if t<cut]
            first = visits[0][0] if visits else None
            scale = reference if reference is not None else (visits[0][1] if visits else None)
            area = None
            target = None
            if visits:
                intervals = zip(visits,(*visits[1:],(cut,None)),strict=True)
                area = sum((b[0]-a[0])*100*(a[1]/scale-1) for a,b in intervals)/(cut-first)
                if reference is not None:
                    target = next((t for t,cost in visits if cost<=1.01*reference),None)
            output.append(dict(id=row['id'],seed=row['seed'],size=row['size'],arm=row['arm'],cut_s=cut,
                               first_feasible_s=first,post_feasibility_mean_gap_pct=area,
                               revealed_target_pct=1 if reference is not None else None,
                               time_to_target_s=target,target_censored=target is None if reference is not None else None))
    return output


def ref_rows():
    path = ROOT/'results/montoya_final/analysis/references.csv'
    with path.open(encoding='utf-8',newline='') as stream:
        return {r['id']:{key:float(value) for key,value in r.items() if key!='id' and value}
                for r in csv.DictReader(stream)}


def source_comparisons(rows,references):
    output = []
    for row in rows:
        if row['id'] not in references or row['objective_h'] is None:
            continue
        item = {k:row[k] for k in ('id','size','seed','arm','cut_s','objective_h')}
        item['reference_source'] = None
        item['published_hours'] = None
        item['gap_pct'] = None
        for key,upper in references[row['id']].items():
            if key =='old_upper_h':
                continue
            output.append(item|dict(reference_source=key,published_hours=upper,gap_pct=100*(row['objective_h']/upper-1)))
    return output


def learning_curves(root,output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    table = []
    for logfile in sorted((root/'fits').glob('*/training.jsonl')):
        lines = read_lines(logfile)
        initial = lines[0]
        by_checkpoint = defaultdict(dict)
        for row in lines:
            if row['kind']=='validation' and row['best_h'] is not None:
                by_checkpoint[row['decisions']][row['draw']['seed']] = row['best_h']
        if not by_checkpoint:
            continue
        origin = by_checkpoint[min(by_checkpoint)]
        for step,observations in sorted(by_checkpoint.items()):
            paired = origin.keys() & observations.keys()
            if paired:
                table.append(dict(arm=initial['arm'],fit_seed=initial['fit_seed'],decisions=step,paired_cases=len(paired),
                                  mean_saving_pct=mean(100*(origin[j]-observations[j])/origin[j] for j in paired)))
    if not table:
        return
    write_table(output/'validation_learning.csv',table)
    fig, axes = plt.subplots(1,3,figsize=(10,3.6),layout='constrained',sharey=True)
    for ax,arm in zip(axes,('R','G','M'),strict=True):
        fitted = [r for r in table if r['arm']==arm]
        for seed in sorted({r['fit_seed'] for r in fitted}):
            probe = [r for r in fitted if r['fit_seed']==seed]
            ax.plot([r['decisions'] for r in probe],[r['mean_saving_pct'] for r in probe],marker='o',label=str(seed))
        ax.axhline(0,color='.75',linewidth=.7)
        ax.set(xlabel='On-policy decisions',title=arm)
    axes[0].set_ylabel('Held-out objective saving (%)')
    axes[-1].legend(frameon=False,fontsize=8,title='Fit seed')
    fig.savefig(output/'validation_learning.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def contention_table(serial,parallel):
    larger = {(r['id'],r['seed'],r['arm']):r for r in parallel if r['cut_s']==60}
    arms = defaultdict(list)
    for row in serial:
        key = row['id'],row['seed'],row['arm']
        match = larger.get(key)
        if row['cut_s']==60 and match is not None:
            arms[row['arm']].append((row,match))
    report = []
    for arm,rows in sorted(arms.items()):
        feasible = [(r,p) for r,p in rows if r['objective_h'] is not None and p['objective_h'] is not None]
        report.append(dict(arm=arm,paired_cases=len(rows),joint_covers=len(feasible),
                           serial_objective_saving_pct=mean(100*(p['objective_h']-r['objective_h'])/p['objective_h'] for r,p in feasible) if feasible else None,
                           serial_median_exact_requests=median(r['oracle_solver_executions']+r['continuous_calls'] for r,_ in rows),
                           parallel_median_exact_requests=median(p['oracle_solver_executions']+p['continuous_calls'] for _,p in rows)))
    return report


def figures(output,summary,raw,anytime):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1,3,figsize=(10,3.4),sharey=True,layout='constrained')
    valid = [row for row in summary if row['split']=='evaluation' and row['mean_published_gap_pct'] is not None]
    for ax,size in zip(axes,(80,160,320),strict=True):
        for arm in sorted({row['arm'] for row in valid}):
            curve = sorted((r for r in valid if r['size']==size and r['arm']==arm),key=lambda r:r['cut_s'])
            if curve:
                ax.plot([r['cut_s'] for r in curve],[r['mean_published_gap_pct'] for r in curve],marker='o',label=arm)
        ax.set(xscale='log',xlabel='Budget (s)',title=f'{size} customers')
        ax.grid(alpha=.22)
    axes[0].set_ylabel('Mean gap to reviewed upper bound (%)')
    if valid:
        axes[-1].legend(frameon=False,fontsize=8)
    fig.savefig(output/'native_anytime.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)

    reserved = {(r['id'],r['seed'],r['arm']) for r in raw if r['split']=='evaluation' and r['size']>=80}
    fit = [r for r in anytime if (r['id'],r['seed'],r['arm']) in reserved and r['cut_s']==300]
    counts = defaultdict(int)
    for row in raw:
        if (row['id'],row['seed'],row['arm']) in reserved:
            counts[row['size'],row['arm']] += 1
    fig,axes = plt.subplots(1,3,figsize=(10,3.4),sharey=True,layout='constrained')
    for ax,size in zip(axes,(80,160,320),strict=True):
        for n,arm in sorted(counts):
            if n!=size:
                continue
            times = sorted(r['time_to_target_s'] for r in fit if r['size']==size and r['arm']==arm and r['time_to_target_s'] is not None)
            heights = np.arange(1,len(times)+1)/counts[size,arm]
            ax.step([0.,*times,300.],[0.,*heights,(heights[-1] if len(heights) else 0.)],where='post',label=arm)
        ax.set(xlabel='Budget (s)',title=f'{size} customers',ylim=(0,1.02))
        ax.grid(alpha=.22)
    axes[0].set_ylabel('Fraction within 1% of reviewed upper bound')
    axes[-1].legend(frameon=False,fontsize=8)
    fig.savefig(output/'native_time_to_target.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


def analyze(args):
    args.output.mkdir(parents=True,exist_ok=False)
    spec = json.loads(CONFIG.read_text(encoding='utf-8'))
    pinned = json.loads(args.freeze.read_text(encoding='utf-8'))
    data = read_lines(args.raw)
    if len({(r['id'],r['seed'],r['arm']) for r in data})!=len(data):
        raise ValueError('Duplicate trajectory in raw evidence')
    sources = ref_rows()
    refs = {name:row['reviewed_upper_h'] for name,row in sources.items()}
    rows = flatten(data,refs)
    summary = grouped_results(rows)
    controls = ['B0',pinned['strongest_shared'],'G','M']
    native = args.population=='native'
    primary = spec['primary_native_s'] if native else spec['primary_fresh_s']
    paired = contrasts(rows,lambda r:r['cut_s']==primary and (not native or r['size']>=80 and r['split']=='evaluation'),
                       controls,spec['bootstrap_samples'])
    errors = [r for r in data if 'error' in r]
    total_expected = {'native':1260,'fresh':spec['generator']['test_count']*len(spec['fit_seeds'])*4,
                      'serial-timing':60}.get(args.population)
    if total_expected is not None and len(data)!=total_expected:
        raise ValueError(f'Incomplete registered trajectory matrix: {len(data)}/{total_expected}')
    stratified = {}
    for size in (80,160,320):
        stratified[f'{size}_customers'] = contrasts(rows,lambda r:r['cut_s']==primary and r['size']==size
                                                   and (not native or r['split']=='evaluation'),controls,spec['bootstrap_samples'])
    if not native:
        for profile in spec['profiles']:
            stratified[profile] = contrasts(rows,lambda r:r['cut_s']==primary and r['profile']==profile,controls,spec['bootstrap_samples'])
        stratified['shifted'] = contrasts(rows,lambda r:r['cut_s']==primary and r['shifted'],controls,spec['bootstrap_samples'])
    write_table(args.output/'trials.csv',rows)
    write_table(args.output/'summary.csv',summary)
    anytime = anytime_metrics(data,refs)
    write_table(args.output/'anytime.csv',anytime)
    write_json(args.output/'primary.json',dict(registered_primary_s=primary,trajectory_records=len(data),
                                              execution_errors=errors,paired=paired,stratified_descriptive=stratified))
    if native:
        witnesses = [r for r in rows if r['checked_gap_pct'] is not None and isfinite(r['checked_gap_pct'])
                     and r['objective_h'] < refs[r['id']]-.005]
        write_json(args.output/'published_upper_triggers.json',witnesses)
        write_table(args.output/'published_source_comparisons.csv',source_comparisons(rows,sources))
        figures(args.output,summary,data,anytime)
    elif args.population=='fresh':
        learning_curves(args.raw.parent,args.output)
    elif args.population=='serial-timing':
        parallel = flatten(read_lines(args.raw.parent/'native.jsonl'),refs)
        write_table(args.output/'paired_contention.csv',contention_table(rows,parallel))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest='task',required=True)
    f = modes.add_parser('freeze')
    f.add_argument('--fits',type=Path,required=True)
    f.add_argument('--selectors',type=Path,required=True)
    f.add_argument('--output',type=Path,required=True)
    a = modes.add_parser('analyze')
    a.add_argument('population',choices=('development','native','fresh','serial-timing'))
    a.add_argument('--raw',type=Path,required=True)
    a.add_argument('--freeze',type=Path,required=True)
    a.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    (freeze if args.task=='freeze' else analyze)(args)
