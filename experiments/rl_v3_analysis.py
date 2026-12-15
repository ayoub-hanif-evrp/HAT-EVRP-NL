"""Audit coverage, physical outcomes, and instance-blocked V3 comparisons."""

from collections import Counter, defaultdict
from hashlib import sha256
from statistics import mean
import gzip
import json
from importlib.metadata import version
from pathlib import Path
import platform

from experiments.rl_v2_replay_analysis import paired_interval
from experiments.rl_v3_experience import ARCHIVE, CFG, OUT, SPEC


def read(path):
    raw = path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix=='.gz' else raw)


def grouped(rows):
    by = defaultdict(list)
    for case,value in rows:
        by[str(case)].append(value)
    return paired_interval(by)


def run():
    jobs = [read(p) for p in sorted(OUT.glob('case-*.json.gz'))]
    if len({r['fingerprint'] for r in jobs})!=SPEC['instances']:
        raise ValueError('Missing or duplicate instance')
    states = [s for case in jobs for s in case['states']]
    branches = [b for s in states for b in s['branches']]
    if not all(b['verified']['status']=='FEASIBLE' for b in branches):
        raise ValueError('Invalid development cover')
    signs = Counter()
    for state in states:
        for branch in state['branches'][1:]:
            delta = state['branches'][0]['objective']-branch['objective']
            signs['better' if delta>1e-8 else 'worse' if delta < -1e-8 else 'tie']+=1
    fits = [read(p) for p in sorted(OUT.glob('fit-*.json')) if p.name!='fit-time.json']
    dev = [case['index'] for case in jobs if case['split']=='development' for s in case['states']]
    by_arm = {}
    if fits:
        for arm in fits[0]['development_gains']:
            rows = [(case,v) for f in fits for case,v in zip(dev,f['development_gains'][arm],strict=True)]
            by_arm[arm] = {'all':grouped(rows)}
            for size in SPEC['sizes']:
                by_arm[arm][str(size)] = grouped([(n,v) for n,v in rows if jobs[n]['size']==size])
        diff = [(n,v-a) for f in fits for n,v,a in zip(dev,f['development_gains']['ppo'],
                              f['development_gains']['analytical'],strict=True)]
        by_arm['ppo_minus_analytical'] = grouped(diff)
    live_rows = defaultdict(list)
    events = defaultdict(Counter)
    live = [read(p) for pattern in ('physical-dev-*.json.gz','insertion-dev-*.json.gz')
            for p in sorted(OUT.glob(pattern))]
    for job in live:
        costs = {(r['case'],r['stage'],r['arm']):r['verified']['objective_h'] for r in job['rows']}
        for r in job['rows']:
            n,k,arm = r['case'],r['stage'],r['arm']
            events[arm].update(r['events'])
            c = costs[n,k,'uninterrupted-compatible']
            live_rows[arm].append((n,100*(c-costs[n,k,arm])/c))
            if arm in ('pool-ppo','physical-ppo','insertion-ppo'):
                comparator = {'pool-ppo':'pool-analytical','insertion-ppo':'insertion-analytical',
                              'physical-ppo':'analytical'}[arm]
                a = costs[n,k,comparator]
                live_rows[arm+' vs matched analytical'].append((n,100*(a-costs[n,k,arm])/a))
    native = [read(p) for p in sorted(OUT.glob('native-*.json'))]
    native_rows = defaultdict(list)
    for row in native:
        c = row['arms']['uninterrupted-compatible']['verified']['objective_h']
        pinned = row['pinned']['checkpoints'][-1]['objective_h']
        for arm,rec in row['arms'].items():
            objective = rec['verified']['objective_h']
            native_rows[arm].append(dict(case=row['case'],fit=row['fit'],objective_h=objective,
                                        vs_compatible_pct=100*(1-objective/c),vs_pinned_pct=100*(1-objective/pinned)))
    actual = [read(p) for p in OUT.glob('online-*.json')]
    insertion = [read(p) for p in OUT.glob('insertion-fit-*.json.gz')]
    refinements = [read(p) for p in OUT.glob('prior-fit-*.json')]
    fresh = [read(p) for p in sorted(OUT.glob('prior-dev-*.json.gz'))]
    fingerprints = {r['fingerprint'] for r in jobs}
    if any(r['fingerprint'] in fingerprints for r in fresh):
        raise ValueError('Fresh development repeated a library instance')
    prior_rows = defaultdict(list)
    fresh_events = defaultdict(Counter)
    for row in fresh:
        arms = {(r['seed'],r['arm']):r['verified']['objective_h'] for r in row['results']}
        for r in row['results']:
            seed,arm = r['seed'],r['arm']
            fresh_events[arm].update(r['events'])
            for control in ('continue','analytical','warm'):
                c = arms[seed,control]
                prior_rows[arm+' vs '+control].append((row['case'],100*(1-arms[seed,arm]/c)))
    fixture = read(OUT/'fixture-diagnosis.json')
    total = sum(row['worker_s'] for row in [*jobs,*live,*actual,*insertion,*native,*refinements,*fresh,fixture])
    long_rows = [read(p) for p in sorted(OUT.glob('long-tc*.json'))]
    sources = read(OUT/'long-sources.json') if (OUT/'long-sources.json').exists() else []
    total += sum(r['worker_s'] for r in [*sources,*long_rows])
    long_values = {case:{r['arm']:r['verified']['objective_h'] for r in long_rows if r['case']==case}
                   for case in sorted({r['case'] for r in long_rows})}
    if (OUT/'fit-time.json').exists():
        total += read(OUT/'fit-time.json')['worker_s']
    summary = dict(config_sha256=sha256(CFG.read_bytes()).hexdigest(),instances=len(jobs),states=len(states),
        branches=len(branches),statuses=dict(Counter(b['status'] for b in branches)),matched_outcomes=signs,
        branch_return_overruns=sum(b['elapsed']>SPEC['branch_s'] for b in branches),
        max_branch_worker_s=max(b['elapsed'] for b in branches),fixture_comparisons=fixture['paired'],
        source_archive_bytes=sum(p.stat().st_size for p in ARCHIVE.glob('*.pkl.gz')),
        model_sha256={p.name:sha256(p.read_bytes()).hexdigest() for p in OUT.glob('*.pt')},
        fit_seeds=[f['seed'] for f in fits],table_development=by_arm,
        physical_ppo_episodes=sum(len(r['episodes']) for r in actual)+sum(len(r['rows']) for r in insertion),
        insertion_counterfactual_controls=3*sum(len(r['rows']) for r in insertion),
        physical_dev_returns=sum(len(r['rows']) for r in live),
        physical_development={arm:grouped(v) for arm,v in live_rows.items()},physical_dev_events=events,
        native=native_rows,native_blocks=len(native),native_300_objectives_h=long_values,
        native_300_solver_seconds={r['case']+'/'+r['arm']:r['solver_s'] for r in long_rows},
        fresh_prior={k:grouped(v) for k,v in prior_rows.items()},fresh_events=fresh_events,
        fresh_instances=len(fresh),prior_physical_episodes=sum('reward' in r for job in refinements for r in job['history']),
        worker_s=total,worker_budget_s=SPEC['worker_budget_s'],locked_confirmation_opened=False)
    if fits:
        summary.update(hindsight_pairs=fits[0]['hindsight_pairs'],residual_mae_h=mean(f['held_out_route_mae_h'] for f in fits),
                       bound_only_mae_h=fits[0]['zero_residual_mae_h'])
        stats=by_arm['ppo']['all']
        summary['primary_gate_passed'] = stats['pct']>=.5 and stats['ci95'][0]>0 and by_arm['ppo_minus_analytical']['ci95'][0]>0
    if fresh:
        primary = summary['fresh_prior']['ppo vs continue']
        against_analytic = summary['fresh_prior']['ppo vs analytical']
        summary['refinement_gate_passed'] = (len(fresh)==18 and primary['pct']>=.5 and primary['ci95'][0]>0
                                             and against_analytic['ci95'][0]>0)
    (OUT/'analysis.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    sources = [*Path('configs').glob('hat_rl_v3*.json'),*Path('experiments').glob('rl_v3_*.py'),
               Path('rf_nco/rl_v2/fragments.py'),Path('rf_nco/rl_v2/fragment_pool.py')]
    manifest = dict(base_revision='2fb398914f93570baf41a8486698ab623d4dd411',
                    classical_revision='e2d969d8b0541c24d27f3c2660b8c6e0ac084b9f',
                    python=platform.python_version(),platform=platform.platform(),
                    packages={name:version(name) for name in ('numpy','scipy','torch','cloudpickle')},
                    source_sha256={p.as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(sources)},
                    results_sha256={p.relative_to(OUT).as_posix():sha256(p.read_bytes()).hexdigest()
                                    for p in sorted(OUT.rglob('*')) if p.is_file() and p.name!='manifest.json'})
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')


if __name__=='__main__':
    run()
