"""Budget-matched support diagnosis for the two-pass closure proposer."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.rl_benchmark import ROOT, read_lines
from experiments.rl_v2_closure_study import checked_cover, source_snapshot
from experiments.rl_v2_replay_analysis import paired_interval
from rf_nco.data import parse_montoya
from rf_nco.rl_v2.closure import diverse_roots, segment_action
from rf_nco.rl_v2.state import SearchState

CONFIG = ROOT / 'configs/hat_rl_v2_closure_followup.json'


def one(row, seed, spec):
    started = perf_counter()
    xml = ROOT / 'dataset/montoya-et-al-2017' / (row['id'] + '.xml')
    if sha256(xml.read_bytes()).hexdigest() != row['input_sha256']:
        raise ValueError('Input differs from registered XML')
    instance = parse_montoya(xml)
    if instance.fingerprint() != row['fingerprint']:
        raise ValueError('Input differs from registered fingerprint')
    snapshot = source_snapshot(instance, seed, spec['source_seconds'])
    arms = spec['arms'].copy()
    Random(seed + 275).shuffle(arms)
    records = {}
    for arm in arms:
        now = perf_counter()
        end = now+spec['seconds']-.025
        state = SearchState.restore(snapshot, now=now)
        roots = diverse_roots(state.search, state.current, mixed_lengths=arm == 'screened-mixed')
        roots = roots[:spec['roots']]
        actions = []
        for k, root in enumerate(roots):
            current = perf_counter()
            if current >= end:
                break
            stop = current+(end-current)/(len(roots)-k)
            result = segment_action(state, root, 4, stop, width=5, screened=arm != 'segment')
            actions.append({'root': root, **result})
            if result['status'] in ('incumbent', 'current'):
                break
        elapsed = perf_counter()-now
        pricing = state.search.p
        records[arm] = {'worker_s': elapsed, 'bound_and_pricing_counts': dict(pricing.counts -
                            snapshot.search.p.counts), 'price_requests': pricing.requests-snapshot.search.p.requests,
                        'actions': actions, 'saving_pct': 100*(snapshot.value-state.value)/snapshot.value,
                        'verified': checked_cover(instance, state.best, state.value,
                              max(0.,state.history[-1][0]-snapshot.elapsed), spec['seconds'])}
    return {'id': row['id'], 'size': row['size'], 'fingerprint': row['fingerprint'], 'seed': seed,
            'snapshot_sha256': snapshot.digest(), 'source_h': snapshot.value,
            'current_h': sum(r.cost for r in snapshot.current), 'arms': records,
            'worker_s': perf_counter()-started}


def run(output):
    spec = json.loads(CONFIG.read_text(encoding='utf-8'))
    cases = [row for row in read_lines(ROOT / 'results/montoya_search/registry.jsonl')
             if row['id'] in spec['cases'] and row['split'] == 'development']
    if len(cases) != len(spec['cases']):
        raise ValueError('Only registered development cases are eligible')
    seeds = {r['id']: [s+spec['cases'].index(r['id']) for s in spec['seeds']] for r in cases}
    output.mkdir(parents=True, exist_ok=False)
    code = {name: sha256((ROOT/name).read_bytes()).hexdigest() for name in (
        'rf_nco/rl_v2/closure.py', 'experiments/rl_v2_closure_followup.py',
        'experiments/rl_v2_closure_study.py')}
    ledger = {'protocol_sha256': sha256(CONFIG.read_bytes()).hexdigest(), 'code_sha256': code,
              'jobs': [(r['id'], r['fingerprint'], s) for r in cases for s in seeds[r['id']]]}
    (output/'manifest.json').write_text(json.dumps(ledger,indent=2)+'\n',encoding='utf-8')
    completed = []
    with (output/'trials.jsonl').open('x',encoding='utf-8') as out, ProcessPoolExecutor(spec['workers']) as pool:
        jobs = {pool.submit(one,row,seed,spec): (row['id'],seed) for row in cases for seed in seeds[row['id']]}
        for job in as_completed(jobs):
            try:
                result = job.result()
            except Exception as exc:
                case, seed = jobs[job]
                result = {'id': case, 'seed': seed, 'error': repr(exc)}
            out.write(json.dumps(result,allow_nan=False)+'\n')
            out.flush()
            completed.append(result)
            print(result['id'], result['seed'], result.get('error','complete'), flush=True)
    valid = [row for row in completed if 'arms' in row]
    summary = {}
    for name in spec['arms']:
        deltas, counts = {}, Counter()
        for row in valid:
            comparison = row['arms'][name]
            deltas.setdefault(row['id'],[]).append(comparison['saving_pct']-row['arms']['segment']['saving_pct'])
            counts.update({'price_requests': comparison['price_requests']})
            for action in comparison['actions']:
                counts.update({key: value for key,value in action.items()
                               if key in ('promising_closures','completed_partitions','proposals_seen')})
                counts['status:'+action['status']] += 1
        summary[name] = {'vs_segment': paired_interval(deltas), 'counts': dict(counts)}
    result = {'comparisons': summary, 'worker_s': sum(r['worker_s'] for r in valid),
              'verified': len(valid)*len(spec['arms']), 'errors': [r for r in completed if 'error' in r]}
    (output/'analysis.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
