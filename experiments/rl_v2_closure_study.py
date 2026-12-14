"""Registered development-only run of closure-aware V2 interventions."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.rl_benchmark import ROOT, check_checkpoints, read_lines
from experiments.rl_v2_dual_recheck import bound_beam
from experiments.rl_v2_replay_analysis import paired_interval
from rf_nco.data import parse_montoya
from rf_nco.montoya_assembly import AssemblyWorker, optimization_dependencies
from rf_nco.rl_v2.closure import diverse_roots, segment_action
from rf_nco.rl_v2.environment import AnalyticalPolicy, learned_selector, run_episode
from rf_nco.rl_v2.pricing import DEPLOYMENT_RETRY_BACKOFF
from rf_nco.rl_v2.state import BridgeSearch, SearchState


CONFIG = ROOT / 'configs/hat_rl_v2_closure_study.json'


def source_snapshot(instance, seed, age):
    """Generate a mature incumbent using the fixed-work equivalent executor."""
    optimization_dependencies()
    state = SearchState(BridgeSearch(instance, seed), (300.,))
    worker = AssemblyWorker()
    try:
        worker.start()
        state.advance(worker, until=state.started+age)
    finally:
        worker.close()
    if not state.best:
        raise ValueError('B0 did not produce a cover at the registered source age')
    p = state.search.p
    # Preserve feasible warm entries and handle old unresolved misses as
    # deferred requests under the strict executor.
    for order in tuple(p.cache):
        if p.cache[order] is None:
            del p.cache[order]
            p.retry_queue[order] = DEPLOYMENT_RETRY_BACKOFF
            if len(p.retry_queue) > 4096:
                p.retry_queue.popitem(last=False)
    if p.reference is not None:
        oracle = p.reference._oracle
        for order in tuple(oracle._cache):
            if not oracle._cache[order].feasible:
                del oracle._cache[order]
        oracle._cache_misses = False
    p.strict_status = state.search.strict_status = True
    p.backoff = state.search.backoff = DEPLOYMENT_RETRY_BACKOFF
    return state.snapshot()


def checked_cover(instance, routes, cost, elapsed, cut):
    result = {'status': 'FEASIBLE', 'cut_s': cut, 'objective_h': cost, 'time_to_best_s': elapsed,
              'schedules': [[(s.node, s.charge_kwh) for s in r.stops] for r in routes]}
    check_checkpoints(instance, {'checkpoints': [result]})
    return result


def support(snapshot, spec, seed):
    result = {}
    arms = ['legacy-beam', 'segment-beam']
    Random(seed+5009).shuffle(arms)
    for arm in arms:
        start = perf_counter()
        seconds = spec['support_chain_seconds']
        deadline = start+seconds-.025
        state = SearchState.restore(snapshot, now=start)
        if arm == 'legacy-beam':
            actions = [bound_beam(state, deadline, {'chain_beam_width': 8, 'chain_terminal_prices': 12})]
        else:
            actions = []
            roots = diverse_roots(state.search, state.current)[:spec['support_roots']]
            for idx, root in enumerate(roots):
                now = perf_counter()
                if now >= deadline:
                    break
                allotment = now+(deadline-now)/(len(roots)-idx)
                action = segment_action(state, root, 4, allotment, width=5)
                actions.append(action)
                if action['status'] == 'incumbent':
                    break
        elapsed = perf_counter()-start
        result[arm] = {'actions': actions, 'worker_s': elapsed, 'saving_pct':
                       100*(snapshot.value-state.value)/snapshot.value,
                       'verified': checked_cover(state.search.i, state.best, state.value,
                                                  max(0., state.history[-1][0]-snapshot.elapsed), seconds)}
    return result


def evaluate(instance, snapshot, spec, path, seed):
    import torch
    from rf_nco.rl_v2.policy import EjectionActorCritic

    torch.set_num_threads(1)
    actor = EjectionActorCritic()
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    protocol = checkpoint.get('metadata', {}).get('protocol', {})
    if not protocol.get('closure_search') or protocol.get('retry_backoff') != spec['retry_backoff']:
        raise ValueError('Checkpoint architecture or retry cadence differs from the study')
    actor.load_state_dict(checkpoint['model'])
    actor.eval()
    arms = spec['decoders'].copy()
    Random(seed+5009).shuffle(arms)
    result = {}
    for arm in arms:
        decoder = 'sequence'
        if arm.startswith('ppo'):
            decoder = 'neural-beam' if arm == 'ppo-beam' else 'sequence'
            choose = learned_selector(actor, torch.Generator().manual_seed(seed+16033),
                                      greedy=not arm.startswith('ppo-sampled'))
        else:
            choose = AnalyticalPolicy('continue' if arm == 'continue' else 'ucb', seed+16033)
            decoder = 'analytical-beam' if arm.startswith('analytic-beam') else 'sequence'
        cut = spec['residual_seconds']
        run = run_episode(instance, seed, snapshot.cuts, choose, snapshot=snapshot,
                          remaining_limit=cut, closure_search=True, chain_decoder=decoder,
                          expose_choices=True, retry_backoff=spec['retry_backoff'],
                          respect_residual_horizon=(spec.get('respect_residual_horizon', False)
                                                    and arm != 'ppo-sampled-parent-clock'),
                          observation_clock_only=spec.get('observation_clock_only', False),
                          screened_closure=arm.endswith('-screened'))
        checked = checked_cover(instance, run.result.routes, run.result.objective_h,
                                max(0., run.result.history[-1][0]-snapshot.elapsed), cut)
        result[arm] = {'verified': checked, 'worker_s': run.total_worker_s, 'actions': run.actions,
                       'saving_pct': 100*(snapshot.value-run.result.objective_h)/snapshot.value,
                       'terminal_overrun_s': max(0., run.total_worker_s-cut)}
    return result


def job(row, spec, mode, weights):
    began = perf_counter()
    xml = ROOT / 'dataset/montoya-et-al-2017' / (row['id'] + '.xml')
    if sha256(xml.read_bytes()).hexdigest() != row['input_sha256']:
        raise ValueError('Unexpected native instance input hash')
    instance = parse_montoya(xml)
    if instance.fingerprint() != row['fingerprint']:
        raise ValueError('Unexpected native instance fingerprint')
    seed = spec['search_seed']+spec[mode+'_cases'].index(row['id'])
    snapshot = source_snapshot(instance, seed, spec['source_seconds'])
    records = (support(snapshot, spec, seed) if mode == 'support'
               else evaluate(instance, snapshot, spec, weights, seed))
    return {'id': row['id'], 'size': row['size'], 'source_h': snapshot.value, 'snapshot_sha256': snapshot.digest(),
            'elapsed_at_snapshot': snapshot.elapsed, 'seed': seed, 'fingerprint': row['fingerprint'],
            'arms': records, 'worker_s': perf_counter()-began}


def main(args):
    spec = json.loads(args.protocol.read_text(encoding='utf-8'))
    cases = spec[args.mode+'_cases']
    registry = read_lines(ROOT / 'results/montoya_search/registry.jsonl')
    rows = [r for r in registry if r['id'] in cases and r['split'] == 'development']
    if len(rows) != len(cases):
        raise ValueError('The registered development case list does not match native metadata')
    args.output.mkdir(parents=True, exist_ok=False)
    code = {name: sha256((ROOT/name).read_bytes()).hexdigest() for name in (
        'rf_nco/rl_v2/closure.py', 'rf_nco/rl_v2/environment.py', 'rf_nco/rl_v2/features.py',
        'experiments/rl_v2_closure_study.py')}
    note = {'protocol_sha256': sha256(args.protocol.read_bytes()).hexdigest(), 'mode': args.mode,
            'weights_sha256': sha256(args.weights.read_bytes()).hexdigest() if args.weights else None,
            'code_sha256': code, 'seed_by_case': {case: spec['search_seed']+cases.index(case) for case in cases},
            'cases': [(r['id'], r['fingerprint']) for r in rows]}
    (args.output/'manifest.json').write_text(json.dumps(note, indent=2)+'\n', encoding='utf-8')
    data = []
    with (args.output/'trials.jsonl').open('x', encoding='utf-8') as out:
        with ProcessPoolExecutor(spec['workers']) as pool:
            jobs = {pool.submit(job, row, spec, args.mode, args.weights): row['id'] for row in rows}
            for completed in as_completed(jobs):
                try:
                    row = completed.result()
                except Exception as exc:
                    row = {'id': jobs[completed], 'error': repr(exc)}
                data.append(row)
                print(row['id'], row.get('error', 'complete'), flush=True)
                out.write(json.dumps(row, allow_nan=False)+'\n')
                out.flush()
    valid = [r for r in data if 'arms' in r]
    quant = {}
    if valid and args.mode == 'support':
        quant = paired_interval({r['id']: [r['arms']['segment-beam']['saving_pct'] -
                                            r['arms']['legacy-beam']['saving_pct']] for r in valid})
    elif valid:
        large = [r for r in valid if r['size'] >= 160]
        if 'continue' in spec['decoders']:
            for arm in (arm for arm in spec['decoders'] if arm != 'continue'):
                quant[arm] = paired_interval({r['id']: [100*(r['arms']['continue']['verified']['objective_h'] -
                    r['arms'][arm]['verified']['objective_h'])/r['arms']['continue']['verified']['objective_h']]
                                              for r in large})
        analytical = [name for name in spec['decoders'] if name.startswith('analytic')]
        learned = [name for name in spec['decoders'] if name.startswith('ppo')]
        for arm in learned:
            for control in analytical:
                quant[arm+' vs '+control] = paired_interval({
                    r['id']: [100*(1-r['arms'][arm]['verified']['objective_h'] /
                                    r['arms'][control]['verified']['objective_h'])] for r in large})
        if 'ppo-sampled-parent-clock' in learned:
            quant['corrected vs parent clock'] = paired_interval({
                r['id']: [100*(1-r['arms']['ppo-sampled']['verified']['objective_h'] /
                                r['arms']['ppo-sampled-parent-clock']['verified']['objective_h'])] for r in large})
        for base in ('ppo-sampled', 'analytic-beam'):
            new = base+'-screened'
            if new in spec['decoders']:
                quant[new+' vs '+base] = paired_interval({
                    r['id']: [100*(1-r['arms'][new]['verified']['objective_h'] /
                                    r['arms'][base]['verified']['objective_h'])] for r in large})
    report = {'comparisons': quant, 'jobs': len(data), 'errors': [x for x in data if 'error' in x],
              'worker_s': sum(r['worker_s'] for r in valid)}
    (args.output/'analysis.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('support','transfer'), required=True)
    parser.add_argument('--protocol', type=Path, default=CONFIG)
    parser.add_argument('--weights', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'transfer' and args.weights is None:
        parser.error('The transfer study requires trained weights')
    main(args)
