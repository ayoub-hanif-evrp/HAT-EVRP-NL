"""Paired, equal-duration counterfactual interventions from isolated warm snapshots."""

from argparse import ArgumentParser
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.rl_benchmark import ROOT, check_checkpoints, load_policy, read_lines
from experiments.rl_v2_registry import BRIDGE, REPLAY
from rf_nco.montoya_assembly import AssemblyWorker, optimization_dependencies
from rf_nco.rl_env import NativeDraw, generated
from rf_nco.rl_v2.actions import analytical_chain, chain_action, column_action, destroy_action, explicit_assembly, shared_group
from rf_nco.rl_v2.chains import roots
from rf_nco.rl_v2.features import macro_menu
from rf_nco.rl_v2.master_worker import InterventionWorker
from rf_nco.rl_v2.pricing import DEPLOYMENT_RETRY_BACKOFF, LEGACY_RETRY_BACKOFF
from rf_nco.rl_v2.region import intervene_region
from rf_nco.rl_v2.state import BridgeSearch, SearchState
from rf_nco.validate import TIME_TOL_H, validate_solution


def price_effort(before, after):
    return {k: after.get(k, 0) - before.get(k, 0) for k in before.keys() | after.keys()
            if isinstance(after.get(k, 0), (float, int)) and after.get(k, 0) != before.get(k, 0)}


def context_features(state, check):
    elapsed = perf_counter() - state.started
    origin = state.history[-1][0] if state.history else 0.
    return {'elapsed_s': elapsed, 'remaining_s': max(0., state.end - perf_counter()),
            'stagnation_s': max(0., elapsed - origin), 'n': len(state.search.customers),
            'routes': len(state.best), 'columns': len(state.search.pool.columns),
            'charge_share': check.charge_h / check.literature_h,
            'current_ratio': sum(route.cost for route in state.current) / state.value,
            'trial': state.trial, 'assemblies': state.search.counts['assemblies']}


def recorded_menu(menu):
    return {'rows': menu.rows.tolist(), 'edges': menu.edges.tolist(), 'context': menu.context.tolist(),
            'operators': menu.operators.tolist(), 'efforts': menu.efforts.tolist(),
            'targets': menu.targets}


def intervention(state, name, rng, deadline, worker, model, options):
    if name == 'continue_b0':
        return {'status': 'continue'}
    if name == 'assemble':
        return {'status': 'incumbent' if explicit_assembly(state, deadline, worker) else 'complete'}
    if name.startswith('region'):
        selection = shared_group(state, name, rng, model)
        improved = intervene_region(state, selection, deadline, worker)
        if name == 'region_extended' and perf_counter() < deadline - .02:
            second = shared_group(state, 'region_resource', rng)
            improved = intervene_region(state, second, deadline, worker) or improved
        return {'status': 'incumbent' if improved else 'complete', 'group': selection}
    if name == 'dual':
        return column_action(state, deadline, worker)
    if name == 'destroy':
        return {'status': 'incumbent' if destroy_action(state, deadline) else 'complete'}
    if name not in ('relocate', 'chain_greedy', 'chain_random'):
        raise ValueError('Unregistered counterfactual action')
    candidates = roots(state.search, state.current)
    if not candidates or len(state.current) < 2:
        return {'status': 'no_legal_chain_root'}
    chooser = ((lambda _draft, menu: rng.randrange(len(menu))) if name == 'chain_random'
               else analytical_chain)
    effort = 1 if name == 'relocate' else 4
    if name == 'chain_random':
        shortlist = rng.sample(candidates, min(4, len(candidates)))
    else:
        # Try distinct high-marginal source routes first. Compare one-move and
        # multi-move treatments with the same root limit and wall budget.
        ordered = {}
        for root in candidates:
            ordered.setdefault(root[0], root)
        shortlist = tuple(ordered.values())[:4]
    attempts = []
    for root in shortlist:
        if perf_counter() >= deadline:
            break
        entry = chain_action(state, root, effort, deadline, chooser,
                             deterioration=options['racing_allowable_current_worsening_pct'] / 100)
        attempts.append(entry)
        if entry['status'] in ('incumbent', 'current'):
            break
    final = attempts[-1] if attempts else {'status': 'no_time_for_chain'}
    return final | {'attempts': attempts}


def replay(snapshot, snapshot_id, action, seed, branch_s, options, model):
    start = perf_counter()
    end = start + branch_s
    deadline = end - options['return_margin_s']
    state = SearchState.restore(snapshot, now=start)
    worker = InterventionWorker()
    before_cost = state.value
    before_columns = state.search.pool.columns.copy()
    before_effort = state.effort()
    try:
        worker.start()
        action_end = min(deadline, start + options['intervention_fraction'] * branch_s)
        started_action = perf_counter()
        record = intervention(state, action, Random(seed), action_end, worker, model, options)
        ended_action = perf_counter()
        immediate = state.value
        state.advance(worker, deadline=deadline)
    finally:
        worker.close()
    finished = perf_counter()
    aftermath = state.search.pool.columns
    fresh = {key for key, route in aftermath.items() if before_columns.get(key) != route}
    supported = {sum(1 << j for j in route.order) for route in state.best}
    origin_counts = Counter(state.search.pool.origins[k] for k in fresh)
    schedule = [[(stop.node, stop.charge_kwh) for stop in route.stops] for route in state.best]
    time_to_best = max(0., state.started + state.history[-1][0] - start)
    checkpoint = {'status': 'FEASIBLE', 'schedules': schedule, 'objective_h': state.value,
                  'time_to_best_s': time_to_best, 'cut_s': branch_s}
    check_checkpoints(state.search.i, {'checkpoints': [checkpoint]})
    before_partition = {frozenset(r.order) for r in snapshot.best}
    after_partition = {frozenset(r.order) for r in state.best}
    return {'action': action, 'snapshot_sha256': snapshot_id, 'action_record': record,
            'initial_h': before_cost, 'immediate_h': immediate, 'objective_h': state.value,
            'q_pct': 100 * (before_cost - state.value) / before_cost,
            'immediate_pct': 100 * (before_cost - immediate) / before_cost,
            'downstream_pct': 100 * (immediate - state.value) / before_cost,
            'branch_s': branch_s, 'worker_s': finished - start, 'action_s': ended_action - started_action,
            'setup_s': started_action - start, 'offline_validation_s': perf_counter() - finished,
            'terminal_overrun_s': max(0., finished - end), 'new_customer_sets': len(fresh - before_columns.keys()),
            'new_or_improved_columns': len(fresh), 'new_columns_in_best': len(fresh & supported),
            'new_column_origins': dict(origin_counts),
            'partition_edits': len(before_partition ^ after_partition),
            'route_count_delta': len(state.best) - len(snapshot.best),
            'effort': price_effort(before_effort, state.effort()) | {'worker_timeouts': worker.timeouts},
            'checkpoint': checkpoint}


def run(job):
    descriptor, seed, mode, spec, settings = job
    started = perf_counter()
    draw = NativeDraw(**descriptor['descriptor'])
    instance = generated(draw)
    if instance.fingerprint() != descriptor['fingerprint']:
        raise ValueError('Physical inputs disagree with the registered draw')
    optimization_dependencies()
    model = None
    if any(arm.startswith('region_v1') for arm in spec['menu']):
        freeze = json.loads((ROOT / 'results/hat_rl/frozen.json').read_text(encoding='utf-8'))
        name, hash_value = freeze['models']['R'][0]
        model, _, _ = load_policy('R', ROOT / name, hash_value)
    setup = perf_counter()
    state = SearchState(BridgeSearch(instance, seed, strict_status=True, backoff=spec['retry_backoff']),
                        (float(spec['episode_context_s']),))
    worker = AssemblyWorker()
    stages = []
    try:
        worker.start()
        for seconds in settings['sample_s']:
            state.advance(worker, until=state.started + seconds)
            if not state.best:
                stages.append((seconds, None, None, None, None))
                continue
            checked = validate_solution(instance, [r.stops for r in state.best])
            if abs(checked.literature_h - state.value) > TIME_TOL_H:
                raise ValueError('Sampled state lacks independently validated cost')
            snap = state.snapshot()
            stages.append((seconds, snap, snap.digest(), context_features(state, checked),
                           recorded_menu(macro_menu(state, {}))))
    finally:
        worker.close()
    initial_end = perf_counter()
    rows = []
    for stage, snapshot, digest, features, training_menu in stages:
        if snapshot is None:
            rows.append({'sample_s': stage, 'error': 'No validated incumbent'})
            continue
        branch_seed = seed + draw.seed * 4099 + spec['independent_label_seed'] + stage
        menu = spec['menu'].copy()
        Random(branch_seed).shuffle(menu)
        actions = []
        for name in menu:
            try:
                record = replay(snapshot, digest, name, branch_seed, settings['branch_s'], spec, model)
            except Exception as error:
                record = {'action': name, 'error': repr(error)}
            actions.append(record)
        base = next(x.get('q_pct') for x in actions if x['action'] == 'continue_b0')
        for entry in actions:
            entry['counterfactual_advantage_pct'] = (entry['q_pct'] - base
                                                     if base is not None and 'q_pct' in entry else None)
        rows.append({'sample_s': stage, 'actual_snapshot_s': snapshot.elapsed, 'context': features,
                     'snapshot_sha256': digest, 'actions': actions, 'macro_menu': training_menu})
    return {'id': instance.name, 'draw': descriptor, 'mode': mode, 'seed': seed, 'stages': rows,
            'setup_s': setup - started, 'source_s': initial_end - setup, 'job_wall_s': perf_counter() - started}


def main(args):
    protocol = json.loads(REPLAY.read_text(encoding='utf-8'))
    protocol['retry_backoff'] = args.retry_backoff
    settings = protocol[args.mode]
    population = {'smoke': 'replay_development', 'development': 'replay_development',
                  'recheck': 'replay_recheck', 'train_labels': 'train'}[args.mode]
    cases = [row for row in read_lines(args.registry) if row['population'] == population][:settings['draws']]
    if len(cases) != settings['draws']:
        raise ValueError('Registered counterfactual population incomplete')
    jobs = [(row, seed, args.mode, protocol, settings) for row in cases for seed in settings['search_seeds']]
    Random(protocol['independent_label_seed']).shuffle(jobs)
    files = [Path(__file__), BRIDGE, REPLAY, ROOT / 'rf_nco/montoya_search.py',
             ROOT / 'rf_nco/montoya_pricing.py', *sorted((ROOT / 'rf_nco/rl_v2').glob('*.py'))]
    plan = [[case['fingerprint'], seed] for case, seed, *_ in jobs]
    note = {'mode': args.mode, 'population': population, 'job_count': len(jobs),
            'jobs': plan,
            'settings': settings, 'menu': protocol['menu'], 'retry_backoff': args.retry_backoff,
            'registry_sha256': sha256(args.registry.read_bytes()).hexdigest(),
            'source_files': {file.relative_to(ROOT).as_posix(): sha256(file.read_bytes()).hexdigest() for file in files}}
    manifest, trials = args.output / 'manifest.json', args.output / 'trials.jsonl'
    if args.resume:
        if json.loads(manifest.read_text(encoding='utf-8')) != note:
            raise ValueError('Resume requires an identical replay plan and solver implementation')
        records = read_lines(trials) if trials.exists() else []
        completed = {(row['draw']['fingerprint'], row['seed']) for row in records}
        if len(completed) != len(records) or completed - set(map(tuple, plan)):
            raise ValueError('Existing replay ledger does not match the registered jobs')
        jobs = [job for job in jobs if (job[0]['fingerprint'], job[1]) not in completed]
        if not jobs:
            return
    else:
        args.output.mkdir(parents=True, exist_ok=False)
        manifest.write_text(json.dumps(note, indent=2) + '\n', encoding='utf-8')
    with trials.open('a' if args.resume else 'x', encoding='utf-8', newline='\n') as stream:
        with ProcessPoolExecutor(settings['workers']) as pool:
            pending = {pool.submit(run, job): job for job in jobs}
            for future in as_completed(pending):
                draw, seed, *_ = pending[future]
                try:
                    record = future.result()
                except Exception as error:
                    record = {'draw': draw, 'seed': seed, 'error': repr(error)}
                stream.write(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n')
                stream.flush()
                print(draw['descriptor']['seed'], seed, record.get('error', 'complete'), flush=True)


if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mode', required=True, choices=('smoke', 'development', 'recheck', 'train_labels'))
    parser.add_argument('--registry', type=Path, default=ROOT / 'results/hat_rl_v2/registry.jsonl')
    parser.add_argument('--retry-backoff', type=int, default=DEPLOYMENT_RETRY_BACKOFF,
                        choices=(LEGACY_RETRY_BACKOFF, DEPLOYMENT_RETRY_BACKOFF))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args())
