"""Matched dual-column diagnostic with a budgeted process-readiness allowance."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from heapq import nsmallest
import json
from math import fsum
import os
from pathlib import Path
from random import Random
from time import perf_counter

from experiments.rl_benchmark import ROOT, check_checkpoints, read_lines
from experiments.rl_v2_replay import intervention
from experiments.rl_v2_replay_analysis import paired_interval
from rf_nco.montoya_assembly import AssemblyWorker, optimization_dependencies
from rf_nco.rl_env import NativeDraw, generated
from rf_nco.rl_v2.actions import column_action, explicit_assembly
from rf_nco.rl_v2.chains import Chain, commit, proposals, roots
from rf_nco.rl_v2.features import column_menu
from rf_nco.rl_v2.master_worker import InterventionWorker
from rf_nco.rl_v2.state import BridgeSearch, SearchState


CONFIG = ROOT / 'configs/hat_rl_v2_dual_recheck.json'
WEIGHTS = ROOT / 'results/hat_rl_v2/ppo-smoke-v2/resume.pt'


def bound_beam(state, deadline, spec):
    """Rank paths using the joint affected-route bound before exact closure."""
    if len(state.current) < 2:
        return {'status': 'no_legal_chain_root'}
    distinct_roots = {}
    for donor, customer in roots(state.search, state.current):
        distinct_roots.setdefault(donor, customer)
    beam = [Chain.open(state.current, donor, customer, max_moves=4)
            for donor, customer in tuple(distinct_roots.items())[:4]]
    bounds = state.search.p.lower
    complete, visited = {}, set()
    expanded = 0
    scan_end = perf_counter() + .55 * max(0., deadline - perf_counter())
    for _ in range(4):
        expanded_paths = []
        for path in beam:
            for choice in proposals(state.search, path, scan_end):
                trial = path.move(choice.move)
                key = trial.source, trial.orders, trial.pending, trial.moved, trial.recipients
                if key in visited:
                    continue
                visited.add(key)
                expanded += 1
                score = fsum(bounds(trial.orders[j]) - trial.original[j].cost for j in trial.changed)
                if trial.pending is None:
                    if score < 0.:
                        complete.setdefault(trial.orders, (score, trial))
                else:
                    expanded_paths.append((score, trial))
            if perf_counter() >= scan_end:
                break
        beam = [path for _, path in nsmallest(spec['chain_beam_width'], expanded_paths, key=lambda x: x[0])]
        if not beam or perf_counter() >= scan_end:
            break
    outcomes = []
    for _, trial in nsmallest(spec['chain_terminal_prices'], complete.values(), key=lambda x: x[0]):
        if perf_counter() >= deadline:
            break
        result = commit(state, trial, deadline)
        outcomes.append(result)
        if result in ('incumbent', 'current'):
            break
    return {'status': outcomes[-1] if outcomes else 'no_promising_closure', 'expanded': expanded,
            'completed_with_promising_bound': len(complete), 'terminal_statuses': outcomes}


def probe(snapshot, arm, decide, spec, seed):
    start = perf_counter()
    deadline = start + spec['branch_s'] - spec['return_margin_s']
    worker = InterventionWorker()
    pointer = []
    try:
        worker.start()
        state = SearchState.restore(snapshot, now=start)
        ready_limit = start + spec['worker_ready_s']
        if worker.channel.poll(max(0., ready_limit - perf_counter())):
            if worker.channel.recv() != ('ready', None):
                raise RuntimeError('Unexpected master handshake')
            worker.ready = True
        initial_ready = worker.ready
        prepared = perf_counter()
        end_action = min(deadline, prepared + spec['intervention_s'])
        if arm == 'continue_b0':
            action = {'status': 'continue'}
        elif not worker.ready:
            action = {'status': 'cold_fallback'}
        elif arm == 'assemble':
            action = {'status': 'incumbent' if explicit_assembly(state, end_action, worker) else 'complete'}
        elif arm == 'chain_racing':
            action = intervention(state, 'chain_greedy', Random(seed), end_action, worker, None, spec)
        elif arm == 'chain_bound_beam':
            action = bound_beam(state, end_action, spec)
        else:
            def choose(order, proposals):
                decision_menu = column_menu(state, {}, order, proposals)
                decision = decide(decision_menu, {})
                picked = decision_menu.targets[decision.action[1]]
                pointer.append({'choice': proposals[picked].order if picked is not None else None,
                                'joint_logp': decision.logp})
                return picked

            action = column_action(state, end_action, worker, choose if decide is not None else None)
        immediate = state.value
        finished_action = perf_counter()
        state.advance(worker, deadline=deadline)
    finally:
        worker.close()
    finished = perf_counter()
    best = {'status': 'FEASIBLE', 'objective_h': state.value, 'cut_s': spec['branch_s'],
            'time_to_best_s': max(0., state.started + state.history[-1][0] - start),
            'schedules': [[(s.node, s.charge_kwh) for s in route.stops] for route in state.best]}
    check_checkpoints(state.search.i, {'checkpoints': [best]})
    return {'arm': arm, 'worker_ready': initial_ready, 'ready_and_restore_s': prepared-start,
            'action_s': finished_action-prepared, 'worker_s': finished-start,
            'terminal_overrun_s': max(0., finished-start-spec['branch_s']),
            'immediate_h': immediate, 'action': action, 'pointer': pointer, 'best': best,
            'saving_pct': 100 * (snapshot.value-state.value)/snapshot.value}


def run(case, seed, spec):
    import torch
    from rf_nco.rl_v2.environment import learned_selector
    from rf_nco.rl_v2.policy import EjectionActorCritic

    torch.set_num_threads(1)
    instance = generated(NativeDraw(**case['descriptor']))
    if instance.fingerprint() != case['fingerprint']:
        raise ValueError('Instance fingerprint differs from the registered replay draw')
    model_state = torch.load(WEIGHTS, weights_only=True, map_location='cpu')['model']
    models = {}
    for arm in spec['arms']:
        if arm.endswith('probe'):
            actor = EjectionActorCritic(descriptor_masked='masked' in arm)
            actor.load_state_dict(model_state)
            models[arm] = actor.eval()
    optimization_dependencies()
    source = SearchState(BridgeSearch(instance, seed, strict_status=True, backoff=2048), (300.,))
    worker = AssemblyWorker()
    snapshots = []
    try:
        worker.start()
        for age in spec['sample_s']:
            source.advance(worker, until=source.started + age)
            snapshots.append((age, source.snapshot()))
    finally:
        worker.close()
    records = []
    for age, snapshot in snapshots:
        arms = spec['arms'].copy()
        common_seed = spec['randomization_seed'] + age + seed + case['descriptor']['seed']
        Random(common_seed).shuffle(arms)
        actions = []
        for arm in arms:
            try:
                decide = (learned_selector(models[arm], torch.Generator().manual_seed(common_seed))
                          if arm in models else None)
                actions.append(probe(snapshot, arm, decide, spec, common_seed))
            except Exception as exc:
                actions.append({'arm': arm, 'error': repr(exc)})
        records.append({'age_s': age, 'snapshot_sha256': snapshot.digest(),
                        'initial_h': snapshot.value, 'actions': actions})
    return {'id': instance.name, 'seed': seed, 'case': case, 'stages': records}


def execute(output):
    spec = json.loads(CONFIG.read_text(encoding='utf-8'))
    registry = ROOT / 'results/hat_rl_v2/registry.jsonl'
    cases = [row for row in read_lines(registry) if row['population'] == spec['population']][:spec['cases']]
    jobs = [(case, seed) for case in cases for seed in spec['search_seeds']]
    if len(cases) != spec['cases']:
        raise ValueError('Missing registered recheck cases')
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'protocol_sha256': sha256(CONFIG.read_bytes()).hexdigest(),
                'registry_sha256': sha256(registry.read_bytes()).hexdigest(),
                'weights_sha256': sha256(WEIGHTS.read_bytes()).hexdigest(),
                'jobs': [(case['fingerprint'], seed) for case, seed in jobs]}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    errors, statuses = [], defaultdict(Counter)
    differences = {arm: defaultdict(list) for arm in spec['arms'] if arm != 'continue_b0'}
    with (output / 'trials.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        with ProcessPoolExecutor(spec['workers']) as workers:
            tasks = {workers.submit(run, case, seed, spec): (case, seed) for case, seed in jobs}
            for future in as_completed(tasks):
                case, seed = tasks[future]
                try:
                    row = future.result()
                except Exception as exc:
                    row = {'case': case, 'seed': seed, 'error': repr(exc)}
                    errors.append(row)
                stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
                stream.flush()
                for stage in row.get('stages', ()):
                    base = next(a for a in stage['actions'] if a['arm'] == 'continue_b0')
                    for action in stage['actions']:
                        arm = action['arm']
                        if 'error' in action:
                            errors.append({'id': row['id'], 'seed': seed, 'age_s': stage['age_s'], **action})
                            continue
                        statuses[arm][action['action']['status']] += 1
                        if arm in differences and 'saving_pct' in base:
                            differences[arm][row['id']].append(action['saving_pct'] - base['saving_pct'])
    result = {'statuses': statuses, 'errors': errors,
              'paired_advantage': {arm: paired_interval(values) for arm, values in differences.items()}}
    (output / 'analysis.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    execute(parser.parse_args().output)
