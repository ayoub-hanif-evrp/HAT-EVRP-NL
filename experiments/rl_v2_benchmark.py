"""Equal-budget native and fresh checks for V2 and matched controls."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
import subprocess
from time import perf_counter

from experiments.rl_analysis import ref_rows
from experiments.rl_benchmark import BASELINE_PATH, ROOT, baseline, check_checkpoints, pack, read_lines
from experiments.rl_v2_registry import BRIDGE
from rf_nco.data import parse_montoya
from rf_nco.rl_env import NativeDraw, generated
from rf_nco.rl_v2.environment import AnalyticalPolicy, learned_selector, run_episode
from rf_nco.rl_v2.pricing import DEPLOYMENT_RETRY_BACKOFF, LEGACY_RETRY_BACKOFF
from rf_nco.rl_v2.state import run_bridge


CONFIG = ROOT / 'configs/hat_rl_v2_benchmark.json'
REFERENCES = ROOT / 'results/montoya_final/analysis/references.csv'
LEARNED = ('rl_full', 'rl_myopic', 'rl_masked', 'warm_only')
ANALYTICAL = {'analytic': 'fixed', 'alns': 'alns', 'ucb': 'ucb', 'random': 'random'}


@lru_cache(maxsize=10)
def policy(weights, checksum, arm, seed, retry_backoff, observation_clock):
    import torch
    from rf_nco.rl_v2.policy import EjectionActorCritic

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    model = EjectionActorCritic(descriptor_masked=arm == 'rl_masked')
    if weights is not None:
        path = Path(weights)
        if sha256(path.read_bytes()).hexdigest() != checksum:
            raise ValueError('Model checkpoint differs from the freeze manifest')
        state = torch.load(path, weights_only=True)
        protocol = state.get('metadata', {}).get('protocol', {})
        declared = protocol.get('arm')
        expected = arm.removeprefix('rl_')
        if arm != 'warm_only' and declared != expected:
            raise ValueError('Learned control checkpoint was assigned to the wrong arm')
        if protocol.get('retry_backoff', LEGACY_RETRY_BACKOFF) != retry_backoff:
            raise ValueError('Checkpoint retry cadence differs from the frozen experiment')
        if protocol.get('residual_observation_clock', False) != observation_clock:
            raise ValueError('Checkpoint decision clock differs from the frozen experiment')
        model.load_state_dict(state['model'])
    model.eval()
    return model


def parse(case):
    if 'descriptor' in case:
        i = generated(NativeDraw(**case['descriptor']))
    else:
        path = ROOT / 'dataset/montoya-et-al-2017' / (case['id'] + '.xml')
        if sha256(path.read_bytes()).hexdigest() != case['input_sha256']:
            raise ValueError('Native XML differs from the registry')
        i = parse_montoya(path)
    if i.fingerprint() != case['fingerprint']:
        raise ValueError('Instance physical fingerprint differs')
    return i


def run(job):
    case, seed, arm, cuts, path, weights, mode, retry_backoff, observation_clock = job
    start = perf_counter()
    instance = parse(case)
    choice = None
    if arm in LEARNED or arm == 'untrained':
        import torch

        file, digest = weights if weights else (None, None)
        choice = learned_selector(policy(file, digest, arm, seed, retry_backoff, observation_clock),
                                  torch.Generator().manual_seed(seed + 197567), greedy=True)
    detected = perf_counter()
    if arm == 'B0':
        result = baseline(instance, seed, cuts, path)
    elif arm == 'bridge':
        result = pack(run_bridge(instance, seed, cuts))
    else:
        if choice is None:
            choice = AnalyticalPolicy(ANALYTICAL[arm], seed + 197567)
        solved = run_episode(instance, seed, cuts, choice, retry_backoff=retry_backoff,
                             respect_residual_horizon=observation_clock, observation_clock_only=observation_clock)
        result = pack(solved.result) | {'operator_time': solved.telemetry, 'actions': solved.actions}
    ended = perf_counter()
    check_checkpoints(instance, result)
    return result | {'id': instance.name, 'size': len(instance.customers), 'seed': seed, 'arm': arm,
                     'population': case.get('population', 'native'), 'mode': mode, 'fingerprint': case['fingerprint'],
                     'retry_backoff': retry_backoff,
                     'checkpoint_file_sha256': weights[1] if weights else None,
                     'published_upper_h': case.get('reviewed_upper_h'),
                     'legacy_pinned_upper_h': case.get('pinned_upper_h'),
                     'solver_deadline_s': cuts[-1], 'preprocessing_and_model_s': detected - start,
                     'solve_and_process_s': ended - detected, 'full_worker_s': ended - start,
                     'offline_validation_s': perf_counter() - ended,
                     'terminal_overrun_s': max(0., result['wall_s'] - cuts[-1])}


def run_campaign(args):
    configuration = json.loads(CONFIG.read_text(encoding='utf-8'))
    choices = configuration[args.mode]
    frozen = json.loads(args.models.read_text(encoding='utf-8'))
    retry_backoff = frozen.get('retry_backoff', LEGACY_RETRY_BACKOFF)
    observation_clock = frozen.get('residual_observation_clock', False)
    if retry_backoff not in (LEGACY_RETRY_BACKOFF, DEPLOYMENT_RETRY_BACKOFF):
        raise ValueError('Unexpected frozen retry cadence')
    if args.mode == 'confirmation' and frozen.get('development_gate_passed') is not True:
        raise ValueError('No frozen confirmation candidate with a passed development gate')
    registered = json.loads(BRIDGE.read_text(encoding='utf-8'))
    pin = args.baseline.resolve()
    rev = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=pin, text=True).strip()
    if rev != registered['baseline'] or subprocess.check_output(
        ['git', 'status', '--porcelain', '--untracked-files=no'], cwd=pin
    ):
        raise ValueError('Pinned B0 worktree differs from the registered reference')
    references = ref_rows()
    native = [row | {'reviewed_upper_h': references[row['id']]['reviewed_upper_h']}
              for row in read_lines(ROOT / 'results/montoya_search/registry.jsonl')]
    if args.mode == 'smoke':
        cases = [row for row in native if row['id'] in choices['native_ids'] and row['split'] == 'development']
        fresh = []
    else:
        subset = 'development' if args.mode == 'development' else 'evaluation'
        cases = [row for row in native if row['split'] == subset and row['size'] in choices['native_sizes']]
        population = 'replay_development' if args.mode == 'development' else 'evaluation'
        fresh = [r for r in read_lines(args.registry) if r['population'] == population][:choices['fresh']]
    if len(fresh) != choices['fresh']:
        raise ValueError('Missing registered fresh cases')
    final_fresh = set()
    if args.mode == 'confirmation':
        for size in (80, 160, 320):
            stratified = [r for r in fresh if r['descriptor']['customers'] == size]
            ranked = sorted(stratified, key=lambda r: sha256(('v2-fresh-300:' + r['fingerprint']).encode()).digest())
            final_fresh.update(r['fingerprint'] for r in ranked[:choices['fresh_300_per_size']])
    jobs = []
    random = Random(configuration['selection_seed'])
    blocks = [(case, slot, seed) for case in (*cases, *fresh) for slot, seed in enumerate(choices['seeds'])]
    random.shuffle(blocks)
    for case, slot, seed in blocks:
        cuts = tuple(choices['cuts_s'])
        if case in fresh and 300 in cuts and case['fingerprint'] not in final_fresh:
            cuts = cuts[:-1]
        arms = choices['arms'].copy()
        random.shuffle(arms)
        for arm in arms:
            model = None
            if arm in LEARNED:
                file, checksum = frozen['models'][arm][slot]
                model = str(Path(file).resolve()), checksum
            jobs.append((case, seed, arm, cuts, pin, model, args.mode, retry_backoff, observation_clock))
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = {'mode': args.mode, 'workers': choices['workers'], 'n_jobs': len(jobs), 'baseline': rev,
                'retry_backoff': retry_backoff,
                'protocol_sha256': sha256(CONFIG.read_bytes()).hexdigest(),
                'frozen_sha256': sha256(args.models.read_bytes()).hexdigest(),
                'published_reference_sha256': sha256(REFERENCES.read_bytes()).hexdigest(),
                'cases': {case['fingerprint']: {'population': case.get('population', 'native'),
                                              'size': case['descriptor']['customers'] if 'descriptor' in case else case['size']}
                          for case in (*cases, *fresh)},
                'jobs': [(case['fingerprint'], seed, arm, cuts, model[1] if model else None)
                         for case, seed, arm, cuts, _, model, _, _, _ in jobs],
                'residual_observation_clock': observation_clock}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    with (args.output / 'trials.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        with ProcessPoolExecutor(choices['workers']) as executor:
            pending = {executor.submit(run, job): job for job in jobs}
            for future in as_completed(pending):
                case, seed, arm, cuts, *_ = pending[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = {'fingerprint': case['fingerprint'], 'id': case.get('id'), 'arm': arm, 'seed': seed,
                              'error': repr(error), 'planned_cuts_s': cuts}
                stream.write(json.dumps(result, separators=(',', ':'), allow_nan=False) + '\n')
                stream.flush()
                print(result['id'], seed, arm, result.get('error', 'complete'), flush=True)


if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'development', 'confirmation'), required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--registry', type=Path, default=ROOT / 'results/hat_rl_v2/registry.jsonl')
    parser.add_argument('--baseline', type=Path, default=BASELINE_PATH)
    parser.add_argument('--output', type=Path, required=True)
    run_campaign(parser.parse_args())
