"""Matched V2 development bridge from pinned B0 to resumable search."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
from random import Random
import subprocess
from time import perf_counter

from experiments.rl_benchmark import BASELINE_PATH, ROOT, baseline, check_checkpoints, pack, read_lines, shared
from rf_nco.data import parse_montoya
from rf_nco.montoya_assembly import AssemblyWorker, optimization_dependencies
from rf_nco.rl_v2.region import geographical_group, intervene_region
from rf_nco.rl_v2.state import BridgeSearch, SearchState, run_bridge


CONFIG = ROOT / 'configs/hat_rl_v2.json'


def extended_bridge(instance, seed, cuts, spec):
    optimization_dependencies()
    worker = AssemblyWorker()
    state = SearchState(BridgeSearch(instance, seed, strict_status=True,
                        backoff=spec['unresolved_retry_request_backoff']), cuts)
    try:
        if cuts[-1] >= 2.:
            worker.start()
        while perf_counter() < state.end:
            before = state.trial
            state.advance(worker, trials=spec['region_interval_trials'])
            if state.trial == before:
                break
            action_end = min(state.end, perf_counter() + spec['region_budget_s'])
            selected = geographical_group(state.search, state.best)
            intervene_region(state, selected, action_end, worker)
    finally:
        worker.close()
    return state.result(worker)


def run(job):
    row, seed, arm, cuts, pin, spec = job
    started = perf_counter()
    path = ROOT / 'dataset/montoya-et-al-2017' / (row['id'] + '.xml')
    if sha256(path.read_bytes()).hexdigest() != row['input_sha256']:
        raise ValueError('Native XML no longer matches its registration')
    instance = parse_montoya(path)
    if instance.fingerprint() != row['fingerprint']:
        raise ValueError('Native instance fingerprint differs')
    ready = perf_counter()
    if arm == 'A0':
        record = baseline(instance, seed, cuts, pin)
    elif arm in ('A1', 'A2', 'A3'):
        search = BridgeSearch(instance, seed, strict_status=arm != 'A2',
                              endpoint_access=arm == 'A1',
                              backoff=spec['unresolved_retry_request_backoff'])
        record = pack(search.solve(cuts))
    elif arm in ('A4', 'A8'):
        record = pack(run_bridge(instance, seed, cuts))
    elif arm == 'A9':
        record = pack(run_bridge(instance, seed, cuts, strict_status=True,
                                 backoff=spec['unresolved_retry_request_backoff']))
    elif arm == 'A5':
        record = pack(extended_bridge(instance, seed, cuts, spec))
    else:
        record = shared(instance, seed, cuts, 'B2', None)
    finished = perf_counter()
    check_checkpoints(instance, record)
    return record | {'id': row['id'], 'size': row['size'], 'fingerprint': row['fingerprint'],
                     'seed': seed, 'arm': arm, 'read_s': ready - started,
                     'worker_s': finished - started, 'offline_validation_s': perf_counter() - finished,
                     'terminal_overrun_s': max(0., record['wall_s'] - cuts[-1])}


def execute(args):
    whole = json.loads(CONFIG.read_text(encoding='utf-8'))
    spec = whole['bridge']
    pin = args.baseline.resolve()
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=pin, text=True).strip()
    changes = subprocess.check_output(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=pin)
    if revision != whole['baseline'] or changes:
        raise ValueError('A0 requires the unmodified frozen baseline worktree')
    native = {r['id']: r for r in read_lines(ROOT / 'results/montoya_search/registry.jsonl')}
    names = spec['serial_cases'] if args.mode != 'main' else spec['development']
    seeds = spec['seeds'][:1] if args.mode != 'main' else spec['seeds']
    cuts = (1, 4) if args.mode == 'smoke' else tuple(spec['cuts_s'])
    workers = 1 if args.mode == 'serial' else spec['parallel_workers']
    # Preserve paired seed/instance blocks while randomizing block and arm order.
    rng = Random(spec['shuffle_seed'])
    blocks = [(native[name], seed) for name in names for seed in seeds]
    if any(row['split'] != 'development' for row, _ in blocks):
        raise ValueError('Bridge study may only read development cases')
    rng.shuffle(blocks)
    jobs = []
    for row, seed in blocks:
        arms = spec['arms'].copy()
        rng.shuffle(arms)
        jobs.extend((row, seed, arm, cuts, pin, spec) for arm in arms)
    args.output.mkdir(parents=True, exist_ok=False)
    files = [Path(__file__), ROOT / 'rf_nco/montoya_search.py', ROOT / 'rf_nco/montoya_pricing.py',
             *sorted((ROOT / 'rf_nco/rl_v2').glob('*.py'))]
    manifest = {'mode': args.mode, 'cuts': cuts, 'workers': workers,
                'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'source_diff_sha256': sha256(subprocess.check_output(['git', 'diff', '--binary'])).hexdigest(),
                'source_files': {str(path.relative_to(ROOT)).replace(os.sep, '/'): sha256(path.read_bytes()).hexdigest()
                                 for path in files},
                'baseline': revision, 'protocol_sha256': sha256(CONFIG.read_bytes()).hexdigest(),
                'python': platform.python_version(), 'system': platform.platform(),
                'jobs': [(row['id'], seed, arm, row['fingerprint']) for row, seed, arm, *_ in jobs]}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    start = perf_counter()
    with (args.output / 'trials.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        with ProcessPoolExecutor(workers) as executor:
            pending = {executor.submit(run, job): job for job in jobs}
            for future in as_completed(pending):
                row, seed, arm, *_ = pending[future]
                try:
                    result = future.result()
                except Exception as error:
                    result = {'id': row['id'], 'size': row['size'], 'seed': seed,
                              'arm': arm, 'error': repr(error), 'exception': str(error)}
                stream.write(json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n')
                stream.flush()
                status = 'ERROR' if 'error' in result else result['checkpoints'][-1]['objective_h']
                print(row['id'], seed, arm, status, flush=True)
    (args.output / 'runtime.json').write_text(json.dumps({'wall_s': perf_counter() - start}) + '\n',
                                             encoding='utf-8')


if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'main', 'serial'), required=True)
    parser.add_argument('--baseline', type=Path, default=BASELINE_PATH)
    parser.add_argument('--output', type=Path, required=True)
    execute(parser.parse_args())
