"""Matched 160/320-customer follow-up for retry cadence and wall compatibility."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
from random import Random
from statistics import median
import subprocess

from experiments.rl_benchmark import BASELINE_PATH, ROOT, read_lines
from experiments.rl_v2_bridge import CONFIG as BRIDGE, run as run_original
from experiments.rl_v2_bridge_analysis import paired


CONFIG = ROOT / 'configs/hat_rl_v2_retry.json'
OPTIMIZED = ROOT / 'configs/hat_rl_v2_bridge_optimized.json'
PRECISION = ROOT / 'configs/hat_rl_v2_bridge_precision.json'


def run(job):
    row, seed, arm, cuts, pin, primary, retry = job
    if arm == 'A7':
        changed = primary | {'unresolved_retry_request_backoff': retry}
        record = run_original((row, seed, 'A1', cuts, pin, changed))
        return record | {'arm': 'A7', 'unresolved_retry_request_backoff': retry}
    if arm == 'A9':
        primary = primary | {'unresolved_retry_request_backoff': retry}
    return run_original((row, seed, arm, cuts, pin, primary))


def execute(output, *, optimized=False, precision=False):
    protocol = PRECISION if precision else OPTIMIZED if optimized else CONFIG
    spec = json.loads(protocol.read_text(encoding='utf-8'))
    registered = json.loads(BRIDGE.read_text(encoding='utf-8'))
    primary = registered['bridge']
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=BASELINE_PATH, text=True).strip()
    if revision != registered['baseline'] or subprocess.check_output(
        ['git', 'status', '--porcelain', '--untracked-files=no'], cwd=BASELINE_PATH
    ):
        raise ValueError('The pinned B0 worktree differs from the registered baseline')
    all_rows = read_lines(ROOT / 'results/montoya_search/registry.jsonl')
    native = [r for r in all_rows if r['id'] in primary['development']
              and r['split'] == 'development' and r['size'] in spec['sizes']]
    if len(native) != (12 if optimized or precision else 8):
        raise ValueError('Unexpected count of registered development cases')
    blocks = [(row, seed) for row in native for seed in spec['seeds']]
    rng = Random(spec['shuffle_seed'])
    rng.shuffle(blocks)
    cuts = tuple(spec['cuts_s'])
    jobs = []
    for case, seed in blocks:
        arms = spec['arms'].copy()
        rng.shuffle(arms)
        backoff = spec.get('retry_request_backoff', spec.get('a7_retry_request_backoff'))
        jobs.extend((case, seed, arm, cuts, BASELINE_PATH, primary, backoff) for arm in arms)
    output.mkdir(parents=True, exist_ok=False)
    manifest = {'spec_sha256': sha256(protocol.read_bytes()).hexdigest(),
                'jobs': [(job[0]['id'], job[0]['fingerprint'], job[1], job[2]) for job in jobs],
                'cuts_s': cuts, 'workers': spec['workers'], 'baseline': revision,
                'source_files': {
                    name: sha256((ROOT / name).read_bytes()).hexdigest()
                    for name in ('experiments/rl_v2_bridge.py', 'experiments/rl_v2_retry_bridge.py',
                                 'rf_nco/montoya_pricing.py', 'rf_nco/rl_v2/pricing.py',
                                 'rf_nco/rl_v2/state.py')
                }}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    rows = []
    with (output / 'trials.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        with ProcessPoolExecutor(spec['workers']) as pool:
            pending = {pool.submit(run, job): job for job in jobs}
            for future in as_completed(pending):
                case, seed, arm, *_ = pending[future]
                try:
                    row = future.result()
                except Exception as error:
                    row = {'id': case['id'], 'seed': seed, 'size': case['size'], 'arm': arm, 'error': repr(error)}
                rows.append(row)
                stream.write(json.dumps(row, separators=(',', ':'), allow_nan=False) + '\n')
                stream.flush()
                print(case['id'], seed, arm, row.get('error', 'complete'), flush=True)
    if precision:
        contrasts = (('A8', 'A0'),)
    elif optimized:
        contrasts = (('A8', 'A0'), ('A9', 'A0'), ('A9', 'A8'))
    else:
        contrasts = (('A7', 'A1'), ('A7', 'A0'), ('A4', 'A0'))
    analyses = [paired(rows, a, b, cut, primary['bootstrap_replicates']) for cut in cuts
                for a, b in contrasts]
    keys = ('unresolved_deferred', 'unresolved_retries', 'oracle_solver_executions', 'local_moves')
    effort = {}
    for arm in spec['arms']:
        work = [row['effort'] for row in rows if row['arm'] == arm and 'effort' in row]
        effort[arm] = {k: median(r.get(k, 0) for r in work) for k in keys} if work else {}
    report = {'contrasts': analyses, 'median_effort': effort, 'errors': [row for row in rows if 'error' in row],
              'completed': len(rows), 'validated_checkpoints': sum(check['status'] == 'FEASIBLE'
                         for row in rows for check in row.get('checkpoints', [])),
              'worker_hours': sum(row.get('worker_s', 0.) for row in rows) / 3600}
    (output / 'analysis.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--optimized', action='store_true')
    mode.add_argument('--precision', action='store_true')
    args = parser.parse_args()
    execute(args.output, optimized=args.optimized, precision=args.precision)
