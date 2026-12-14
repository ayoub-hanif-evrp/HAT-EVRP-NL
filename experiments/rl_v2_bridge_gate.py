"""Record the wall-compatibility gate and select a mathematically safe retry cadence."""

from argparse import ArgumentParser
import json
from pathlib import Path

from experiments.rl_benchmark import read_lines
from experiments.rl_v2_bridge import CONFIG
from experiments.rl_v2_bridge_analysis import paired, summarize
from experiments.rl_v2_retry_bridge import OPTIMIZED, PRECISION


def gate(root, output):
    spec = json.loads(CONFIG.read_text(encoding='utf-8'))['bridge']
    fixed = json.loads((root / 'bridge-fixed.json').read_text(encoding='utf-8'))
    main = summarize(root / 'bridge-main', spec)
    serial = summarize(root / 'bridge-serial', spec)
    retry = json.loads((root / 'bridge-retry' / 'analysis.json').read_text(encoding='utf-8'))
    last_cut = spec['cuts_s'][-1]
    rows = [*read_lines(root / 'bridge-main' / 'trials.jsonl'), *read_lines(root / 'bridge-retry' / 'trials.jsonl')]
    same = paired(rows, 'A4', 'A0', last_cut, spec['bootstrap_replicates'])
    low, high = same['ci95']
    margin = spec['compatibility_margin_pct']
    errors = [*main['errors'], *serial['errors'], *retry['errors']]
    operational = (not errors and all(row['exact_replay'] for row in fixed['records'])
                   and same['only_treatment'] == same['only_control'] == same['neither'] == 0)
    wall_pass = low is not None and -margin <= low <= high <= margin
    contrast = next(row for row in retry['contrasts']
                    if row['treatment'] == 'A7' and row['control'] == 'A1' and row['cut_s'] == last_cut)
    effort = retry['median_effort']
    keep = (not retry['errors'] and
            contrast['only_control'] == contrast['neither'] == 0 and contrast['ci95'][1] is not None
            and contrast['ci95'][1] >= 0 and
            effort['A7']['unresolved_retries'] <= .5 * effort['A1']['unresolved_retries'])
    selection = {'passed': bool(operational and wall_pass), 'fixed_work_and_coverage': bool(operational),
                 'wall_equivalence': bool(wall_pass), 'margin_pct': margin, 'compatibility': same,
                 'main_wall_equivalence': main['wall_compatibility_equivalence'],
                 'retry_selected': 'A7' if keep else 'A1',
                 'retry_backoff': 2048 if keep else 24, 'retry_contrast': contrast,
                 'retry_effort': effort, 'errors': errors}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(selection, stream, indent=2, allow_nan=False)
        stream.write('\n')


def optimized_gate(root, output):
    spec = json.loads(OPTIMIZED.read_text(encoding='utf-8'))
    timed = json.loads((root / 'bridge-optimized' / 'analysis.json').read_text(encoding='utf-8'))
    manifest = json.loads((root / 'bridge-optimized' / 'manifest.json').read_text(encoding='utf-8'))
    fixed = json.loads((root / 'bridge-fixed-optimized.json').read_text(encoding='utf-8'))
    compatibility = next(row for row in timed['contrasts'] if row['treatment'] == 'A8'
                         and row['control'] == 'A0' and row['cut_s'] == spec['cuts_s'][-1])
    lo, hi = compatibility['ci95']
    margin = spec['compatibility_margin_pct']
    jobs = len(manifest['jobs'])
    passed = (not timed['errors'] and timed['completed'] == jobs
              and timed['validated_checkpoints'] == jobs * len(spec['cuts_s'])
              and all(row['exact_replay'] for row in fixed['records'])
              and compatibility['joint'] * len(spec['arms']) == jobs
              and lo is not None and -margin <= lo <= hi <= margin)
    selection = {'passed': passed, 'margin_pct': margin, 'compatibility': compatibility,
                 'safe_backoff': spec['retry_request_backoff']}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(selection, stream, indent=2, allow_nan=False)
        stream.write('\n')


def precision_gate(root, output):
    spec = json.loads(PRECISION.read_text(encoding='utf-8'))
    main, next_run = (root / name for name in ('bridge-optimized', 'bridge-precision'))
    manifests = [json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
                 for directory in (main, next_run)]
    first, second = manifests
    scientific_sources = ('experiments/rl_v2_bridge.py', 'rf_nco/montoya_pricing.py',
                          'rf_nco/rl_v2/pricing.py', 'rf_nco/rl_v2/state.py')
    if first['baseline'] != second['baseline'] or any(
        first['source_files'][name] != second['source_files'][name] for name in scientific_sources
    ):
        raise ValueError('The timed bridge implementations differ between registrations')
    if {key[2] for key in first['jobs']} & {key[2] for key in second['jobs']}:
        raise ValueError('Independent bridge registrations overlap in execution seeds')
    errors, rows = [], []
    for directory, manifest in zip((main, next_run), manifests, strict=True):
        raw = read_lines(directory / 'trials.jsonl')
        expected = {(case, seed, arm) for case, _, seed, arm in manifest['jobs']}
        actual = {(row['id'], row['seed'], row['arm']) for row in raw}
        if actual != expected or len(raw) != len(expected):
            raise ValueError('Bridge ledger differs from its registered trial matrix')
        rows.extend(raw)
        errors.extend(row for row in raw if 'error' in row)
    cut = spec['cuts_s'][-1]
    repetitions = json.loads(CONFIG.read_text(encoding='utf-8'))['bridge']['bootstrap_replicates']
    comparison = paired(rows, 'A8', 'A0', cut, repetitions)
    lower, upper = comparison['ci95']
    margin = spec['compatibility_margin_pct']
    fixed = json.loads((root / 'bridge-fixed-optimized.json').read_text(encoding='utf-8'))['records']
    pairs = sum(arm == 'A8' for manifest in manifests for _, _, _, arm in manifest['jobs'])
    passed = (not errors and all(record['exact_replay'] for record in fixed)
              and comparison['joint'] == pairs and lower is not None and -margin <= lower <= upper <= margin)
    result = {'passed': passed, 'margin_pct': margin, 'compatibility': comparison,
              'safe_backoff': spec['retry_request_backoff'], 'errors': errors}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--optimized', action='store_true')
    mode.add_argument('--precision', action='store_true')
    args = parser.parse_args()
    evaluate = precision_gate if args.precision else optimized_gate if args.optimized else gate
    evaluate(args.root, args.output)
