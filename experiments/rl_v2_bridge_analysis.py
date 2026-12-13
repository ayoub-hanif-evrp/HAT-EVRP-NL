"""Compute paired bridge effects and exact run accounting from the raw ledger."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from math import fsum
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.rl_v2_bridge import CONFIG
from experiments.rl_benchmark import read_lines


CONTRASTS = (('A1', 'A0'), ('A2', 'A0'), ('A3', 'A0'), ('A3', 'A1'), ('A3', 'A2'),
             ('A4', 'A0'), ('A5', 'A1'), ('A5', 'A4'), ('A6', 'A0'), ('A5', 'A6'))


def paired(rows, treatment, control, cut, replicates):
    selected = {arm: {} for arm in (treatment, control)}
    covers = Counter()
    for row in rows:
        if row['arm'] in selected:
            check = next((r for r in row.get('checkpoints', ()) if r['cut_s'] == cut), {})
            selected[row['arm']][row['id'], row['seed']] = check.get('objective_h')
    left, right = selected[treatment], selected[control]
    case_effects = defaultdict(list)
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key), right.get(key)
        covers[f'{int(a is not None)}{int(b is not None)}'] += 1
        if a is not None and b is not None:
            case_effects[key[0]].append(100 * (b - a) / b)
    values = np.array([mean(x) for _, x in sorted(case_effects.items())])
    if len(values):
        rng = np.random.default_rng(162691)
        bootstrap = values[rng.integers(len(values), size=(replicates, len(values)))].mean(1)
        low, high = map(float, np.quantile(bootstrap, (.025, .975)))
        effect = float(values.mean())
    else:
        effect = low = high = None
    return {'treatment': treatment, 'control': control, 'cut_s': cut, 'joint_cases': len(values),
            'joint': covers['11'], 'only_treatment': covers['10'], 'only_control': covers['01'],
            'neither': covers['00'], 'saving_pct': effect, 'ci95': [low, high],
            'wins': int((values > 1e-8).sum()), 'ties': int((abs(values) <= 1e-8).sum()),
            'losses': int((values < -1e-8).sum())}


def summarize(directory, spec, *, incomplete=False):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    rows = read_lines(directory / 'trials.jsonl')
    planned = {(name, seed, arm) for name, seed, arm, _ in manifest['jobs']}
    have = {(row['id'], row['seed'], row['arm']) for row in rows}
    if len(have) != len(rows) or have - planned or (not incomplete and have != planned):
        raise ValueError('Bridge ledger differs from registered jobs')
    if incomplete:
        complete_blocks = [key for key, total in Counter((r['id'], r['seed']) for r in rows).items()
                           if total == len(spec['arms'])]
        comparison_rows = [r for r in rows if (r['id'], r['seed']) in complete_blocks]
    else:
        comparison_rows = rows
    cuts = manifest['cuts']
    groups = {str(n): [r for r in comparison_rows if r['size'] == n] for n in (80, 160, 320)}
    groups['pooled'] = comparison_rows
    contrasts = {key: [paired(group, a, b, cut, spec['bootstrap_replicates'])
                      for cut in cuts for a, b in CONTRASTS] for key, group in groups.items()}
    metadata = {}
    for arm in spec['arms']:
        group = [r for r in comparison_rows if r['arm'] == arm and 'error' not in r]
        metadata[arm] = {'successful_runs': len(group)}
        if group:
            counter_names = ('constructive_prices', 'pricing_requests', 'pricing_hits', 'unknown',
                             'oracle_requests', 'oracle_solver_executions', 'oracle_cache_hits',
                             'feasible_prices', 'unresolved_deferred', 'unresolved_retries',
                             'local_moves', 'local_candidates', 'assemblies', 'regional_assemblies',
                             'v2_region_attempts', 'v2_region_improvements')
            metadata[arm].update(max_overrun_s=max(r['terminal_overrun_s'] for r in group),
                                 median_effort={k: median(r['effort'].get(k, 0) for r in group)
                                                for k in counter_names if any(k in r['effort'] for r in group)})
    bridge = next(s for s in contrasts['pooled'] if s['treatment'] == 'A4' and s['control'] == 'A0'
                  and s['cut_s'] == cuts[-1])
    low, high = bridge['ci95']
    margin = spec['compatibility_margin_pct']
    return {'mode': manifest['mode'], 'complete': have == planned, 'registered': len(planned),
            'completed': len(have), 'errors': [r for r in rows if 'error' in r],
            'completed_worker_hours': fsum(r.get('worker_s', 0.) for r in rows) / 3600,
            'completed_offline_validation_s': fsum(r.get('offline_validation_s', 0.) for r in rows),
            'coverage_at_cuts': {cut: dict(Counter(check['status'] for r in rows
                                                 for check in r.get('checkpoints', ())
                                                 if check['cut_s'] == cut)) for cut in cuts},
            'paired': contrasts, 'arm_effort': metadata,
            'wall_compatibility_equivalence': have == planned and manifest['mode'] == 'main'
            and low is not None and -margin <= low <= high <= margin
            and bridge['only_treatment'] == bridge['only_control'] == bridge['neither'] == 0}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--incomplete', action='store_true')
    args = parser.parse_args()
    settings = json.loads(CONFIG.read_text(encoding='utf-8'))['bridge']
    report = summarize(args.directory, settings, incomplete=args.incomplete)
    serialized = json.dumps(report, allow_nan=False, indent=2) + '\n'
    if args.output:
        with args.output.open('x', encoding='utf-8') as stream:
            stream.write(serialized)
    else:
        print(serialized)
