"""Paired effects, coverage, time profiles and native literature-upper comparisons."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.rl_benchmark import read_lines
from experiments.rl_v2_replay_analysis import paired_interval


def instance_effects(index, keys, arm, comparator, cut):
    coverage = Counter()
    case_effects = defaultdict(list)
    for case, seed in sorted(keys):
        left = index.get((case, seed, arm, cut), {}).get('objective_h')
        right = index.get((case, seed, comparator, cut), {}).get('objective_h')
        coverage[f'{int(left is not None)}{int(right is not None)}'] += 1
        if left is not None and right is not None:
            case_effects[case].append(100 * (right - left) / right)
    gain = paired_interval(case_effects)
    pair_values = np.asarray([mean(x) for _, x in sorted(case_effects.items())], dtype=float)
    if len(pair_values):
        selection = np.random.default_rng(82421).choice([-1., 1.], (10000, len(pair_values)))
        null = (selection * pair_values).mean(1)
        p = (1 + int((abs(null) >= abs(pair_values.mean()) - 1e-14).sum())) / (1 + len(null))
    else:
        p = None
    return {'arm': arm, 'control': comparator, 'cut_s': cut, 'coverage': dict(coverage),
            'saving': gain, 'two_sided_sign_flip_p': p}


def holm(contrasts):
    valid = [row for row in contrasts if row['two_sided_sign_flip_p'] is not None]
    count = len(valid)
    prior = 0.
    for j, row in enumerate(sorted(valid, key=lambda x: x['two_sided_sign_flip_p'])):
        prior = max(prior, min(1., row['two_sided_sign_flip_p'] * (count-j)))
        row['holm_p'] = prior


def analyze(directory, output):
    raw = read_lines(directory / 'trials.jsonl')
    meta = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    planned = [(case, seed, arm) for case, seed, arm, *_ in meta['jobs']]
    observed = [(row['fingerprint'], row['seed'], row['arm']) for row in raw]
    if len(observed) != len(set(observed)) or set(observed) != set(planned):
        raise ValueError('Benchmark trial ledger differs from the registered matrix')
    output.mkdir(parents=True, exist_ok=False)
    trial_rows, objectives = [], {}
    for run in raw:
        if 'error' in run:
            continue
        for check in run['checkpoints']:
            name = run['fingerprint'], run['seed'], run['arm'], check['cut_s']
            objectives[name] = check
            value, upper = check['objective_h'], run['published_upper_h']
            gap = 100 * (value - upper) / upper if value is not None and upper else None
            trial_rows.append({'id': run['id'], 'fingerprint': run['fingerprint'], 'seed': run['seed'],
                               'arm': run['arm'], 'population': run['population'], 'size': run['size'],
                               'cut_s': check['cut_s'], 'status': check['status'], 'objective_h': value,
                               'published_upper_h': upper, 'gap_to_reviewed_upper_pct': gap,
                               'time_to_best_s': check['time_to_best_s'],
                               'pricing_requests': check['effort'].get('pricing_requests', 0),
                               'oracle_executions': check['effort'].get('oracle_solver_executions', 0),
                               'overrun_s': run['terminal_overrun_s']})
    cols = ('id', 'fingerprint', 'seed', 'arm', 'population', 'size', 'cut_s', 'status', 'objective_h',
            'published_upper_h', 'gap_to_reviewed_upper_pct', 'time_to_best_s', 'pricing_requests',
            'oracle_executions', 'overrun_s')
    with (output / 'trials.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=cols)
        writer.writeheader()
        writer.writerows(trial_rows)
    groups = defaultdict(list)
    for row in trial_rows:
        groups[row['population'], row['size'], row['cut_s'], row['arm']].append(row)
    tabular = []
    for (population, size, cut, arm), rows in sorted(groups.items()):
        covers = [r for r in rows if r['objective_h'] is not None]
        published = [r for r in covers if r['gap_to_reviewed_upper_pct'] is not None]
        tabular.append({'population': population, 'size': size, 'cut_s': cut, 'arm': arm,
                        'rows': len(rows), 'covers': len(covers),
                        'mean_gap_to_reviewed_upper_pct': mean(r['gap_to_reviewed_upper_pct'] for r in published)
                        if published else None, 'median_time_to_best_s':
                        median(r['time_to_best_s'] for r in covers) if covers else None,
                        'median_exact_executions': median(r['oracle_executions'] for r in rows)})
    known = meta['cases']
    arms = sorted({arm for _, _, arm in planned} - {'rl_full'})
    cuts = sorted({cut for _, _, _, cutoffs, _ in meta['jobs'] for cut in cutoffs})
    population = sorted({r['population'] for r in known.values()})
    contrasts = []
    for pop in population:
        for cut in cuts:
            keys = {(case, seed) for case, seed, _, cutoffs, _ in meta['jobs']
                    if cut in cutoffs and case in known and known[case]['population'] == pop
                    and known[case]['size'] >= 160}
            if keys:
                group = [instance_effects(objectives, keys, 'rl_full', arm, cut) | {'population': pop}
                         for arm in arms]
                holm(group)
                contrasts.extend(group)
    defects = [r for r in raw if 'error' in r]
    result = {'mode': meta['mode'], 'completed_runs': len(raw), 'errors': defects,
              'validation_checkpoints': dict(Counter(r['status'] for r in trial_rows)),
              'estimated_worker_hours': sum(r.get('full_worker_s', 0) for r in raw) / 3600,
              'groups': tabular, 'paired_large_instances': contrasts,
              'upper_witnesses': [r for r in trial_rows if r['gap_to_reviewed_upper_pct'] is not None
                                  and r['objective_h'] < r['published_upper_h'] - .005],
              'unmatched_or_error_trials_reported_separately': len(defects)}
    (output / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return result


def plot(summary, output):
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    rows = [r for r in summary['groups'] if r['population'] == 'native' and
            r['mean_gap_to_reviewed_upper_pct'] is not None]
    if not rows:
        return
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.7), sharey=True, layout='constrained')
    for axis, size in zip(axes, (80, 160, 320), strict=True):
        for arm in ('B0', 'bridge', 'analytic', 'alns', 'rl_full', 'rl_myopic', 'rl_masked'):
            subset = sorted((r for r in rows if r['size'] == size and r['arm'] == arm), key=lambda r: r['cut_s'])
            if subset:
                axis.plot([r['cut_s'] for r in subset], [r['mean_gap_to_reviewed_upper_pct'] for r in subset],
                          marker='o', markersize=3, label=arm)
        axis.set_xscale('log')
        axis.set(title=f'{size} customers', xlabel='Time budget (s)')
        axis.grid(alpha=.25)
    axes[0].set_ylabel('Mean gap to reviewed upper (%)')
    axes[-1].legend(fontsize=8)
    fig.savefig(output / 'native_anytime.pdf')
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot(analyze(args.directory, args.output), args.output)
