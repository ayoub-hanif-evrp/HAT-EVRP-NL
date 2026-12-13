"""Analyze counterfactual headroom by instance, retaining failed actions."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import mean, median

import numpy as np

from experiments.rl_benchmark import read_lines


def paired_interval(groups, replicates=10000):
    values = np.asarray([mean(v) for _, v in sorted(groups.items())], dtype=float)
    if not len(values):
        return {'instances': 0, 'pct': None, 'ci95': [None, None]}
    generator = np.random.default_rng(219401)
    index = generator.integers(len(values), size=(replicates, len(values)))
    interval = np.quantile(values[index].mean(1), [.025, .975]).tolist()
    return {'instances': len(values), 'pct': float(values.mean()), 'ci95': interval,
            'wins': int((values > 1e-8).sum()), 'ties': int((abs(values) <= 1e-8).sum()),
            'losses': int((values < -1e-8).sum())}


def summarize(rows, manifest):
    arms = manifest['menu']
    actions = defaultdict(list)
    adv = {arm: defaultdict(list) for arm in arms}
    regrets = {arm: defaultdict(list) for arm in arms}
    envelope = defaultdict(list)
    vs_geo = defaultdict(list)
    paired_snapshots = 0
    failures = []
    for job in rows:
        if 'error' in job:
            failures.append(job)
            continue
        case = job['id']
        for stage in job['stages']:
            if 'error' in stage:
                failures.append({'id': case, 'seed': job['seed'], **stage})
                continue
            by_arm = {row['action']: row for row in stage['actions']}
            if set(by_arm) != set(arms):
                raise ValueError('Counterfactual snapshot lost a registered action')
            paired_snapshots += 1
            available = [row['q_pct'] for row in by_arm.values() if 'q_pct' in row]
            best = max(available) if available else None
            for arm, record in by_arm.items():
                if 'error' in record:
                    failures.append({'id': case, 'seed': job['seed'], 'snapshot': stage['sample_s'], **record})
                else:
                    actions[arm].append(record)
                    if record['counterfactual_advantage_pct'] is not None:
                        adv[arm][case].append(record['counterfactual_advantage_pct'])
                    regrets[arm][case].append(best - record['q_pct'])
            control = by_arm['continue_b0'].get('q_pct')
            geo = by_arm['region_geo'].get('q_pct')
            if best is not None and control is not None:
                envelope[case].append(best - control)
            if best is not None and geo is not None:
                vs_geo[case].append(best - geo)
    summary = {}
    for arm in arms:
        group = actions[arm]
        if not group:
            summary[arm] = {'completed': 0}
            continue
        summary[arm] = {'completed': len(group), 'A_cf': paired_interval(adv[arm]),
                        'regret': paired_interval(regrets[arm]),
                        'objective_success_fraction': mean(r['q_pct'] > 1e-8 for r in group),
                        'immediate_success_fraction': mean(r['immediate_pct'] > 1e-8 for r in group),
                        'late_returns': sum(r['terminal_overrun_s'] > 0 for r in group),
                        'median_new_columns': median(r['new_or_improved_columns'] for r in group),
                        'median_action_s': median(r['action_s'] for r in group),
                        'statuses': dict(Counter(r['action_record']['status'] for r in group))}
    return {'mode': manifest['mode'], 'jobs': len(rows), 'registered_jobs': manifest['job_count'],
            'snapshots': paired_snapshots, 'failures': failures, 'arms': summary,
            'sampled_menu_envelope_over_b0': paired_interval(envelope),
            'sampled_menu_envelope_over_geography': paired_interval(vs_geo),
            'envelope_interpretation': 'Ex-post within-menu maximum. Includes selection noise and all work is charged per tested arm.'}


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads((args.directory / 'manifest.json').read_text(encoding='utf-8'))
    rows = read_lines(args.directory / 'trials.jsonl')
    if len(rows) != manifest['job_count']:
        raise ValueError('Counterfactual job ledger incomplete')
    with args.output.open('x', encoding='utf-8') as stream:
        json.dump(summarize(rows, manifest), stream, indent=2, allow_nan=False)
        stream.write('\n')
