"""Collect the closure development ledger and plot the held-out comparisons."""

from argparse import ArgumentParser
from collections import Counter
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path
import platform
from statistics import mean
import sys

from experiments.rl_benchmark import ROOT, read_lines
from experiments.rl_v2_replay_analysis import paired_interval


def load(directory, name='analysis.json'):
    return json.loads((directory/name).read_text(encoding='utf-8'))


def family_results(rows):
    families = {}
    for family in range(3):
        observations = {}
        for row in rows:
            if row['family'] == family and 'saving_pct' in row:
                observations.setdefault(str(row['seed']), {})[row['arm']] = row['saving_pct']
        families[str(family)] = {control: paired_interval({
            seed: [arms['normalized']-arms[control]] for seed, arms in observations.items()
            if 'normalized' in arms and control in arms}) for control in ('unscaled', 'warm', 'analytic')}
    return families


def summarize(root):
    training = root/'closure-training'
    fixture = load(training, 'fixture-analysis.json')
    fit = load(training)
    hierarchy = read_lines(training/'hierarchical.jsonl')
    holdout = read_lines(training/'fixture-holdout.jsonl')
    audit = read_lines(training/'counterfactual.jsonl')
    actions = Counter()
    for row in hierarchy:
        actions.update(row['actions'])
    phases = ('closure-support','closure-followup','closure-transfer','closure-clock','closure-clock-isolation')
    phase_data = {name: load(root/name) for name in phases}
    transfer = phase_data['closure-transfer']['comparisons']
    controls = ('ppo-sampled', 'ppo-greedy', 'ppo-beam')
    spec = json.loads((ROOT/'configs/hat_rl_v2_closure_study.json').read_text(encoding='utf-8'))
    training_hash = sha256((training/'resume.pt').read_bytes()).hexdigest()
    if training_hash != fit['checkpoint_sha256']:
        raise ValueError('Hierarchical training checkpoint differs from its receipt')
    validated = {}
    timing = {}
    native_outcomes = {}
    evidence_errors = []
    reference_file = ROOT/'results/montoya_final/analysis/references.csv'
    with reference_file.open(encoding='utf-8', newline='') as stream:
        upper = {row['id']: float(row['reviewed_upper_h']) for row in DictReader(stream)
                 if row['reviewed_upper_h']}
    for name in phases:
        trials = read_lines(root/name/'trials.jsonl')
        valid = [x for row in trials for x in row.get('arms', {}).values() if 'verified' in x]
        validated[name] = len(valid)
        timing[name] = {'maximum_arm_worker_s': max((x['worker_s'] for x in valid), default=0.),
                        'overruns': sum(x.get('terminal_overrun_s',0.) > 0. for x in valid)}
        evidence_errors.extend(phase_data[name]['errors'])
        if name in ('closure-transfer', 'closure-clock', 'closure-clock-isolation'):
            if load(root/name, 'manifest.json')['weights_sha256'] != training_hash:
                raise ValueError('Transfer and training checkpoint hashes differ')
            native_outcomes[name] = [{
                'id': row['id'], 'size': row['size'], 'reviewed_rounded_upper_h': upper.get(row['id']),
                'arms': {arm: {'objective_h': result['verified']['objective_h'],
                               'time_to_best_residual_s': result['verified']['time_to_best_s'],
                               'gap_to_rounded_upper_pct': (100*(result['verified']['objective_h'] /
                                  upper[row['id']]-1) if row['id'] in upper else None),
                               'actions': result['actions']}
                         for arm,result in row['arms'].items()}
            } for row in sorted(trials,key=lambda x: x['id']) if 'arms' in row]
    savings = {name: transfer[name] for name in controls}
    passed = (not evidence_errors and len(hierarchy) == spec['training_episodes']
              and any(result['instances'] == 4 and result['pct'] >= .5 and result['ci95'][0] > 0.
                      for result in savings.values()))
    worker_s = {'training': fit['worker_s']} | {k: v['worker_s'] for k,v in phase_data.items()}
    return {
        'scope': 'Development. No locked evaluation results were accessed.',
        'versions': {'platform': platform.platform(), 'python': sys.version.split()[0]},
        'paired_transfer': transfer, 'paired_residual_clock': phase_data['closure-clock']['comparisons'],
        'single_pair_clock_isolation': {
            'relative_saving_pct': phase_data['closure-clock-isolation']['comparisons']['corrected vs parent clock']['pct'],
            'instances': phase_data['closure-clock-isolation']['jobs'],
            'inference': 'One development pair. No interval estimate for a population effect.',
        },
        'native_outcomes': native_outcomes, 'reference_file_sha256': sha256(reference_file.read_bytes()).hexdigest(),
        'family_outcomes': family_results(holdout), 'fixture_pooled': fixture['fixture_holdout'],
        'fixture_ppo_steps': {arm: sum(x['gradient_steps'] for x in rounds)
                              for arm,rounds in fixture['fixture_learning'].items()},
        'counterfactual_fixtures': len(audit), 'counterfactual_errors': [r for r in audit if 'error' in r],
        'fixture_holdout_errors': [r for r in holdout if 'error' in r],
        'verified_hierarchical_episodes': len(hierarchy),
        'hierarchical_grad_steps': sum(u['gradient_steps'] for u in fit['updates']),
        'hierarchical_actions': dict(actions), 'hierarchical_mean_saving_pct': mean(r['saving_pct'] for r in hierarchy),
        'hierarchical_updates': fit['updates'],
        'verified_covers_by_study': validated, 'timing': timing, 'errors': evidence_errors,
        'worker_s': worker_s, 'total_worker_s': sum(worker_s.values()),
        'registered_worker_budget_s': spec['worker_budget_s'],
        'gate_passed': passed, 'locked_confirmation_opened': False, 'checkpoint_sha256': training_hash,
    }


def plot(summary, output):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt

    def interval_plot(ax, results, labels, unit):
        for j, (label, key) in enumerate(labels):
            trial = results[key]
            lo, hi = trial['ci95']
            ax.hlines(j, lo, hi, color='#176b72', linewidth=2)
            ax.scatter(trial['pct'], j, color='#092e3b', zorder=3, s=30)
        ax.axvline(0, color='#626d72', linewidth=.8, linestyle='--')
        ax.set_yticks(range(len(labels)), [label for label, _ in labels])
        ax.invert_yaxis()
        ax.set_xlabel(unit)
        ax.spines[['top','right','left']].set_visible(False)
        ax.tick_params(axis='y', length=0)

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.1), layout='constrained')
    interval_plot(axs[0], summary['fixture_pooled'], (
        ('vs unscaled PPO', 'normalized vs unscaled'), ('vs imitation', 'normalized vs warm'),
        ('vs analytical pointer', 'normalized vs analytic')), 'Difference in saving (percentage points)')
    axs[0].set_title('48 held-out nonlinear fixtures')
    interval_plot(axs[1], summary['paired_transfer'], (
        ('Sampled PPO', 'ppo-sampled'), ('Greedy PPO', 'ppo-greedy'), ('Neural beam', 'ppo-beam'),
        ('Analytical beam', 'analytic-beam')), 'Relative saving against continued B0 (%)')
    axs[1].set_title('Four mature 160/320-customer cases')
    fig.savefig(output, bbox_inches='tight', metadata={'CreationDate': None, 'ModDate': None})
    plt.close(fig)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT/'results/hat_rl_v2')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    result = summarize(args.root)
    (args.output/'analysis.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n', encoding='utf-8')
    plot(result, args.output/'paired-effects.pdf')
