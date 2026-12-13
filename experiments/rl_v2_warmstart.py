"""Counterfactual supervision for initialization and held-out regret measurement."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np
from scipy.stats import rankdata
import torch

from experiments.rl_benchmark import read_lines
from experiments.rl_v2_replay_analysis import paired_interval
from rf_nco.rl_v2.features import Menu
from rf_nco.rl_v2.policy import EjectionActorCritic, pack_menus


ARMS = ('continue_b0', 'region_geo', 'chain_greedy', 'assemble', 'dual')


def examples(directory, expected_population):
    manifest = json.loads((directory / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['population'] != expected_population:
        raise ValueError('Warm-start training and validation use separate registered populations')
    rows = read_lines(directory / 'trials.jsonl')
    if len(rows) != manifest['job_count']:
        raise ValueError('Cannot train or score a partially completed replay experiment')
    retained, omitted = [], []
    for record in rows:
        if 'error' in record:
            omitted.append({'id': record['draw'], 'seed': record['seed'], 'reason': record['error']})
            continue
        for state in record['stages']:
            if 'error' in state:
                omitted.append({'id': record['id'], 'sample_s': state['sample_s'], 'reason': state['error']})
                continue
            labels = {row['action']: row.get('counterfactual_advantage_pct') for row in state['actions']}
            if any(labels.get(arm) is None for arm in ARMS):
                omitted.append({'id': record['id'], 'sample_s': state['sample_s'], 'reason': 'missing action value'})
                continue
            m = state['macro_menu']
            menu = Menu(np.asarray(m['rows'], dtype=np.float32), np.asarray(m['edges'], dtype=np.float32),
                        np.asarray(m['context'], dtype=np.float32), np.asarray(m['operators'], dtype=np.int64),
                        np.asarray(m['efforts'], dtype=bool), tuple(m['targets']))
            if set(menu.operators) != set(range(len(ARMS))):
                omitted.append({'id': record['id'], 'sample_s': state['sample_s'], 'reason': 'incomplete legal macro menu'})
                continue
            retained.append((record['id'], menu, np.asarray([labels[arm] for arm in ARMS], dtype=np.float32)))
    return retained, omitted


def simple_features(menu):
    return np.r_[1., menu.context[:16], np.mean(menu.rows, axis=0), np.max(menu.rows, axis=0)]


def assess(name, data, scores):
    regrets, values, rank_metrics, best_three = (defaultdict(list) for _ in range(4))
    total = defaultdict(list)
    for (case, _, observed), prediction in zip(data, scores, strict=True):
        order = np.argsort(-prediction, kind='stable')
        rank_actual = rankdata(observed)
        rank_predicted = rankdata(prediction)
        if np.ptp(rank_actual) > 0 and np.ptp(rank_predicted) > 0:
            rank_metrics[case].append(float(np.corrcoef(rank_actual, rank_predicted)[0, 1]))
        best = float(np.max(observed))
        chosen = float(observed[order[0]])
        regrets[case].append(best - chosen)
        values[case].append(chosen)
        best_three[case].append(float(np.max(observed[order[:3]])))
        total[case].append(float(np.mean(observed)))
    return {'rule': name, 'regret': paired_interval(regrets), 'top1_counterfactual': paired_interval(values),
            'top3_ex_post': paired_interval(best_three), 'uniform_expected_value': paired_interval(total),
            'mean_instance_rank_correlation': mean(map(mean, rank_metrics.values())) if rank_metrics else None}


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    train_data, omissions_train = examples(args.train, 'train')
    dev_data, omissions_dev = examples(args.validation, 'replay_development')
    if not train_data or not dev_data or {r[0] for r in train_data} & {r[0] for r in dev_data}:
        raise ValueError('No disjoint complete counterfactual examples')
    model = EjectionActorCritic()
    optim = torch.optim.AdamW(model.parameters(), lr=.0003)
    baseline_x = np.stack([simple_features(row[1]) for row in train_data])
    baseline_y = np.stack([row[2] for row in train_data])
    ridge = np.linalg.solve(baseline_x.T @ baseline_x + np.eye(baseline_x.shape[1]), baseline_x.T @ baseline_y)
    metrics = []
    for epoch in range(20):
        batch_loss = []
        for indices in torch.randperm(len(train_data)).split(32):
            group = [train_data[j] for j in indices]
            menus = pack_menus([row[1] for row in group])
            target = torch.as_tensor(np.stack([row[2] for row in group]))
            preference = (target / .12).softmax(1)
            _, _, _, _, _, logits = model.encode(menus)
            loss = -(preference * logits[:, :len(ARMS)].log_softmax(1)).sum(1).mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optim.step()
            batch_loss.append(float(loss.detach()))
        metrics.append({'epoch': epoch + 1, 'train_cross_entropy': mean(batch_loss)})
    with torch.inference_mode():
        prediction = np.vstack([model.encode(pack_menus([m for _, m, _ in dev_data[j:j+32]]))[-1]
                                [:, :len(ARMS)].numpy() for j in range(0, len(dev_data), 32)])
    x = np.stack([simple_features(row[1]) for row in dev_data])
    fixed = np.zeros_like(prediction)
    fixed[:, ARMS.index('region_geo')] = 1.
    keep_search = np.zeros_like(prediction)
    keep_search[:, ARMS.index('continue_b0')] = 1.
    diagnostics = [assess(name, dev_data, value) for name, value in
                   [('supervised_actor', prediction), ('ridge', x @ ridge),
                    ('geography', fixed), ('continue_b0', keep_search)]]
    args.output.mkdir(parents=True, exist_ok=False)
    prefix = args.output / 'warm.pt'
    torch.save({'model': model.state_dict(), 'fit_seed': args.seed}, prefix)
    report = {'fit_seed': args.seed, 'train_cases': len({r[0] for r in train_data}),
              'validation_cases': len({r[0] for r in dev_data}), 'train_rows': len(train_data),
              'validation_rows': len(dev_data), 'train_omissions': omissions_train,
              'validation_omissions': omissions_dev, 'epochs': metrics, 'held_out': diagnostics,
              'checkpoint_sha256': sha256(prefix.read_bytes()).hexdigest()}
    (args.output / 'validation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n',
                                                  encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    train(parser.parse_args())
