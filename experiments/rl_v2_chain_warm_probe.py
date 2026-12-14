"""Compare teacher-only initialization with PPO on new nonlinear chain episodes."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter

import torch

from experiments.rl_benchmark import ROOT
from experiments.rl_v2_chain_learning_probe import episode
from experiments.rl_v2_replay_analysis import paired_interval
from experiments.rl_v2_train import CONFIG as PPO_CONFIG, model_digest, path_likelihood, ppo, save_checkpoint
from rf_nco.rl_v2.policy import EjectionActorCritic


CONFIG = ROOT / 'configs/hat_rl_v2_chain_warm_probe.json'
SCRATCH = ROOT / 'results/hat_rl_v2/chain-learning-probe/resume.pt'


def execute(output):
    torch.set_num_threads(1)
    config = json.loads(CONFIG.read_text(encoding='utf-8'))
    options = json.loads(PPO_CONFIG.read_text(encoding='utf-8'))['registered']
    torch.manual_seed(config['policy_seed'])
    rng = torch.Generator().manual_seed(config['policy_seed'])
    start = perf_counter()
    limit = config['chain_budget_s']
    actor = EjectionActorCritic()
    teacher = []
    for n in range(config['teacher_episodes']):
        path, _ = episode(config['teacher_seed_start']+n, limit, treatment='greedy', record_teacher=True)
        teacher.extend(path)
    optim = torch.optim.AdamW(actor.parameters(), lr=options['learning_rate'])
    supervised = []
    for _ in range(config['teacher_epochs']):
        losses = []
        for batch in torch.randperm(len(teacher), generator=rng).split(config['supervised_batch']):
            logp, _, _ = path_likelihood(actor, [teacher[j] for j in batch])
            loss = -logp.mean()
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(actor.parameters(), .5, error_if_nonfinite=True)
            optim.step()
            losses.append(float(loss.detach()))
        supervised.append(mean(losses))
    warm = EjectionActorCritic()
    warm.load_state_dict(actor.state_dict())
    ppo_optim = torch.optim.AdamW(actor.parameters(), lr=options['learning_rate'])
    pending, updates, training = [], [], []
    for n in range(config['ppo_episodes']):
        trace, row = episode(config['ppo_seed_start']+n, limit, actor)
        training.append(row)
        if trace:
            pending.append(trace)
        if (n+1) % config['ppo_rollout_episodes'] == 0 and pending:
            updates.append(ppo(actor, ppo_optim, pending, options, gamma=1., rng=rng))
            pending.clear()
    scratch = EjectionActorCritic()
    scratch.load_state_dict(torch.load(SCRATCH, weights_only=True, map_location='cpu')['model'])
    heldout, by_seed = [], defaultdict(dict)
    for j in range(config['held_out_episodes']):
        seed = config['evaluation_seed_start']+j
        for treatment, net in [('analytic', None), ('scratch', scratch), ('warm', warm), ('warm_ppo', actor)]:
            for decode in (('fixed',) if net is None else ('greedy', 'sampled')):
                _, row = episode(seed, limit, net, 'greedy' if net is None else 'actor', greedy_decode=decode == 'greedy')
                heldout.append(row | {'treatment': treatment, 'decode': decode})
                by_seed[seed][treatment, decode] = row['saving_pct']
    stats = {}
    for decode in ('greedy', 'sampled'):
        stats[decode] = {control: paired_interval({
            seed: [value['warm_ppo', decode] - value[control, control_decode]]
            for seed, value in by_seed.items()
        }) for control, control_decode in [('analytic', 'fixed'), ('scratch', decode), ('warm', decode)]}
    output.mkdir(parents=True, exist_ok=False)
    warm_path = output/'warm_start.pt'
    torch.save({'model': warm.state_dict()}, warm_path)
    checkpoint = save_checkpoint(output, {'probe': 'warm', 'episodes': len(training)}, actor,
                                 ppo_optim, Random(config['policy_seed']), rng)
    for file, rows in [('training.jsonl', training), ('heldout.jsonl', heldout)]:
        (output/file).write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows), encoding='utf-8')
    summary = {'protocol_sha256': sha256(CONFIG.read_bytes()).hexdigest(), 'teacher_episodes': len(teacher),
               'supervised_loss': supervised, 'ppo_episodes': len(training), 'ppo_updates': updates,
               'heldout_episodes': len(by_seed), 'heldout_differences': stats,
               'warm_actor_sha256': model_digest(warm, actor=True), 'ppo_actor_sha256': model_digest(actor, actor=True),
               'warm_weights_sha256': sha256(warm_path.read_bytes()).hexdigest(),
               'ppo_checkpoint_sha256': sha256(checkpoint.read_bytes()).hexdigest(),
               'worker_s': perf_counter()-start}
    (output/'analysis.json').write_text(json.dumps(summary, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    execute(parser.parse_args().output)
