"""Actual on-policy PPO with complete macro/chain likelihoods and resumable updates."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from math import fsum
import os
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from experiments.rl_benchmark import ROOT, check_checkpoints, pack, read_lines
from experiments.rl_train import generalized_advantage, log
from rf_nco.montoya_assembly import AssemblyWorker, optimization_dependencies
from rf_nco.rl_env import NativeDraw, generated
from rf_nco.rl_v2.environment import learned_selector, run_episode
from rf_nco.rl_v2.policy import EjectionActorCritic, pack_menus
from rf_nco.rl_v2.pricing import DEPLOYMENT_RETRY_BACKOFF, LEGACY_RETRY_BACKOFF
from rf_nco.rl_v2.state import BridgeSearch, SearchState


CONFIG = ROOT / 'configs/hat_rl_v2_training.json'


def model_digest(model, *, actor=False):
    digest = sha256()
    for name, value in model.state_dict().items():
        if actor and name.startswith('value.'):
            continue
        digest.update(name.encode())
        digest.update(value.detach().numpy().tobytes())
    return digest.hexdigest()


def path_likelihood(model, records):
    observations, actions, owners, beginnings = [], [], [], []
    for j, record in enumerate(records):
        beginnings.append(len(observations))
        for menu, decision in record.path:
            observations.append(menu)
            actions.append(decision.action)
            owners.append(j)
    _, logp, entropy, values = model(pack_menus(observations), actions=torch.as_tensor(actions))
    transitions = torch.as_tensor(owners)
    joint = logp.new_zeros(len(records)).index_add(0, transitions, logp)
    joint_entropy = logp.new_zeros(len(records)).index_add(0, transitions, entropy)
    return joint, joint_entropy, values[beginnings]


def ppo(model, optimizer, episodes, parameters, *, gamma, rng):
    records, advantages, targets = [], [], []
    for trace in episodes:
        if not trace:
            continue
        value = [t.value for t in trace]
        reward = [t.reward for t in trace]
        done = [False] * (len(trace) - 1) + [True]
        advantage = generalized_advantage(reward, value, (*value[1:], 0.), done, gamma, parameters['gae_lambda'])
        records.extend(trace)
        advantages.extend(advantage)
        targets.extend(advantage + np.asarray(value))
    if not records:
        raise ValueError('No real policy decisions were collected')
    a, v = torch.as_tensor(advantages, dtype=torch.float32), torch.as_tensor(targets, dtype=torch.float32)
    old = torch.as_tensor([t.logp for t in records], dtype=torch.float32)
    value_scale = max(.05, float(v.std(unbiased=False))) if parameters.get('normalize_value') else 1.
    a_std = float(a.std(unbiased=False))
    a = (a - a.mean()) / max(1e-8, a_std)
    metrics = []
    max_replay_error = 0.
    with torch.no_grad():
        for indices in torch.arange(len(records)).split(parameters['minibatch_transitions']):
            replay, _, _ = path_likelihood(model, [records[x] for x in indices])
            max_replay_error = max(max_replay_error, float((replay - old[indices]).abs().max()))
    if max_replay_error > 3e-5:
        raise ValueError('Stochastic rollout joint likelihood disagrees with replay')
    for _ in range(parameters['epochs']):
        epoch = []
        for indices in torch.randperm(len(records), generator=rng).split(parameters['minibatch_transitions']):
            joint, entropy, value = path_likelihood(model, [records[j] for j in indices])
            log_ratio = joint - old[indices]
            ratio = log_ratio.exp()
            clip = parameters['clip']
            actor = -torch.minimum(a[indices] * ratio, a[indices] * ratio.clamp(1 - clip, 1 + clip)).mean()
            critic = ((value - v[indices])/value_scale).square().mean()
            loss = actor + parameters['value_weight'] * critic - parameters['entropy'] * entropy.mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), parameters['gradient_norm'],
                                                   error_if_nonfinite=True)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1. - log_ratio).mean()
                epoch.append((float(actor), float(critic), float(entropy.mean()), float(grad), float(kl),
                              float(((ratio - 1.).abs() > clip).float().mean())))
        metrics.extend(epoch)
        if mean(row[4] for row in epoch) > parameters['target_kl']:
            break
    names = ('actor_loss', 'value_error', 'entropy', 'gradient_norm', 'approx_kl', 'clip_fraction')
    return dict(zip(names, np.asarray(metrics).mean(0).tolist(), strict=True)) | {
        'gradient_steps': len(metrics), 'transitions': len(records),
        'path_decisions': sum(len(t.path) for t in records), 'replay_max_logp_error': max_replay_error,
        'nonzero_reward_fraction': mean(t.reward > 1e-8 for t in records), 'mean_reward_pct': mean(t.reward for t in records),
        'advantage_sd': a_std, 'value_scale': value_scale,
    }


def curriculum(context, episode, rng, instance, route_seed, protocol, backoff):
    options = protocol['curriculum']
    h = rng.choice(context['horizons'])
    if context is protocol['smoke']:
        return (h,), None, None, 0.
    if (episode + 1) % options['full_300_every'] == 0:
        return (1, 10, 60, 300), None, None, 0.
    if (episode + 1) % options['full_60_every'] == 0:
        return (1, 10, 60), None, None, 0.
    if (episode + 1) % options['late_snapshot_every'] != 0:
        return (h,), None, None, 0.
    start = perf_counter()
    optimization_dependencies()
    state = SearchState(BridgeSearch(instance, route_seed, strict_status=True, backoff=backoff),
                        (options['long_context_s'],), started=start)
    worker = AssemblyWorker()
    try:
        worker.start()
        state.advance(worker, until=start + rng.choice(options['residual_start_s']))
        snapshot = state.snapshot()
    finally:
        worker.close()
    return state.cuts, snapshot, rng.choice(options['residual_budget_s']), perf_counter() - start


def save_checkpoint(output, metadata, model, optimizer, python_rng, torch_rng):
    path = output / 'resume.pt'
    temporary = output / 'resume.pending'
    torch.save({'metadata': metadata, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'python_rng': python_rng.getstate(), 'torch_rng': torch_rng.get_state()}, temporary)
    temporary.replace(path)
    return path


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    spec = json.loads(CONFIG.read_text(encoding='utf-8'))
    settings = spec[args.mode]
    parameters = spec['registered']
    gamma = 0. if args.arm == 'myopic' else parameters['gamma']
    generator = torch.Generator().manual_seed(args.seed)
    source = Random(args.seed)
    model = EjectionActorCritic(descriptor_masked=args.arm == 'masked')
    optimizer = torch.optim.AdamW(model.parameters(), lr=parameters['learning_rate'])
    cases = [r for r in read_lines(args.registry) if r['population'] == 'train']
    if not cases:
        raise ValueError('No registered training population')
    protocol = {'settings': settings, 'mode': args.mode, 'arm': args.arm, 'seed': args.seed,
                'gamma': gamma, 'retry_backoff': args.retry_backoff, 'residual_observation_clock': True,
                'config_sha256': sha256(CONFIG.read_bytes()).hexdigest(),
                'registry_sha256': sha256(args.registry.read_bytes()).hexdigest(),
                'warm_start_sha256': sha256(args.warm_start.read_bytes()).hexdigest() if args.warm_start else None}
    iteration = gradient_updates = decisions = 0
    spent = 0.
    if args.resume:
        existing = torch.load(args.output / 'resume.pt', weights_only=True)
        metadata = existing['metadata']
        prior = {'retry_backoff': LEGACY_RETRY_BACKOFF} | metadata['protocol']
        if 'residual_observation_clock' not in prior:
            protocol.pop('residual_observation_clock')
        if prior != protocol:
            raise ValueError('Resume treatment or research protocol differs')
        model.load_state_dict(existing['model'])
        optimizer.load_state_dict(existing['optimizer'])
        source.setstate(existing['python_rng'])
        generator.set_state(existing['torch_rng'])
        iteration, gradient_updates, decisions = (metadata['episodes'], metadata['updates'], metadata['decisions'])
        spent = metadata['worker_s']
        before = metadata['initial_actor_sha256']
    else:
        if args.warm_start is not None:
            model.load_state_dict(torch.load(args.warm_start, weights_only=True)['model'])
        args.output.mkdir(parents=True, exist_ok=False)
        before = model_digest(model, actor=True)
    session = uuid4().hex
    with (args.output / 'training.jsonl').open('a', encoding='utf-8', newline='\n') as stream:
        log(stream, {'event': 'start', 'session': session, 'resume_episode': iteration, 'protocol': protocol,
                     'initial_actor_sha256': before, 'torch': torch.__version__})
        pending = []
        while iteration < settings['episodes'] and spent < settings['worker_hours'] * 3600:
            begin = perf_counter()
            draw = source.choice(cases)
            route_seed = source.randrange(1 << 31)
            instance = generated(NativeDraw(**draw['descriptor']))
            if instance.fingerprint() != draw['fingerprint']:
                raise ValueError('Training instance does not match its registered fingerprint')
            cuts, snapshot, remaining, preparation = curriculum(settings, iteration, source, instance,
                                                                 route_seed, spec, args.retry_backoff)
            result = run_episode(instance, route_seed, cuts, learned_selector(model, generator), collect=True,
                                 snapshot=snapshot, remaining_limit=remaining, retry_backoff=args.retry_backoff,
                                 respect_residual_horizon=protocol.get('residual_observation_clock', False),
                                 observation_clock_only=protocol.get('residual_observation_clock', False))
            elapsed = perf_counter() - begin
            evidence = pack(result.result)
            if snapshot is None:
                check_checkpoints(instance, evidence)
            pending.append(result.trace)
            iteration += 1
            decisions += len(result.trace)
            spent += elapsed
            log(stream, {'event': 'episode', 'session': session, 'episode': iteration,
                         'fingerprint': draw['fingerprint'], 'draw': draw['descriptor'], 'route_seed': route_seed,
                         'context': result.initial_context, 'cuts_s': cuts, 'preparation_worker_s': preparation,
                         'initial_h': result.initial_h, 'objective_h': result.result.objective_h,
                         'return_pct': fsum(t.reward for t in result.trace), 'actions': result.actions,
                         'decision_count': len(result.trace), 'worker_s': elapsed, 'warm_s': result.warm_s,
                         'path_actions': sum(len(t.path) for t in result.trace)})
            terminal = iteration == settings['episodes'] or spent >= settings['worker_hours'] * 3600
            if len(pending) < settings['rollout_episodes'] and not terminal:
                continue
            update_start = perf_counter()
            metrics = ppo(model, optimizer, pending, parameters, gamma=gamma, rng=generator)
            spent += perf_counter() - update_start
            gradient_updates += metrics['gradient_steps']
            pending.clear()
            metadata = {'protocol': protocol, 'episodes': iteration, 'decisions': decisions,
                        'updates': gradient_updates, 'worker_s': spent, 'initial_actor_sha256': before,
                        'actor_sha256': model_digest(model, actor=True)}
            path = save_checkpoint(args.output, metadata, model, optimizer, source, generator)
            log(stream, {'event': 'ppo_update', 'session': session, **metadata, **metrics,
                         'checkpoint_sha256': sha256(path.read_bytes()).hexdigest()})
            print(f'{args.arm} seed={args.seed} episodes={iteration} decisions={decisions} '
                  f'updates={gradient_updates}', flush=True)
    if gradient_updates == 0 or model_digest(model, actor=True) == before:
        raise RuntimeError('The recorded run did not update the actor')


if __name__ == '__main__':
    for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[key] = '1'
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=('smoke', 'pilot'), required=True)
    parser.add_argument('--arm', choices=('full', 'myopic', 'masked'), required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--registry', type=Path, default=ROOT / 'results/hat_rl_v2/registry.jsonl')
    parser.add_argument('--warm-start', type=Path)
    parser.add_argument('--retry-backoff', type=int, default=DEPLOYMENT_RETRY_BACKOFF,
                        choices=(LEGACY_RETRY_BACKOFF, DEPLOYMENT_RETRY_BACKOFF))
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    train(parser.parse_args())
