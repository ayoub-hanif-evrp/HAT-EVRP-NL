"""Counterfactual pretraining and hierarchical PPO for closure-aware routing."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from math import cos, fsum, pi, sin
import json
import os
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np
import torch

from experiments.rl_v2_closure_study import CONFIG, checked_cover, source_snapshot
from experiments.rl_v2_replay_analysis import paired_interval
from experiments.rl_v2_train import CONFIG as PPO_CONFIG, model_digest, path_likelihood, ppo, save_checkpoint
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node
from rf_nco.rl_env import NativeDraw, generated
from rf_nco.rl_v2.closure import segment_action
from rf_nco.rl_v2.environment import Decision, Transition, learned_selector, run_episode
from rf_nco.rl_v2.features import Menu, OPERATORS, macro_menu, pointer_menu
from rf_nco.rl_v2.policy import EjectionActorCritic
from rf_nco.rl_v2.pricing import DEPLOYMENT_RETRY_BACKOFF
from rf_nco.rl_v2.state import BridgeSearch, SearchState


CHAIN, POINTER = (OPERATORS.index(name) for name in ('chain', 'inside_chain'))


def trap(seed, family):
    rng = Random(seed)
    counts = ((2,2,2), (3,3,3,3), (2,3,4))[family]
    shift = rng.uniform(0., 2*pi)
    centers = []
    for j in range(len(counts)):
        angle = shift+2*pi*j/len(counts)
        radius = rng.uniform(8.5, 10.5)
        centers.append((radius*cos(angle), radius*sin(angle)*(.62 if family == 1 else 1.)))
    nodes = [Node(Kind.DEPOT, 0., 0.)]
    clusters = []
    for (x,y), count in zip(centers, counts, strict=True):
        clusters.append(tuple(range(len(nodes), len(nodes)+count)))
        spread = (0.55, 1.0, 1.3)[family]
        for _ in range(count):
            nodes.append(Node(Kind.CUSTOMER, x+rng.uniform(-spread,spread), y+rng.uniform(-spread,spread),
                              service_h=rng.uniform(1.2, 1.55)))
    battery = rng.uniform(19.6,22.6)
    for j, (x,y) in enumerate((*centers, (.3,.21))):
        # Each family differs in geometry, demand for exchanges, and charging
        # curves. Station access is shared across every action.
        offset = .8 if family == 1 and j%2 else .25
        charge = Curve((0., .42*battery, battery),
                       (0., rng.uniform(.10,.19), rng.uniform(.58,.95)))
        nodes.append(Node(Kind.STATION, x+offset, y-.3, curve=charge))
    inst = Instance.from_points(str(seed), tuple(nodes), physics=Euclidean(40., 1.),
                                battery_kwh=battery, payload_kg=1., horizon_h=8.5,
                                vehicle_cost_h=0., mode='montoya')
    cut = 2 if family == 1 else 1
    orders = [cluster[:-cut]+clusters[(j+1)%len(clusters)][-cut:]
              for j, cluster in enumerate(clusters)]
    rng.shuffle(orders)
    state = SearchState(BridgeSearch(inst, seed, strict_status=True,
                                     backoff=DEPLOYMENT_RETRY_BACKOFF), (4.,))
    state.search.initialize()
    state.ready = True
    state.current = tuple(state.search.p.price(order, state.end, recover=True) for order in orders)
    if any(r is None for r in state.current) or not state.save(state.current, state.end):
        raise ValueError('Crossed seed routes could not be independently validated')
    return state


def chain_menu(state):
    m = macro_menu(state, {}, allow_dual=False, closure_search=True)
    k = np.flatnonzero(m.operators == CHAIN)
    return Menu(m.rows[k], m.edges[np.ix_(k,k)], m.context, m.operators[k], m.efforts[k],
                tuple(m.targets[j] for j in k))


def fixture_path(state, seed, actor=None, prescribed=None, *, deadline=None):
    start = perf_counter()
    macro = chain_menu(state)
    if not macro.targets:
        raise ValueError('Empty closure menu')
    if actor is None:
        choice = Decision((CHAIN, prescribed[0], prescribed[1]))
    else:
        selector = learned_selector(actor, torch.Generator().manual_seed(seed))
        choice = selector(macro, {})
    path = [(macro, choice)]
    before = state.value
    _, root, effort = choice.action

    def choose(draft, proposals):
        menu = pointer_menu(state, {}, draft, proposals)
        if actor is None:
            j = min(range(len(proposals)), key=lambda i: (
                proposals[i].source_close_h if proposals[i].source_close_known else proposals[i].joint_h+.15,
                proposals[i].travel_delta_h))
            picked = Decision((POINTER, j, 0))
        else:
            picked = selector(menu, {})
        path.append((menu, picked))
        return menu.targets[picked.action[1]]

    end = min(start+.30,deadline) if deadline is not None else start+.30
    result = segment_action(state, macro.targets[root], (2,3,4)[effort], end, choose=choose)
    reward = 100*(before-state.value)/before
    trace = (Transition(tuple(path), fsum(p.logp for _,p in path), choice.value, reward,
                        perf_counter()-start),)
    return trace, {'saving_pct': reward, 'root': macro.targets[root], 'effort': effort, **result}


def imitate(model, optimizer, teacher, rng):
    losses = []
    for _ in range(5):
        for k in torch.randperm(len(teacher), generator=rng).split(32):
            logp, _, _ = path_likelihood(model, [teacher[j] for j in k])
            objective = -logp.mean()
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), .5, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(objective.detach()))
    return {'initial_loss': losses[0], 'final_loss': losses[-1], 'labels': len(teacher)}


def comparisons(test):
    rows = defaultdict(dict)
    for row in test:
        if 'saving_pct' in row:
            rows[row['seed']][row['arm']] = row['saving_pct']
    result = {}
    for a,b in (('normalized','unscaled'), ('normalized','warm'), ('normalized','analytic')):
        result[a+' vs '+b] = paired_interval({str(seed): [values[a]-values[b]]
                                              for seed, values in rows.items() if a in values and b in values})
    return result


def train(output, *, fixture_only=False):
    torch.set_num_threads(1)
    spec = json.loads(CONFIG.read_text(encoding='utf-8'))
    parameters = json.loads(PPO_CONFIG.read_text(encoding='utf-8'))['registered']
    torch.manual_seed(spec['ppo_seed'])
    source = Random(spec['ppo_seed'])
    rng = torch.Generator().manual_seed(spec['ppo_seed'])
    actor = EjectionActorCritic()
    optimizer = torch.optim.AdamW(actor.parameters(), lr=parameters['learning_rate'])
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    labels, audits = [], []
    # Counterfactual pretraining uses actual verified return after alternative
    # root/effort choices on the same state. Neither alternative alters source.
    for n in range(spec['curriculum_episodes']):
        seed, family = spec['curriculum_namespace']+n, n%3
        try:
            state = trap(seed, family)
            snapshot = state.snapshot()
            size = len(chain_menu(state).targets)
            candidates = ((0,2), (min(size-1,n%size),1), (min(size-1,1),0))
            outcomes = [fixture_path(SearchState.restore(snapshot), seed, prescribed=action)
                        for action in candidates]
            trace, best = max(outcomes, key=lambda item: item[1]['saving_pct'])
            if best['saving_pct'] > 0.:
                labels.extend(trace)
            audits.append({'seed':seed, 'family':family, 'baseline_h':state.value,
                           'alternatives':[row for _,row in outcomes], 'chosen':best})
        except Exception as exc:
            audits.append({'seed':seed, 'family':family, 'error':repr(exc)})
    if not labels:
        raise ValueError('No verified positive counterfactual training paths')
    supervised = imitate(actor, optimizer, labels, rng)
    warm = EjectionActorCritic()
    warm.load_state_dict(actor.state_dict())
    unscaled = EjectionActorCritic()
    unscaled.load_state_dict(actor.state_dict())
    (output/'counterfactual.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in audits), encoding='utf-8')
    fit = {}
    for arm, model in [('normalized', actor), ('unscaled', unscaled)]:
        opt = torch.optim.AdamW(model.parameters(), lr=parameters['learning_rate'])
        options = dict(parameters, normalize_value=arm=='normalized')
        batch, fit[arm] = [], []
        for n, row in enumerate(audits):
            if 'error' in row:
                continue
            trace, result = fixture_path(trap(row['seed'], row['family']), row['seed']+731, model)
            batch.append(trace)
            if len(batch) >= spec['rollout_episodes'] or n+1 == len(audits):
                fit[arm].append(ppo(model, opt, batch, options, gamma=1., rng=rng))
                batch.clear()
        if batch:
            fit[arm].append(ppo(model, opt, batch, options, gamma=1., rng=rng))
    tests = []
    for n in range(spec['curriculum_test_episodes']):
        seed, family = spec['curriculum_test_namespace']+n, n%3
        for arm, model in [('normalized',actor), ('unscaled',unscaled), ('warm',warm), ('analytic',None)]:
            try:
                _, row = fixture_path(trap(seed,family), seed+731, model,
                                      prescribed=(0,2) if model is None else None)
                tests.append({'seed':seed, 'family':family,'arm':arm, **row})
            except Exception as exc:
                tests.append({'seed':seed, 'family':family,'arm':arm,'error':repr(exc)})
    (output/'fixture-holdout.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in tests),encoding='utf-8')
    pre = {'counterfactual_pretraining':supervised, 'fixture_learning':fit,
           'fixture_holdout':comparisons(tests), 'worker_s':perf_counter()-start}
    (output/'fixture-analysis.json').write_text(json.dumps(pre,indent=2)+'\n',encoding='utf-8')
    if fixture_only:
        return actor
    print('Fixture learning complete; creating mature training snapshots',flush=True)
    # Keep the learned actor; reset the critic whose fixture returns were
    # much larger than mature-incumbent gains.
    for layer in actor.value:
        if isinstance(layer, torch.nn.Linear):
            layer.reset_parameters()
    opt = torch.optim.AdamW(actor.parameters(), lr=parameters['learning_rate'])
    snapshots = []
    for n in range(spec['training_snapshot_count']):
        seed = spec['training_namespace']+n
        draw = NativeDraw(seed, spec['train_size'][n%3], ('ordinary','intensive','no_charge')[(n//3)%3],
                          ('uniform','clustered','mixed','corridor')[n//3%4], bool(n%2))
        instance = generated(draw)
        age = spec['mature_training_ages_s'][n%2]
        snapshot = source_snapshot(instance, seed, age)
        snapshots.append((instance, seed, snapshot))
        print(f'Prepared {n+1} of {spec["training_snapshot_count"]} training snapshots',flush=True)
    updates, batch = [], []
    with (output/'hierarchical.jsonl').open('x',encoding='utf-8') as stream:
        for n in range(spec['training_episodes']):
            if perf_counter()-start > spec['worker_budget_s']:
                break
            instance, seed, snapshot = snapshots[n%len(snapshots)]
            deadline = spec['training_snapshot_seconds']
            solved = run_episode(instance, seed, snapshot.cuts, learned_selector(actor, rng), collect=True,
                                 snapshot=snapshot, remaining_limit=deadline, retry_backoff=spec['retry_backoff'],
                                 closure_search=True, expose_choices=True)
            checked = checked_cover(instance, solved.result.routes, solved.result.objective_h,
                                    max(0.,solved.result.history[-1][0]-snapshot.elapsed), deadline)
            if solved.trace:
                batch.append(solved.trace)
            before_cost = snapshot.value
            row = {'episode':n+1, 'fingerprint':instance.fingerprint(), 'seed':seed,
                   'verified':checked,'initial_h':before_cost,'actions':solved.actions,
                   'worker_s':solved.total_worker_s,
                   'saving_pct':100*(before_cost-solved.result.objective_h)/before_cost}
            stream.write(json.dumps(row,allow_nan=False)+'\n')
            stream.flush()
            if len(batch) >= spec['rollout_episodes']:
                updates.append(ppo(actor,opt,batch,dict(parameters,normalize_value=True),gamma=1.,rng=rng))
                batch.clear()
                print(f'Completed {n+1} hierarchical training episodes',flush=True)
    if batch:
        updates.append(ppo(actor,opt,batch,dict(parameters,normalize_value=True),gamma=1.,rng=rng))
    if not updates:
        raise RuntimeError('The hierarchical policy received no optimizer updates')
    training = {'protocol':{'arm':'full','closure_search':True,'retry_backoff':spec['retry_backoff']},
                'fixture_study_sha256':sha256(CONFIG.read_bytes()).hexdigest(),
                'actor_sha256':model_digest(actor,actor=True), 'worker_s':perf_counter()-start,
                'updates':updates}
    path = save_checkpoint(output,training,actor,opt,source,rng)
    training['checkpoint_sha256'] = sha256(path.read_bytes()).hexdigest()
    (output/'analysis.json').write_text(json.dumps(training,indent=2)+'\n',encoding='utf-8')


if __name__ == '__main__':
    for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    train(parser.parse_args().output)
