"""Train and test the existing sequence policy on deferred nonlinear chain repair."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import json
from math import fsum
from pathlib import Path
from random import Random
from time import perf_counter

import torch

from experiments.rl_benchmark import ROOT
from experiments.rl_v2_chain_enumeration import fixture
from experiments.rl_v2_replay_analysis import paired_interval
from experiments.rl_v2_train import CONFIG as PPO_CONFIG, model_digest, ppo, save_checkpoint
from rf_nco.instance import Curve, Instance, Kind, Node
from rf_nco.rl_v2.actions import analytical_chain, chain_action
from rf_nco.rl_v2.environment import Decision, Transition, learned_selector
from rf_nco.rl_v2.features import OPERATORS, pointer_menu
from rf_nco.rl_v2.policy import EjectionActorCritic
from rf_nco.rl_v2.state import BridgeSearch, SearchState


CONFIG = ROOT / 'configs/hat_rl_v2_chain_learning_probe.json'


def episode(seed, limit, model=None, treatment='actor', *, greedy_decode=False, record_teacher=False):
    rng = Random(seed)
    base = fixture()
    centers = [(n.x_km, n.y_km) for n in base.nodes[1:]]
    shuffled = list(range(6))
    rng.shuffle(shuffled)
    source = {old+1: new+1 for new, old in enumerate(shuffled)}
    customers = [Node(Kind.CUSTOMER, centers[old][0]+rng.uniform(-.2, .2),
                      centers[old][1]+rng.uniform(-.2, .2), service_h=rng.uniform(2.58, 2.64))
                 for old in shuffled]
    stations = [Node(Kind.STATION, x+rng.uniform(-.1, .1), y+rng.uniform(-.1, .1),
                     curve=Curve((0, 10, 19), (0, rng.uniform(.13, .18), rng.uniform(.62, .78))))
                for x, y in centers[6:]]
    inst = Instance.from_points(str(seed), (base.nodes[0], *customers, *stations), physics=base.euclidean,
                                battery_kwh=19., payload_kg=1., horizon_h=7.6,
                                vehicle_cost_h=0., mode='montoya')
    search = BridgeSearch(inst, seed, strict_status=True)
    state = SearchState(search, (5.,))
    search.initialize()
    state.ready = True
    orders = [tuple(source[j] for j in pair) for pair in ((1, 3), (4, 5), (6, 2))]
    rng.shuffle(orders)
    state.current = tuple(search.p.price(order, state.end, recover=True) for order in orders)
    if any(route is None for route in state.current):
        raise RuntimeError('Registered fixture does not have a verified crossed starting cover')
    state.save(state.current, state.end)
    before = state.value
    root = (0, rng.choice(orders[0]))
    path = []
    if model is not None:
        select = learned_selector(model, torch.Generator().manual_seed(seed + 7919), greedy=greedy_decode)

    def choose(draft, candidates):
        if treatment == 'random':
            return rng.choice((*range(len(candidates)), None))
        if treatment == 'greedy':
            choice = analytical_chain(draft, candidates)
            if record_teacher:
                path.append((pointer_menu(state, {}, draft, candidates),
                             Decision((OPERATORS.index('inside_chain'), choice, 0))))
            return choice
        menu = pointer_menu(state, {}, draft, candidates)
        picked = select(menu, {})
        path.append((menu, picked))
        return menu.targets[picked.action[1]]

    start = perf_counter()
    action = chain_action(state, root, 4, start+limit, choose)
    elapsed = perf_counter()-start
    saving = 100*(before-state.value)/before
    transition = (Transition(tuple(path), fsum(choice.logp for _, choice in path),
                             path[0][1].value, saving, elapsed),) if path else ()
    row = {'seed': seed, 'fingerprint': inst.fingerprint(), 'treatment': treatment, 'before_h': before,
           'after_h': state.value, 'saving_pct': saving, 'elapsed_s': elapsed, 'path_decisions': len(path),
           'action': action}
    return transition, row


def execute(output):
    torch.set_num_threads(1)
    spec = json.loads(CONFIG.read_text(encoding='utf-8'))
    options = json.loads(PPO_CONFIG.read_text(encoding='utf-8'))['registered']
    seed = spec['policy_seed']
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    actor = EjectionActorCritic()
    initial = EjectionActorCritic()
    initial.load_state_dict(actor.state_dict())
    optim = torch.optim.AdamW(actor.parameters(), lr=options['learning_rate'])
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    updates = []
    fit_rows = []
    pending = []
    for j in range(spec['training_episodes']):
        trace, row = episode(spec['train_seed_start']+j, spec['chain_budget_s'], actor)
        fit_rows.append(row)
        if trace:
            pending.append(trace)
        if (j+1) % spec['per_update'] == 0 and pending:
            updates.append(ppo(actor, optim, pending, options, gamma=1., rng=rng))
            pending.clear()
    checkpoint = save_checkpoint(output, {'probe': True, 'episodes': len(fit_rows)}, actor, optim, Random(seed), rng)
    tests = []
    effects = defaultdict(dict)
    for j in range(spec['held_out_episodes']):
        heldout = spec['evaluation_seed_start']+j
        for label, model in [('random', None), ('greedy', None), ('initial', initial), ('trained', actor)]:
            _, row = episode(heldout, spec['chain_budget_s'], model, 'actor' if model is not None else label)
            tests.append(row | {'treatment': label})
            effects[heldout][label] = row['saving_pct']
    comparisons = {control: paired_interval({k: [row['trained']-row[control]] for k, row in effects.items()})
                   for control in ('initial', 'greedy', 'random')}
    for file, rows in [('training.jsonl', fit_rows), ('heldout.jsonl', tests)]:
        (output/file).write_text(''.join(json.dumps(row, allow_nan=False)+'\n' for row in rows), encoding='utf-8')
    result = {'protocol_sha256': sha256(CONFIG.read_bytes()).hexdigest(), 'training_episodes': len(fit_rows),
              'heldout_episodes': len(effects), 'training_updates': updates, 'heldout_saving_differences': comparisons,
              'actor_before': model_digest(initial, actor=True), 'actor_after': model_digest(actor, actor=True),
              'checkpoint_sha256': sha256(checkpoint.read_bytes()).hexdigest(), 'worker_s': perf_counter()-start}
    (output/'analysis.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    execute(parser.parse_args().output)
