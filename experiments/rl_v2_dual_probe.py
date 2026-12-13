"""Exercise learned dual-conditioned column proposals with a warm assembly process."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from experiments.rl_benchmark import ROOT, check_checkpoints
from rf_nco.data import parse_montoya
from rf_nco.rl_v2.actions import column_action
from rf_nco.rl_v2.features import column_menu
from rf_nco.rl_v2.master_worker import InterventionWorker
from rf_nco.rl_v2.state import BridgeSearch, SearchState


CASES = ('tc0c80s12cf1', 'tc0c160s16cf4', 'tc1c320s24cf2')


def run(weights, output, seed):
    import torch
    from rf_nco.rl_v2.environment import learned_selector
    from rf_nco.rl_v2.policy import EjectionActorCritic

    torch.set_num_threads(1)
    actor = EjectionActorCritic()
    actor.load_state_dict(torch.load(weights, weights_only=True, map_location='cpu')['model'])
    actor.eval()
    decide = learned_selector(actor, torch.Generator().manual_seed(seed), greedy=False)
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        for name in CASES:
            instance = parse_montoya(ROOT / 'dataset/montoya-et-al-2017' / (name + '.xml'))
            start = perf_counter()
            state = SearchState(BridgeSearch(instance, seed, strict_status=True, backoff=24), (12.,), started=start)
            worker = InterventionWorker()
            path = []
            try:
                worker.start()
                state.advance(worker, until=start + 5.)
                warm_elapsed = perf_counter() - start
                before = state.value

                def choose(order, proposals):
                    menu = column_menu(state, {}, order, proposals)
                    decision = decide(menu, {})
                    index = menu.targets[decision.action[1]]
                    path.append({'from': order, 'to': proposals[index].order if index is not None else None,
                                 'selected_dual_lb_h': proposals[index].reduced_lower_h if index is not None else None,
                                 'proposal_count': len(proposals), 'joint_logp': decision.logp})
                    return index

                action_start = perf_counter()
                observation = column_action(state, action_start + 2., worker, choose)
                action_s = perf_counter() - action_start
            finally:
                worker.close()
            elapsed = perf_counter() - start
            if not state.best:
                raise ValueError('Dual smoke failed to obtain a complete initial cover')
            checkpoint = {'status': 'FEASIBLE', 'objective_h': state.value, 'cut_s': 12.,
                          'time_to_best_s': state.history[-1][0],
                          'schedules': [[(s.node, s.charge_kwh) for s in r.stops] for r in state.best]}
            check_checkpoints(instance, {'checkpoints': [checkpoint]})
            evidence = {'id': name, 'fingerprint': instance.fingerprint(), 'seed': seed,
                        'checkpoint_sha256': sha256(weights.read_bytes()).hexdigest(),
                        'mode': 'forced dual diagnostic', 'warm_s': warm_elapsed, 'action_s': action_s,
                        'worker_s': elapsed, 'before_h': before, 'action': observation,
                        'path': path, 'best': checkpoint}
            stream.write(json.dumps(evidence, allow_nan=False, separators=(',', ':')) + '\n')
            stream.flush()
            print(name, observation, 'pointer decisions', len(path), flush=True)


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    args = parser.parse_args()
    run(args.weights, args.output, args.seed)
