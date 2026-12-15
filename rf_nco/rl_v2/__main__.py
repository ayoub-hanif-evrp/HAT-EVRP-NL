"""Solve an original Montoya XML instance with a trained V2 PPO checkpoint."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('instance', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--sha256')
    parser.add_argument('--seconds', type=float, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--decoder', choices=('sampled','greedy','beam'), default='greedy')
    parser.add_argument('--screened-closure', action='store_true')
    args = parser.parse_args()
    if args.seconds <= .05:
        parser.error('Provide a positive search budget greater than the return margin')
    for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    import torch
    from rf_nco.data import parse_montoya
    from rf_nco.rl_v2.environment import learned_selector, run_episode
    from rf_nco.rl_v2.policy import EjectionActorCritic
    from rf_nco.rl_v2.pricing import LEGACY_RETRY_BACKOFF

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    digest = sha256(args.weights.read_bytes()).hexdigest()
    if args.sha256 and digest != args.sha256:
        parser.error('Checkpoint SHA-256 differs from the supplied value')
    checkpoint = torch.load(args.weights, weights_only=True, map_location='cpu')
    protocol = checkpoint.get('metadata', {}).get('protocol', {})
    arm = protocol.get('arm')
    closure_search = protocol.get('closure_search', False)
    if (args.decoder == 'beam' or args.screened_closure) and not closure_search:
        parser.error('Beam decoding and screened proposals require a closure-aware checkpoint')
    actor = EjectionActorCritic(descriptor_masked=arm == 'masked')
    actor.load_state_dict(checkpoint['model'])
    actor.eval()
    policy = learned_selector(actor, torch.Generator().manual_seed(args.seed + 197567),
                              greedy=args.decoder != 'sampled')
    instance = parse_montoya(args.instance)
    record = run_episode(instance, args.seed, (args.seconds,), policy,
                         retry_backoff=protocol.get('retry_backoff', LEGACY_RETRY_BACKOFF),
                         closure_search=closure_search, screened_closure=args.screened_closure,
                         chain_decoder='neural-beam' if args.decoder == 'beam' else 'sequence',
                         respect_residual_horizon=protocol.get('residual_observation_clock', args.screened_closure),
                         observation_clock_only=protocol.get('residual_observation_clock', False))
    r = record.result
    print(json.dumps({'instance': instance.name, 'instance_fingerprint': instance.fingerprint(),
                      'weights_hash': digest, 'arm': arm, 'decoder': args.decoder,
                      'screened_closure': args.screened_closure, 'objective_h': r.objective_h,
                      'wall_s': r.wall_s, 'time_to_best_s': r.history[-1][0] if r.history else None,
                      'schedules': [[(stop.node, stop.charge_kwh) for stop in route.stops] for route in r.routes],
                      'steps': record.actions, 'effort': r.effort}, allow_nan=False))


if __name__ == '__main__':
    main()
