"""Compare original e2d969d and explicit state on equal deterministic trial work."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import pickle
import subprocess
import sys
from time import perf_counter
from unittest.mock import patch

from experiments.rl_benchmark import BASELINE_PATH, ROOT
from rf_nco.data import parse_montoya
from rf_nco.rl_v2.state import BridgeSearch, SearchState


def read_search(search, objectives):
    from hashlib import sha256
    import json
    import pickle

    cover = [(r.order, r.cost, [(s.node, s.charge_kwh) for s in r.stops])
             for r in search.pool.columns.values()]
    return {'validated_objectives_h': objectives, 'pool_columns': len(cover),
            'pool_sha256': sha256(json.dumps(cover, separators=(',', ':')).encode()).hexdigest(),
            'rng_sha256': sha256(pickle.dumps(search.random.getstate())).hexdigest(),
            'counts': dict(search.counts), 'pricing': search.p.statistics()}


DRIVER = '''
import json, pickle, sys
from time import perf_counter
from unittest.mock import patch
import rf_nco.montoya_search as pinned

instance, seed = pickle.load(sys.stdin.buffer)
engine = pinned.MontoyaSearch(instance, seed)
future = perf_counter() + 300.
objectives = []
validate = pinned.validate_solution
def check(*args):
    verified = validate(*args)
    objectives.append(verified.literature_h)
    return verified
sentinel = RuntimeError('three fixed trials')
with patch.object(engine, 'ruin', side_effect=sentinel), patch.object(pinned, 'perf_counter', return_value=future), patch.object(pinned, 'validate_solution', side_effect=check):
    try:
        engine._solve((10.,), future, None, None)
    except RuntimeError as error:
        if error is not sentinel:
            raise
print(json.dumps(read_search(engine, objectives), allow_nan=False))
'''


def current(instance, seed):
    future = perf_counter() + 300.
    state = SearchState(BridgeSearch(instance, seed), (10.,), started=future)
    with (
        patch('rf_nco.montoya_search.perf_counter', return_value=future),
        patch('rf_nco.rl_v2.state.perf_counter', return_value=future),
    ):
        state.advance(None, trials=3)
    return read_search(state.search, [cost for _, cost in state.history])


def run(output, pin):
    import inspect

    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=pin, text=True).strip()
    if revision != 'e2d969d8b0541c24d27f3c2660b8c6e0ac084b9f' or subprocess.check_output(
        ['git', 'status', '--porcelain', '--untracked-files=no'], cwd=pin
    ):
        raise ValueError('Unexpected fixed-work B0 reference')
    seed = 45091
    records = []
    for name in ('tc0c10s3cf1', 'tc0c20s3cf2', 'tc0c40s8cf4'):
        instance = parse_montoya(ROOT / 'dataset/montoya-et-al-2017' / (name + '.xml'))
        original = json.loads(subprocess.check_output(
            [sys.executable, '-c', inspect.getsource(read_search) + DRIVER],
            input=pickle.dumps((instance, seed)), cwd=pin, timeout=45.,
        ))
        new = current(instance, seed)
        same = {key: original[key] == new[key] for key in original if key != 'pricing'}
        same['common_pricing_counters'] = all(original['pricing'][k] == new['pricing'].get(k)
                                               for k in original['pricing'])
        records.append({'id': name, 'fingerprint': instance.fingerprint(), 'seed': seed,
                        'fixed_trials': 3, 'exact_replay': all(same.values()),
                        'matches': same, 'pinned': original, 'bridge': new})
    with output.open('x', encoding='utf-8') as stream:
        json.dump({'baseline': revision, 'records': records}, stream, indent=2, allow_nan=False)
        stream.write('\n')
    if not all(row['exact_replay'] for row in records):
        raise ValueError('Pinned original and state replay differ')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=BASELINE_PATH)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.baseline)
