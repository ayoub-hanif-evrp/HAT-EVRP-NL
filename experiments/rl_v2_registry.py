"""Build independent development and sealed fresh evaluation case fingerprints."""

from argparse import ArgumentParser
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path

from experiments.rl_benchmark import ROOT, read_lines
from rf_nco.rl_env import NativeDraw, generated


BRIDGE = ROOT / 'configs/hat_rl_v2.json'
REPLAY = ROOT / 'configs/hat_rl_v2_replay.json'


def draws(population, count, namespaces):
    sizes = (40, 80, 160, 320, 80, 160, 320) if population == 'train' else (80, 160, 320)
    profiles = ('ordinary', 'intensive', 'no_charge')
    geometries = ('uniform', 'clustered', 'mixed')
    for number in range(count):
        block, at = divmod(number, len(sizes))
        profile = profiles[(block + at) % len(profiles)]
        shift = population == 'evaluation' and block % 2 == 1
        geometry = 'corridor' if shift and (block + at) % 3 != 0 else geometries[(block // 3 + at) % 3]
        yield NativeDraw(namespaces[population] + number, sizes[at], profile, geometry, shift)


def freeze(output):
    spec = json.loads(BRIDGE.read_text(encoding='utf-8'))
    replay = json.loads(REPLAY.read_text(encoding='utf-8'))
    populations = {'train': replay['train_labels']['draws'], 'replay_development': replay['development']['draws'],
                   'replay_recheck': replay['recheck']['draws'], 'evaluation': replay['locked_draws']}
    prior = read_lines(ROOT / 'results/hat_rl/seed_registry.jsonl')
    seen_seeds = {r['seed'] for r in prior}
    native = read_lines(ROOT / 'results/montoya_search/registry.jsonl')
    existing = {r['fingerprint'] for r in native}
    # Recompute previous generated test physics, including held-out curve transforms.
    for row in prior:
        if row['split'] == 'test':
            old = NativeDraw(**{k: v for k, v in row.items() if k != 'split'})
            existing.add(generated(old).fingerprint())
    need = []
    for group, count in populations.items():
        for draw in draws(group, count, spec['draw_namespaces']):
            fingerprint = generated(draw).fingerprint()
            if draw.seed in seen_seeds or fingerprint in existing:
                raise ValueError('V2 seed or physical fingerprint collides with existing data')
            seen_seeds.add(draw.seed)
            existing.add(fingerprint)
            need.append({'population': group, 'fingerprint': fingerprint, 'descriptor': asdict(draw)})
    output.mkdir(parents=True, exist_ok=True)
    payload = ''.join(json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n' for row in need).encode()
    with (output / 'registry.jsonl').open('xb') as stream:
        stream.write(payload)
    record = {'counts': populations, 'registry_sha256': sha256(payload).hexdigest(),
              'bridge_protocol_sha256': sha256(BRIDGE.read_bytes()).hexdigest(),
              'replay_protocol_sha256': sha256(REPLAY.read_bytes()).hexdigest(),
              'locked': 'Evaluation descriptors only. No objective or solver outcome generated.'}
    (output / 'registry_receipt.json').write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    freeze(parser.parse_args().output)
