"""Register all native Montoya benchmark inputs and pinned references."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
from pathlib import Path

from rf_nco.data import official_files, parse_montoya


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / 'configs/montoya_search.json'
DATA = ROOT / 'dataset/montoya-et-al-2017'


def protocol():
    return json.loads(CONFIG.read_text(encoding='utf-8'))


def read_csv(name):
    with (ROOT / 'data/source' / name).open(encoding='utf-8', newline='') as stream:
        return {row['instance_id']: row for row in csv.DictReader(stream)}


def register(output):
    settings = protocol()
    known = read_csv('montoya_reference_snapshot.csv')
    nafstad = read_csv('montoya_nafstad_2025.csv')
    records = []
    for path in official_files(DATA):
        instance = parse_montoya(path)
        key = path.stem
        candidate = known[key]
        sources = {name: float(candidate[name+'_h']) for name in ('froger_ils', 'froger_historical_bks', 'wang_author_ils_sp')
                   if candidate[name+'_h'] not in ('', 'NA')}
        exact = nafstad.get(key)
        dual = None
        closed = False
        if exact:
            sources['nafstad_primal'] = float(exact['primal_h'])
            dual = float(exact['dual_h'])
            closed = dual == sources['nafstad_primal'] and float(exact['reported_gap_pct']) == 0
        records.append(dict(id=key, size=len(instance.customers), stations=len(instance.stations),
                            family=key[:3], fingerprint=instance.fingerprint(),
                            input_sha256=sha256(path.read_bytes()).hexdigest(), references_h=sources,
                            pinned_upper_h=min(sources.values()), published_dual_h=dual,
                            published_closed_at_precision=closed))
    sizes = Counter(row['size'] for row in records)
    if sizes != {size: 20 for size in settings['sizes']} or set(known) != {row['id'] for row in records}:
        raise ValueError('Expected all 120 original Montoya instances and matching literature IDs')
    split = settings['split']
    for size in settings['sizes']:
        strata = defaultdict(list)
        for row in records:
            if row['size'] == size:
                strata[row['family']].append(row)
        def split_key(row):
            return sha256((split['salt'] + row['id']).encode()).digest()
        groups = [sorted(group, key=split_key) for group in strata.values()]
        selected = sorted((group[0] for group in groups), key=split_key)
        other = sorted((row for group in groups for row in group[1:]), key=split_key)
        dev = {row['id'] for row in (selected+other)[:split['development_per_size']]}
        for row in records:
            if row['size'] == size:
                row['split'] = 'development' if row['id'] in dev else 'evaluation'
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        for row in records:
            stream.write(json.dumps(row, separators=(',', ':'))+'\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    register(parser.parse_args().output)
