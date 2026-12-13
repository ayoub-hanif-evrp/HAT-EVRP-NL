"""Fixed-order calibration of retry work, using archived native development orders."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

from experiments.rl_benchmark import ROOT, read_lines
from experiments.rl_v2_registry import BRIDGE
from rf_nco.data import parse_montoya
from rf_nco.rl_v2.pricing import BridgePricing
from rf_nco.validate import TIME_TOL_H


def run(output):
    primary = json.loads(BRIDGE.read_text(encoding='utf-8'))['bridge']
    kernel = ROOT / 'results/montoya_final/kernel_audit.jsonl'
    evidence = ROOT / 'results/montoya_search/pricing_audit.jsonl'
    archived = {(r['id'], tuple(r['order'])): r for r in read_lines(evidence)}
    candidates = defaultdict(list)
    recorded = Counter()
    for prior in read_lines(kernel):
        case, order = prior['id'], tuple(prior['order'])
        if case in primary['development']:
            candidates[case].append(order)
            physical = archived[case, order]['continuous_status']
            recorded[prior['status'] + ':' + physical] += 1
    treatments = {'legacy': (False, 0), 'short_retry': (True, 24), 'deferred_retry': (True, 2048)}
    rows = []
    for case, orders in sorted(candidates.items()):
        instance = parse_montoya(ROOT / 'dataset/montoya-et-al-2017' / (case + '.xml'))
        references = {}
        for arm, (strict, backoff) in treatments.items():
            p = BridgePricing(instance, strict_status=strict, backoff=backoff)
            start = perf_counter()
            covers = 0
            for repetition in range(8):
                shift = (repetition * 3) % len(orders)
                for order in (*orders[shift:], *orders[:shift]):
                    price = p.price(order, perf_counter() + .35)
                    if price is not None:
                        covers += 1
                        cost = references.setdefault(order, price.cost)
                        if abs(cost - price.cost) > TIME_TOL_H:
                            raise ValueError('A retry status treatment changed a known feasible cost')
            rows.append({'id': case, 'arm': arm, 'strict': strict, 'backoff_requests': backoff,
                         'orders': len(orders), 'requests': len(orders) * 8,
                         'feasible_requests': covers, 'wall_s': perf_counter() - start,
                         'pricing': p.statistics()})
    output_data = {'archived_status_cross_tab': dict(recorded),
                   'archived_source_sha256': {f.name: sha256(f.read_bytes()).hexdigest() for f in (kernel, evidence)},
                   'rows': rows, 'interpretation': 'Fixed-order kernel work only. Objective and throughput effects '
                   'in full routing search require a matched wall-budget comparison.'}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(output_data, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    run(parser.parse_args().output)
