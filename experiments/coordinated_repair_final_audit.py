"""Resume unresolved unrestricted audits, once per distinct saved allocation."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from experiments.coordinated_repair import BRF, setup
from experiments.coordinated_repair_assignment import separate
from experiments.v4_stage1 import ROOT, new, read, rows, write
from rf_nco.v4_data import restore


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument('--root', type=Path, required=True)
    arg.add_argument('--output', type=Path, required=True)
    args = arg.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    _, _, protocol, foundation = setup()
    options = read(ROOT/'configs/coordinated_repair_final_audit.json')
    registered = {r['id']: r for r in rows(BRF/'validation_registry/instances.jsonl') if not r['locked']}
    initial = {(r['id'], r['mode']): r for f in args.root.glob('audit_[0-9]/audit.jsonl') for r in rows(f)}
    groups = defaultdict(list)
    files = sorted(args.root.glob('assignment_[0-9]/assignment.jsonl'))
    for file in files:
        for row in rows(file):
            if not row['unrestricted']['exact']:
                partial = initial[row['id'], row['mode']]['partial']
                groups[row['id'], tuple(map(tuple, partial))].append(row)
    with new(args.output, 'final.jsonl') as stream:
        for (name, partial), records in groups.items():
            values = [row['unrestricted'] for row in records]
            best = min(values, key=lambda row: row['upper_bound'])
            cuts = {tuple(cut) for value in values for step in value['iterations'] for cut in step['new_cuts']}
            instance = restore(registered[name], protocol, foundation)
            final = separate(instance, partial, max(v['lower_bound'] for v in values), best['upper_bound'],
                             best['witness'], options, prior_cuts=cuts)
            write(stream, dict(id=name, modes=sorted(r['mode'] for r in records), starting_route_conflicts=len(cuts),
                               unrestricted=final))
            stream.flush()


if __name__ == '__main__':
    main()
