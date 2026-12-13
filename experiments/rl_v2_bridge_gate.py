"""Record the wall-compatibility gate and select a mathematically safe retry cadence."""

from argparse import ArgumentParser
import json
from pathlib import Path

from experiments.rl_benchmark import read_lines
from experiments.rl_v2_bridge import CONFIG
from experiments.rl_v2_bridge_analysis import paired, summarize


def gate(root, output):
    spec = json.loads(CONFIG.read_text(encoding='utf-8'))['bridge']
    fixed = json.loads((root / 'bridge-fixed.json').read_text(encoding='utf-8'))
    main = summarize(root / 'bridge-main', spec)
    serial = summarize(root / 'bridge-serial', spec)
    retry = json.loads((root / 'bridge-retry' / 'analysis.json').read_text(encoding='utf-8'))
    last_cut = spec['cuts_s'][-1]
    rows = [*read_lines(root / 'bridge-main' / 'trials.jsonl'), *read_lines(root / 'bridge-retry' / 'trials.jsonl')]
    same = paired(rows, 'A4', 'A0', last_cut, spec['bootstrap_replicates'])
    low, high = same['ci95']
    margin = spec['compatibility_margin_pct']
    errors = [*main['errors'], *serial['errors'], *retry['errors']]
    operational = (not errors and all(row['exact_replay'] for row in fixed['records'])
                   and same['only_treatment'] == same['only_control'] == same['neither'] == 0)
    wall_pass = low is not None and -margin <= low <= high <= margin
    contrast = next(row for row in retry['contrasts']
                    if row['treatment'] == 'A7' and row['control'] == 'A1' and row['cut_s'] == last_cut)
    effort = retry['median_effort']
    keep = (not retry['errors'] and
            contrast['only_control'] == contrast['neither'] == 0 and contrast['ci95'][1] is not None
            and contrast['ci95'][1] >= 0 and
            effort['A7']['unresolved_retries'] <= .5 * effort['A1']['unresolved_retries'])
    selection = {'passed': bool(operational and wall_pass), 'fixed_work_and_coverage': bool(operational),
                 'wall_equivalence': bool(wall_pass), 'margin_pct': margin, 'compatibility': same,
                 'main_wall_equivalence': main['wall_compatibility_equivalence'],
                 'retry_selected': 'A7' if keep else 'A1',
                 'retry_backoff': 2048 if keep else 24, 'retry_contrast': contrast,
                 'retry_effort': effort, 'errors': errors}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(selection, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    gate(args.root, args.output)
