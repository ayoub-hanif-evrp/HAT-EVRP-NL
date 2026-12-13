"""Build the final research tables from completed, frozen campaign outputs."""

from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
from time import sleep

from experiments.rl_benchmark import CONFIG, read_lines
from rf_nco.validate import TIME_TOL_H


def optional(value, pattern='.3f'):
    return '—' if value is None or value=='' else format(float(value),pattern)


def evidence(contrasts,control):
    row = next((item for item in contrasts if item['control']==control),None)
    return bool(row and row['ci95_low'] is not None and row['ci95_low']>0 and row.get('holm_p',1.)<=.05
                and row['only_r']>=row['only_control'])


def summary(path):
    with path.open(newline='',encoding='utf-8') as file:
        return list(csv.DictReader(file))


def final_report(root,output):
    spec = json.loads(CONFIG.read_bytes())
    frozen = json.loads((root/'frozen.json').read_bytes())
    raw = {kind:read_lines(root/f'{kind}.jsonl') for kind in ('native','fresh','serial-timing')}
    expected = {'native':1260,'fresh':2160,'serial-timing':60}
    for kind,records in raw.items():
        if len(records)!=expected[kind] or len({(r['id'],r['seed'],r['arm']) for r in records})!=expected[kind]:
            raise ValueError(f'Registered {kind} matrix is incomplete or duplicates trajectories')
        for r in records:
            for check in r.get('checkpoints',()):
                if check['objective_h'] is not None and (abs(check['objective_h']-check['wh_objective_h'])>TIME_TOL_H
                                                         or check['time_to_best_s']>=check['cut_s']):
                    raise ValueError('A returned schedule disagrees with its independent replay or cutoff')
    report = ['# HAT-RL final research results','',f"Frozen classical control `e2d969d`. Shared analytical control `{frozen['strongest_shared']}`.",
              '', '## Training', '', '| Arm | Fit seed | Episodes | Decisions | Environment hours | Development hours |',
              '|---|---:|---:|---:|---:|---:|']
    weights = []
    for arm,artifacts in frozen['models'].items():
        for seed,(path,digest) in zip(spec['fit_seeds'],artifacts,strict=True):
            artifact = Path(path)
            if sha256(artifact.read_bytes()).hexdigest()!=digest:
                raise ValueError(f'Frozen weight file changed: {path}')
            logs = read_lines(root/'fits'/f'{arm}-{seed}'/'training.jsonl')
            fit = logs[-1]
            if fit['kind']!='finished' or not fit['actor_key_change_l2']:
                raise ValueError(f'Incomplete learned fit {arm}-{seed}')
            weights.append(dict(arm=arm,seed=seed,path=path,sha256=digest,fit=fit))
            report.append(f"| {arm} | {seed} | {fit['episodes']} | {fit['decisions']} | "
                          f"{fit['measured_environment_s']/3600:.2f} | {fit['validation_s']/3600:.2f} |")
    primary = {}
    for kind,cut in (('native',300),('fresh',60)):
        analysis = root/f'{kind}-analysis'
        measurements = json.loads((analysis/'primary.json').read_bytes())
        primary[kind] = measurements['paired']
        coverage = sum(r.get('status')=='FEASIBLE' for trial in raw[kind] for r in trial.get('checkpoints',()))
        observed = sum(len(r.get('checkpoints',r.get('cuts_s',()))) for r in raw[kind])
        report.extend(['',f'## {kind.title()} results','',f'{len(raw[kind])} trajectories. {coverage} of {observed} checkpoints returned independently validated covers. '
                        f"The raw journal contains {len(measurements['execution_errors'])} execution errors.",'',
                        f'Primary cutoff is {cut} seconds. ' + ('Native contrasts use the reserved large cases.' if kind=='native' else
                                                             'Fresh contrasts use all 180 independent generated cases.'), '',
                        '| R compared with | Paired covers | Instances | Mean saving (%) | 95% interval (%) | Holm p |',
                        '|---|---:|---:|---:|---:|---:|'])
        for row in measurements['paired']:
            report.append(f"| {row['control']} | {row['joint']}/{row['pairs']} | {row['instances']} | {optional(row['gain_pct'])} | "
                          f"{optional(row['ci95_low'])} to {optional(row['ci95_high'])} | {optional(row.get('holm_p'),'.4f')} |")
        if kind=='native':
            report.extend(['','| Customers | Arm | Feasible | Mean published gap (%) | Best-of-seeds gap (%) |',
                           '|---:|---|---:|---:|---:|'])
            for row in summary(analysis/'summary.csv'):
                if float(row['cut_s'])==cut and row['split']=='all':
                    report.append(f"| {row['size']} | {row['arm']} | {row['feasible']}/{row['trajectories']} | "
                                  f"{optional(row['mean_published_gap_pct'])} | {optional(row['mean_best_seed_published_gap_pct'])} |")
            report.extend(['','The best-of-seeds column uses the combined budgets of the independent trajectories. The 300-second small rows cover the registered subset.'])
    timing = root/'serial-analysis'/'paired_contention.csv'
    if timing.exists():
        report.extend(['','## Serial timing sensitivity','',
                       'Twelve reserved large cases were replayed with one worker, one seed and a 60-second cutoff. '
                       'The paired parallel observations are the 60-second checkpoints on the same instances and seeds.','',
                       '| Arm | Common cases | Serial objective saving (%) | Serial median exact requests | Parallel median exact requests |',
                       '|---|---:|---:|---:|---:|'])
        for row in summary(timing):
            report.append(f"| {row['arm']} | {row['joint_covers']} | {optional(row['serial_objective_saving_pct'])} | "
                          f"{optional(row['serial_median_exact_requests'],'.1f')} | {optional(row['parallel_median_exact_requests'],'.1f')} |")
    shared = frozen['strongest_shared']
    native = primary['native']
    fresh = primary['fresh']
    main = {r['control']:r for r in native}
    useful = (evidence(native,shared) and evidence(native,'B0') and main[shared]['gain_pct']>=spec['development_improvement_target_pct'])
    report.extend(['','## Interpretation','',
                   'The reserved Montoya evidence supports a practical learned improvement under the registered comparison.' if useful else
                   'The reserved Montoya evidence leaves a practical improvement over the shared and frozen classical controls unestablished.',
                   f"Resource-descriptor superiority has adjusted statistical support on {sum(evidence(x,'G') for x in (native,fresh))} of the two primary populations.",
                   f"Full-return superiority over myopic PPO has adjusted statistical support on {sum(evidence(x,'M') for x in (native,fresh))} of the two primary populations.",
                   'The exact size of these effects and coverage on common pairs are reported above. The physical simulation certifies returned schedules, and the literature-gap denominator is a reviewed upper bound.', '',
                   '## Reproduction material','',
                   '[Raw native trajectories](../results/hat_rl/native.jsonl) · [Raw fresh trajectories](../results/hat_rl/fresh.jsonl) · '
                   '[Serial timing](../results/hat_rl/serial-timing.jsonl) · [Frozen model manifest](../results/hat_rl/frozen.json) · '
                   '[Archive recovery](../results/hat_rl/cleanup_receipt.json)'])
    output.write_bytes(('\n'.join(report)+'\n').encode('utf-8'))
    paths = {root/f'{name}.jsonl' for name in ('native','fresh','serial-timing','development','development_extension')}
    paths.update(root/name for name in ('frozen.json','campaign.jsonl','seed_registry.jsonl','cleanup_receipt.json','physical_replay.json'))
    paths.update(root.glob('*-analysis/*'))
    paths.update(root.glob('fits/*/training.jsonl'))
    manifest = {p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest() for p in sorted(paths) if p.is_file()}
    (root/'release_manifest.json').write_bytes((json.dumps(dict(results=manifest,weights=weights,
                                                                protocol_sha256=sha256(CONFIG.read_bytes()).hexdigest()),indent=2)+'\n').encode('utf-8'))


if __name__=='__main__':
    p = ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path('results/hat_rl'))
    p.add_argument('--output',type=Path,default=Path('docs/hat_rl_results.md'))
    p.add_argument('--wait',action='store_true')
    args = p.parse_args()
    if args.wait:
        journal = args.results/'campaign.jsonl'
        while not journal.exists() or not any(r.get('stage')=='serial-timing_complete' for r in read_lines(journal)):
            sleep(30)
    final_report(args.results,args.output)
