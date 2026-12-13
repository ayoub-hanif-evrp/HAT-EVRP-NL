"""Continue the registered campaign from completed or running initial PPO fits."""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from time import sleep

from experiments.rl_analysis import contrasts, flatten, write_json
from experiments.rl_benchmark import CONFIG, LEARNED, read_lines


def launch(module,*args):
    subprocess.run([sys.executable,'-m',module,*(str(a) for a in args)],check=True)


def append(path,record):
    with path.open('a',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(record,separators=(',',':'),allow_nan=False)+'\n')


def audit(directory,manifest):
    for arm,weights in manifest['models'].items():
        for j,(filename,digest) in enumerate(weights):
            destination = directory/f'{arm}-{j}.pt'
            copyfile(filename,destination)
            weights[j] = (destination.as_posix(),digest)
    return manifest


def wait_for_fits(root,design):
    while True:
        complete = 0
        for arm in LEARNED:
            for seed in design['fit_seeds']:
                path = root/'fits'/f'{arm}-{seed}'/'training.jsonl'
                if not path.exists():
                    continue
                try:
                    rows = read_lines(path)
                except json.JSONDecodeError:
                    continue
                if rows and rows[-1]['kind']=='finished':
                    if not rows[-1]['actor_key_change_l2']:
                        raise RuntimeError(f'Training failed to update the actor for {arm}-{seed}')
                    complete += 1
        if complete==len(LEARNED)*len(design['fit_seeds']):
            return
        sleep(30)


def stage_one(root,name):
    first = root/f'{name}_scratch_freeze.json'
    launch('experiments.rl_analysis','freeze','--fits',root/'fits','--selectors',root/'development_selectors.jsonl','--output',first)
    record = json.loads(first.read_text(encoding='utf-8'))
    stored = root/f'weights-{name}'
    stored.mkdir(exist_ok=False)
    target = root/f'{name}_freeze.json'
    write_json(target,audit(stored,record))
    return target


def evaluate(population,root,release,filename,workers):
    path = root/filename
    if not path.exists():
        launch('experiments.rl_benchmark',population,'--freeze',release,'--workers',workers,'--output',path)
    return path


def gain(rows,control,cases=None):
    selected = (lambda r:r['cut_s']==60 and (cases is None or r['id'] in cases))
    result = contrasts(rows,selected,[control],10000)
    if not result:
        raise ValueError('Missing paired development rows')
    return result[0]


def execute(root,design):
    ledger = root/'campaign.jsonl'
    wait_for_fits(root,design)
    append(ledger,dict(stage='initial_fits_complete'))
    initial = stage_one(root,'initial')
    initial_manifest = json.loads(initial.read_text(encoding='utf-8'))
    workers = design['allocation']['evaluation_workers']
    dev_file = evaluate('development',root,initial,'development.jsonl',workers)
    dev = flatten(read_lines(dev_file),{})
    selectors = ('B2',initial_manifest['strongest_resource'])
    scored = {a:gain(dev,a) for a in selectors}
    winner = min(selectors,key=lambda a:(scored[a]['only_r']-scored[a]['only_control'],scored[a]['gain_pct'],a))
    initial_manifest['strongest_shared'] = winner
    validated_initial = root/'initial_development_freeze.json'
    write_json(validated_initial,initial_manifest)
    append(ledger,dict(stage='development_comparison',selectors=scored,strongest_shared=winner))
    chosen = initial_manifest
    if scored[winner]['gain_pct']<design['development_improvement_target_pct']:
        append(ledger,dict(stage='registered_extension',decision='Continue each fit for up to 25% more decisions and the fixed extra time allocation.'))
        launch('experiments.rl_train','--all-fits','--output',root/'fits','--resume','--extend')
        extension = stage_one(root,'extension')
        varied = json.loads(extension.read_text(encoding='utf-8'))
        varied['strongest_shared'] = winner
        validated_extension = root/'extension_development_freeze.json'
        write_json(validated_extension,varied)
        repeat = evaluate('development-probe',root,validated_extension,'development_extension.jsonl',workers)
        extended = flatten(read_lines(repeat),{})
        case_ids = {r['id'] for r in extended}
        first,second = gain(dev,winner,case_ids),gain(extended,winner)
        if (second['only_r']-second['only_control'],second['gain_pct'])>(first['only_r']-first['only_control'],first['gain_pct']):
            chosen = varied
        append(ledger,dict(stage='extension_comparison',initial=first,extension=second,
                           inference_set='extension' if chosen is varied else 'initial'))
    final = root/'frozen.json'
    write_json(final,chosen)
    append(ledger,dict(stage='frozen_primary',strongest_shared=winner))
    for population in ('native','fresh','serial-timing'):
        path = evaluate(population,root,final,f'{population}.jsonl',1 if population=='serial-timing' else workers)
        if population!='serial-timing':
            launch('experiments.rl_analysis','analyze',population,'--raw',path,'--freeze',final,'--output',root/f'{population}-analysis')
        append(ledger,dict(stage=f'{population}_complete',trajectories=len(read_lines(path))))


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results/hat_rl'))
    args = parser.parse_args()
    for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
        os.environ[variable] = '1'
    execute(args.results,json.loads(CONFIG.read_text(encoding='utf-8')))
