"""Independently replay every exported confirmation and timing checkpoint."""

from argparse import ArgumentParser
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

from experiments.rl_benchmark import ROOT, check_checkpoints, read_lines
from rf_nco.charging import legacy_view
from rf_nco.data import parse_montoya
from rf_nco.rl_env import NativeDraw, generated
from rf_nco.validate import TIME_TOL_H


def replay(job):
    name,records = job
    if records[0]['draw'] is None:
        instance = parse_montoya(ROOT/'dataset/montoya-et-al-2017'/f'{name}.xml')
    else:
        instance = generated(NativeDraw(**records[0]['draw']))
    fingerprint = instance.fingerprint()
    wh = legacy_view(instance)
    counts = Counter()
    for row in records:
        if row['fingerprint']!=fingerprint:
            raise ValueError(f'Instance fingerprint changed for {name}')
        recorded = [item.get('wh_objective_h') for item in row['checkpoints']]
        check_checkpoints(instance,row,wh=wh)
        for item,reference in zip(row['checkpoints'],recorded,strict=True):
            cost = item['objective_h']
            if cost is not None:
                if item['status']!='FEASIBLE' or reference is None or abs(item['wh_objective_h']-reference)>TIME_TOL_H:
                    raise ValueError('Saved objective or independent replay receipt disagrees')
            elif item['status']=='FEASIBLE' or 'schedules' in item:
                raise ValueError('Missing incumbent mislabeled as a validated solution')
            counts[item['status']] += 1
    return counts


def verify(root, workers):
    output = {}
    expected = {'native':1260,'fresh':2160,'serial-timing':60}
    with ProcessPoolExecutor(workers) as pool:
        for name,total in expected.items():
            path = root/f'{name}.jsonl'
            records = read_lines(path)
            if len(records)!=total or len({(r['id'],r['seed'],r['arm']) for r in records})!=total:
                raise ValueError(f'Incomplete or duplicate {name} trajectories')
            groups = defaultdict(list)
            errors = 0
            for row in records:
                if 'error' in row:
                    errors += 1
                else:
                    groups[row['id']].append(row)
            counts = Counter()
            for partial in pool.map(replay,groups.items()):
                counts.update(partial)
            output[name] = dict(trajectories=len(records),instances=len(groups),errors=errors,
                                checkpoints=dict(counts),raw_sha256=sha256(path.read_bytes()).hexdigest())
    return output


if __name__=='__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--results',type=Path,default=Path('results/hat_rl'))
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    result = verify(args.results,args.workers)
    with args.output.open('x',encoding='utf-8',newline='\n') as stream:
        json.dump(result,stream,indent=2)
        stream.write('\n')
