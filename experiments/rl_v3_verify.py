"""Replay stored schedules in both physical simulators and export native comparisons."""

from collections import Counter
import csv
import json
from pathlib import Path

from experiments.rl_benchmark import check_checkpoints, legacy_view
from experiments.rl_v3_analysis import read
from experiments.rl_v3_experience import OUT, SPEC
from rf_nco.data import parse_montoya
from rf_nco.rl_env import NativeDraw, generated


def verify():
    counts=Counter()
    def replay(phase,instance,wh,record):
        if record['status']!='FEASIBLE':
            raise ValueError('Missing physical witness')
        check_checkpoints(instance,{'checkpoints':[record]},wh=wh)
        counts[phase]+=1
    pool={}
    for path in sorted(OUT.glob('case-*.json.gz')):
        row=read(path)
        n=row['index']
        instance=generated(NativeDraw(row['seed'],row['size'],('ordinary','intensive','no_charge')[(n//3)%3],
                           ('uniform','clustered','mixed','corridor')[(n//3+n)%4],bool(n%2)))
        if instance.fingerprint()!=row['fingerprint']:
            raise ValueError('Changed generated input')
        wh=legacy_view(instance)
        pool[n]=(instance,wh)
        for state in row['states']:
            for b in state['branches']:
                replay('library',instance,wh,b['verified'])
    for pattern in ('physical-dev-*','insertion-dev-*'):
        for path in sorted(OUT.glob(pattern)):
            for r in read(path)['rows']:
                replay(pattern,*pool[r['case']],r['verified'])
    for path in sorted(OUT.glob('insertion-fit-*.json.gz')):
        for r in read(path)['rows']:
            for b in r['outcomes'].values():
                replay('insertion-training',*pool[r['case']],b['verified'])
    for path in sorted(OUT.glob('prior-dev-*.json.gz')):
        row=read(path)
        n=row['case']
        instance=generated(NativeDraw(row['seed'],(80,160,320)[n%3],('ordinary','intensive','no_charge')[(n//3)%3],
                                      ('uniform','mixed','clustered')[(n+n//3)%3],bool(n%2)))
        if instance.fingerprint()!=row['fingerprint']:
            raise ValueError('Fresh input fingerprint changed')
        wh=legacy_view(instance)
        for r in row['results']:
            replay('fresh',instance,wh,r['verified'])
    with Path('results/montoya_final/analysis/references.csv').open() as f:
        upper={r['id']:r['reviewed_upper_h'] for r in csv.DictReader(f)}
    with (OUT/'native-comparison.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['id','fit_seed','routing_seed','arm','objective_h','reviewed_rounded_upper_h','gap_pct','time_to_best_s','time_origin'])
        for path in sorted(OUT.glob('native-*.json')):
            row=read(path)
            instance=parse_montoya(Path('dataset/montoya-et-al-2017')/(row['case']+'.xml'))
            wh=legacy_view(instance)
            records={'pinned-b0':row['pinned']['checkpoints'][-1]}|{a:v['verified'] for a,v in row['arms'].items()}
            for arm,rec in records.items():
                replay('native',instance,wh,rec)
                ref=float(upper[row['case']])
                writer.writerow([row['case'],row['fit'],row['seed'],arm,rec['objective_h'],ref,
                                 100*(rec['objective_h']/ref-1),rec['time_to_best_s'],
                                 'cold' if arm=='pinned-b0' else 'residual'])
    with (OUT/'native-300.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['id','arm','objective_h','reviewed_rounded_upper_h','gap_pct','time_to_best_s','solver_s'])
        for path in sorted(OUT.glob('long-tc*.json')):
            row=read(path)
            instance=parse_montoya(Path('dataset/montoya-et-al-2017')/(row['case']+'.xml'))
            rec=row['verified']
            replay('native-300',instance,legacy_view(instance),rec)
            ref=float(upper[row['case']])
            writer.writerow([row['case'],row['arm'],rec['objective_h'],ref,100*(rec['objective_h']/ref-1),
                             rec['time_to_best_s'],row['solver_s']])
    (OUT/'physical-replay.json').write_text(json.dumps(dict(counts=counts,total=sum(counts.values())),indent=2))


if __name__=='__main__':
    verify()
