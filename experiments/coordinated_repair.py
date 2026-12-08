"""Reproduce allocation-repair audits and matched warm-start experiments."""

from argparse import ArgumentParser, Namespace
from dataclasses import asdict
import json
from pathlib import Path

from experiments.brf_ni_training_data import setup as brf_setup
from experiments.v4_stage1 import ROOT, dataset, new, read, rows, write
from experiments.v4_teacher import solve_teacher
from rf_nco.coordinated_repair import ExactRepair
from rf_nco.v4_data import restore


CONFIG = ROOT/'configs/coordinated_repair.json'
SPLIT = 'coordinated_repair'
BRF = ROOT/'results/brf_ni/stage3'


def setup():
    brf,protocol,foundation = brf_setup()
    conf = read(CONFIG)
    protocol['splits'][SPLIT] = conf['development']
    return conf,brf,protocol,foundation


def plan_record(plan):
    if plan is None:
        return None
    return dict(orders=plan.orders,objective_h=plan.objective_h,
                paths=[[asdict(stop) for stop in path] for path in plan.paths])


def audit(args, conf, protocol, foundation):
    registered = {r['id']:r for r in rows(BRF/'validation_registry/instances.jsonl') if not r['locked']}
    source = {(r['id'],r['model']):r for r in rows(BRF/'analysis/selected.jsonl') if r['index']==0}
    failures = list(rows(BRF/'dead_ends.jsonl'))
    if len(failures)!=36 or len({(r['id'],r['mode']) for r in failures})!=36:
        raise ValueError('Expected exactly 36 original audited failures')
    with new(args.output,'audit.jsonl') as stream:
        for index,row in enumerate(failures):
            if index%args.shards != args.shard:
                continue
            instance = restore(registered[row['id']],protocol,foundation)
            original = source[row['id'],row['mode']]['orders']
            audit_cfg=conf['audit']
            value, plan=ExactRepair(instance).minimum(original,maximum=audit_cfg['maximum_reassigned'],wall_s=audit_cfg['seconds'][str(row['size'])])
            if plan is not None:
                before = {j:r for r,order in enumerate(original) for j in order}
                after = {j:r for r,order in enumerate(plan.orders) for j in order}
                if sorted(j for j,route in before.items() if after[j]!=route) != value['moved']:
                    raise ValueError('Repair witness changed an uncharged route assignment')
            write(stream,dict(id=row['id'],mode=row['mode'],size=row['size'],sha256=instance.fingerprint(),
                              partial=original,result=plan_record(plan),**value))
            stream.flush()


def incumbents(args,conf,protocol,foundation):
    with new(args.output,'incumbents.jsonl') as stream:
        for index,row in enumerate(rows(args.manifest)):
            if index%args.shards != args.shard:
                continue
            if row['locked'] or row['split']!=SPLIT:
                raise ValueError('Unexpected dataset')
            if row['status']!='WITNESSED':
                write(stream,dict(id=row['id'],status='UNWITNESSED'))
            else:
                instance=restore(row,protocol,foundation)
                result=solve_teacher(instance,row,{'teacher':conf['incumbent']})
                write(stream,result)
            stream.flush()


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('register','audit','incumbents'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--manifest',type=Path)
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--shards',type=int,default=1)
    args=parser.parse_args()
    conf,_,protocol,foundation=setup()
    args.output.mkdir(parents=True,exist_ok=False)
    if args.command=='register':
        summary=dataset(Namespace(output=args.output,split=SPLIT),protocol,foundation)
        with new(args.output,'summary.json') as stream:
            json.dump(summary,stream,indent=2)
            stream.write('\n')
    elif args.command=='audit':
        audit(args,conf,protocol,foundation)
    else:
        incumbents(args,conf,protocol,foundation)


if __name__=='__main__':
    main()
