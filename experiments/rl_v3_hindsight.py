"""Extract verified before/after fragment-ranking examples from training witnesses."""

import gzip
import json
from math import fsum,isclose

import cloudpickle

from experiments.rl_v3_experience import ARCHIVE, OUT, SPEC
from rf_nco.rl_v2.fragments import route_features


def mine():
    records = []
    for n in range(SPEC['train_instances']):
        snap = cloudpickle.loads(gzip.decompress((ARCHIVE/f'{n:02}-4.pkl.gz').read_bytes()))
        for before,after in zip(snap.witnesses,snap.witnesses[1:]):
            old = {r.order:r for r in before[2]}
            new = {r.order:r for r in after[2]}
            lost = [r for k,r in old.items() if k not in new]
            added = [r for k,r in new.items() if k not in old]
            if not 1<=len(lost)<=4 or not 1<=len(added)<=4:
                continue
            if sorted(j for r in lost for j in r.order)!=sorted(j for r in added for j in r.order):
                continue
            cost = fsum(r.cost for r in lost)
            gain = cost-fsum(r.cost for r in added)
            if gain<=1e-8 or not isclose(gain,before[1]-after[1],abs_tol=1e-6):
                continue
            pair = []
            for routes in (lost,added):
                rows = [route_features(snap.search,r.order) for r in routes]
                feat = [sum(row[k] for row in rows) for k in range(6)]
                feat += [max(r[1]+r[4] for r in rows),len(routes),cost,len(lost),0.,1.]
                pair.append(dict(features=feat,routes=rows,orders=[r.order for r in routes]))
            records.append(dict(case=n,time=after[0],gain=gain,pair=pair))
    (OUT/'hindsight.json.gz').write_bytes(gzip.compress(json.dumps(records).encode(),mtime=0))
    return records
