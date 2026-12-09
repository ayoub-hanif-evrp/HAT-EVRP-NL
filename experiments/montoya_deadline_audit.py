"""Locate noninterruptible operations in a frozen Montoya search."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json

from experiments.montoya_matrix import DATA
from rf_nco.data import parse_montoya
from rf_nco.montoya_pricing import MontoyaPricing
from rf_nco.montoya_search import MontoyaSearch, RoutePool, optimization_dependencies


def audit(name, seed, seconds, output):
    optimization_dependencies()
    instance=parse_montoya(DATA/f'{name}.xml')
    events=[]
    calls=Counter()
    started=perf_counter()

    def watch(function, label):
        def observe(self, candidate, deadline, *args, **kwargs):
            begin=perf_counter()
            value=function(self,candidate,deadline,*args,**kwargs)
            end=perf_counter()
            calls[label]+=1
            if end-deadline>.02:
                events.append(dict(operation=label,start_s=begin-started,elapsed_s=end-begin,
                                   local_overrun_s=end-deadline,candidate_size=len(candidate)))
            return value
        return observe

    with patch.object(MontoyaPricing,'price',watch(MontoyaPricing.price,'fixed_order_price')):
        with patch.object(RoutePool,'assemble',watch(RoutePool.assemble,'pool_assembly')):
            solver=MontoyaSearch(instance,seed)
            result=solver.solve((seconds,))
    with output.open('x',encoding='utf-8',newline='\n') as target:
        json.dump(dict(id=name,seed=seed,budget_s=seconds,wall_s=result.wall_s,history=result.history,
                       calls=calls,late_operations=events),target,indent=2)
        target.write('\n')


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('id')
    cli.add_argument('--seed',type=int,default=271828)
    cli.add_argument('--seconds',type=int,default=75)
    cli.add_argument('--output',type=Path,required=True)
    args=cli.parse_args()
    audit(args.id,args.seed,args.seconds,args.output)
