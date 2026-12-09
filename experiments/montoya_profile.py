"""Profile the frozen solver on representative development cases."""

from argparse import ArgumentParser
from cProfile import Profile
from pathlib import Path
from pstats import Stats
import json

from experiments.montoya_matrix import DATA
from experiments.montoya_report import read
from rf_nco.data import parse_montoya
from rf_nco.montoya_search import MontoyaSearch, optimization_dependencies


def profile(args):
    cases={r['id']:r for r in read(args.registry) if r['split']=='development'}
    optimization_dependencies()
    with args.output.open('x',encoding='utf-8',newline='\n') as output:
        for name in args.ids:
            instance=parse_montoya(DATA/f'{name}.xml')
            if instance.fingerprint()!=cases[name]['fingerprint']:
                raise ValueError('Development fingerprint changed')
            for resource in (False,True):
                timer=Profile()
                solver=MontoyaSearch(instance,104729,resource=resource)
                result=timer.runcall(solver.solve,(args.seconds,))
                report=Stats(timer)
                leaders=sorted(report.stats.items(),key=lambda item:-item[1][2])[:20]
                detail=[dict(module=Path(key[0]).name,line=key[1],function=key[2],calls=entry[1],
                             exclusive_s=entry[2],inclusive_s=entry[3]) for key,entry in leaders]
                row=dict(id=name,customers=len(instance.customers),resource=resource,seconds=args.seconds,
                         objective_h=result.objective_h,effort=result.effort,entries=detail)
                output.write(json.dumps(row,separators=(',',':'))+'\n')
                output.flush()


if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--registry',type=Path,required=True)
    cli.add_argument('--output',type=Path,required=True)
    cli.add_argument('--seconds',type=int,default=10)
    cli.add_argument('ids',nargs='+')
    profile(cli.parse_args())
