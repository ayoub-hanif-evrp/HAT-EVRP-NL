"""Solve one original Montoya XML with one frozen full-return PPO model."""

from argparse import ArgumentParser
import json
from pathlib import Path

from experiments.rl_benchmark import check_checkpoints, load_policy, shared
from rf_nco.data import parse_montoya


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('instance',type=Path)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--seconds',type=float,default=60.)
    parser.add_argument('--seed',type=int,default=30307)
    args = parser.parse_args()
    if args.seconds<=0:
        parser.error('--seconds must be positive')
    instance = parse_montoya(args.instance)
    model,fit_seed,decisions = load_policy('R',args.checkpoint,None)
    result = shared(instance,args.seed,(args.seconds,),'R',model)
    check_checkpoints(instance,result)
    print(json.dumps(result|{'fit_seed':fit_seed,'fit_decisions':decisions,'instance':instance.name},
                     allow_nan=False,indent=2))


if __name__=='__main__':
    main()
