"""Check before and after decoder timings in one interleaved CPU process."""

from argparse import ArgumentParser
from pathlib import Path
from random import Random

import torch

from experiments.v4_fit import evaluate_case
from experiments.v4_pilot import models
from experiments.v4_stage1 import FOUNDATION, PROTOCOL, new, read, write
from experiments.v4_teacher import LEARNING, cohort
from rf_nco.policy import MODES
from rf_nco.v4_data import restore


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config, protocol, foundation = read(LEARNING), read(PROTOCOL), read(FOUNDATION)
    fitted = models(args.root, "continuation", config, config["cpu_fallback"], "cpu", all_seeds=False)
    seed = config["seeds"][0]
    with new(args.output.parent, args.output.name) as out:
        for row in cohort("validation", "cpu", config):
            if not row["primary"]:
                continue
            instance = restore(row, protocol, foundation)
            trial = [(mode, bound) for mode in MODES for bound in (False, True)]
            Random(row["seed"]).shuffle(trial)
            for mode, bound in trial:
                model, checksum = fitted[mode, seed]
                result = evaluate_case(instance, model, mode, config, 4, deadline_load_bound=bound)
                write(out, dict(method=mode, seed=seed, deadline_load_bound=bound, model_sha256=checksum, **result))
                out.flush()


if __name__ == "__main__":
    main()
