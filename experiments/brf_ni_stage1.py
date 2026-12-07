"""Run the frozen matched construction experiment on independently seeded V4 physics."""

from argparse import ArgumentParser, Namespace
import json
from pathlib import Path
from random import Random

from experiments.v4_stage1 import FOUNDATION, PROTOCOL, ROOT, dataset, new, read, rows, write
from experiments.v4_teacher import LEARNING, solve_teacher
from rf_nco.insertion import Insertion
from rf_nco.v4_data import restore


DESIGN = ROOT/"configs/brf_ni_stage1.json"
SPLIT = "brf_ni_development"


def configuration():
    design = read(DESIGN)
    protocol, foundation = read(PROTOCOL), read(FOUNDATION)
    protocol["splits"][SPLIT] = design["development"]
    return design, protocol, foundation


def register(output):
    _, protocol, foundation = configuration()
    result = dataset(Namespace(output=output, split=SPLIT), protocol, foundation)
    with new(output, "summary.json") as f:
        json.dump(result, f, indent=2)
        f.write("\n")

def compare(args):
    design, protocol, foundation = configuration()
    teacher = read(LEARNING)
    variants = [(space, rule) for space in design["search_spaces"] for rule in design["decision_rules"]]
    with new(args.output, "outcomes.jsonl") as stream:
        for index, row in enumerate(rows(args.manifest)):
            if index % args.shards != args.shard:
                continue
            if row["locked"]:
                raise ValueError("The diagnostic cannot open a locked input")
            if row["status"] != "WITNESSED":
                write(stream, dict(descriptor=row, methods={}, status="UNWITNESSED"))
                continue
            i = restore(row, protocol, foundation)
            budget = design["budget_s"][str(row["size"])]
            runs = {}
            order = [*variants, ("v4_classical", "search")]
            Random(row["seed"]).shuffle(order)
            for space, rule in order:
                if space == "v4_classical":
                    result = solve_teacher(i, row, teacher, wall=budget)
                else:
                    result = Insertion(i).solve(space=space, rule=rule, wall_s=budget, seed=row["seed"],
                                                starts=design["starts"], observe=True)
                runs[f"{space}_{rule}"] = result
            write(stream, dict(descriptor=row, methods=runs, status="EVALUATED", budget_s=budget))
            stream.flush()


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("register", "compare"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    if args.operation == "register":
        register(args.output)
    else:
        compare(args)


if __name__ == "__main__":
    main()
