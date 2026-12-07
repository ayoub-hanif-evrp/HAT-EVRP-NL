"""Audit the common teacher against tiny exact and longer validation references."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

from experiments.v4_stage1 import FOUNDATION, PROTOCOL, ROOT, new, read, rows, write
from experiments.v4_teacher import LEARNING, cohort, solve_teacher
from rf_nco.v4_data import restore


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=("tiny", "longer"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    conf, protocol, foundation = read(LEARNING), read(PROTOCOL), read(FOUNDATION)
    if args.suite == "tiny":
        ref = [r for p in sorted((ROOT/"results/v4/stage2").glob("final_tiny_*/optima.jsonl")) for r in rows(p)]
        source = {r["id"]: r for r in rows(ROOT/"data/v4/tiny/instances.jsonl") if r["status"] == "WITNESSED"}
        source.update({r["id"]: r for r in rows(ROOT/"data/v4/unresolved_draws.jsonl") if r["split"] == "tiny"})
    else:
        ref = cohort("validation", "cpu", conf)
        source = {r["id"]: r for r in ref}
        conf["teacher"].update(starts=12, move_evals=320)
    with new(args.output.parent, args.output.name) as journal:
        for index, reference in enumerate(ref):
            if index % args.shards != args.shard:
                continue
            identity = reference["id"]
            row = source[identity.removesuffix("-reduced-k")]
            i = restore(row, protocol, foundation)
            if args.suite == "tiny":
                if reference["K"] != i.fleet_limit or identity != i.name:
                    i = replace(i, name=identity, fleet_limit=reference["K"])
                budget = 1.25
            else:
                budget = 4*conf["decoding"]["wall_s"][str(row["size"])]
            outcomes = solve_teacher(i, row, conf, wall=budget)
            write(journal, dict(budget_s=budget, reference=reference.get("objective_h"),
                                reference_status=reference.get("independent_status"), **outcomes))
            journal.flush()


if __name__ == "__main__":
    main()
