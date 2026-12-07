"""Measure exact action availability from the physically committed scalar witness."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from experiments.build_data_v3 import CONFIG, ROOT, emit, open_output, read
from experiments.stage1_audit import records
from experiments.stage2_profile import input_instance
from rf_nco._pwl import Piece
from rf_nco.frontier import Frontier, FrontierEngine


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, default=ROOT / "data/manifests/synthetic.jsonl")
    cli.add_argument("part", type=Path, nargs="+")
    args = cli.parse_args()
    config = read(CONFIG)
    descriptors = {row["instance_id"]: row for row in records(args.manifest)
                   if row["split"] == "frontier_diagnostic"}
    cohorts = {}
    args.output.mkdir(parents=True, exist_ok=False)
    with open_output(args.output, "committed_actions.jsonl") as stream:
        for row in (record for part in args.part for record in records(part)):
            i = input_instance(descriptors[row["instance_id"]], config)
            engine = FrontierEngine(i, cache_capacity=0)
            counts = cohorts.setdefault(row["regime"], Counter())
            for position, state in enumerate(row["states"]):
                order = tuple(state["order"])
                elapsed, soc = state["committed_witness"]
                # Opaque provenance signifies a given, validated pre-executed prefix.
                # Only probe domains. Do not use these states for reconstruction.
                committed = Frontier(engine.fingerprint, order, (Piece(0, soc, elapsed, elapsed, None),))
                actions = {}
                for node in state["candidates"]:
                    deadline = perf_counter() + 0.25
                    reached, _, timeout = engine._gap(committed, node, deadline)
                    closed = ()
                    if reached and not timeout:
                        limit, _, timeout = engine._gap(Frontier(engine.fingerprint, (*order, node), reached), 0, deadline)
                        closed = limit
                    outcome = "TIMEOUT" if timeout else "CAN_CLOSE" if closed else "LOSES_ACTION"
                    counts[outcome] += 1
                    actions[node] = outcome
                emit(stream, dict(instance_id=i.name, state=position, prefix=order, signal=actions))
    with open_output(args.output, "summary.json") as stream:
        json.dump(dict(regimes=cohorts, interpretation="A committed physical route cannot revise its prior charge decisions. These counts do not represent a restriction on the matched scalar policy."),
                  stream, indent=2)
        stream.write("\n")
    print(cohorts)


if __name__ == "__main__":
    main()
