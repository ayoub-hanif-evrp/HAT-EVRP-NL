"""Create an independent matched-size diagnostic after the single Stage 2 correction."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path

from experiments.build_data_v3 import CONFIG, ROOT, file_sha, open_output, read, synthetic
from experiments.stage1_audit import records


SEED_NAMESPACE = 835100000


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    config = read(CONFIG)
    config["splits"] = {"frontier_diagnostic": config["splits"]["frontier_diagnostic"] | {"namespace": SEED_NAMESPACE}}
    args.output.mkdir(parents=True, exist_ok=False)
    result = synthetic(args.output, config)
    prior = tuple(records(ROOT / "data/manifests/synthetic.jsonl"))
    fresh = tuple(records(args.output / "synthetic.jsonl"))
    if len(fresh) != 160 or any(row["locked"] or row["split"] != "frontier_diagnostic" for row in fresh):
        raise ValueError("Malformed independent diagnostic cohort")
    for key in ("geometry_seed", "instance_sha256", "geometry_sha256", "profile_group_id", "seed"):
        if {row[key] for row in prior} & {row[key] for row in fresh}:
            raise ValueError(f"Overlapping diagnostic groups: {key}")
    counts = Counter(f"{row['size']}-{row['regime']}" for row in fresh)
    if counts.get("80-high") != 32:
        raise ValueError("Independent primary cohort lost planned instances")
    with open_output(args.output, "provenance.json") as file:
        json.dump(dict(namespace=SEED_NAMESPACE, counts=counts, generation=result,
                       sha256={p.name:file_sha(p) for p in sorted(args.output.glob("*.jsonl"))},
                       purpose="Single predeclared correction for unsafe removal of high-SOC alternatives from a no-charge control frontier"),
                  file, indent=2)
        file.write("\n")
    print(counts)


if __name__ == "__main__":
    main()
