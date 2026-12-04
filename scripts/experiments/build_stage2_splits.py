"""Build and hash split descriptors and retained conditioning attempts."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from evrp_v2.instances import LOCKED, cases, materialize


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/v2/protocol_dev.yaml")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config_data = args.config.read_bytes()
    config = json.loads(config_data)
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "version": config["protocol"], "config_sha256": hashlib.sha256(config_data).hexdigest(),
        "generator_sha256": hashlib.sha256((ROOT / "evrp_v2/instances.py").read_bytes()).hexdigest(),
        "legacy_seed_audit": "Namespace 722 million (geometry seeds shifted left five bits), disjoint from v1 and Stage 1 ledgers.",
        "splits": {},
    }
    seed_keys, fingerprints, geometries, shifts, fitted = set(), set(), set(), set(), set()
    with (args.output / "instances.jsonl").open("x", encoding="utf-8") as manifest, (
        args.output / "conditioning_attempts.jsonl"
    ).open("x", encoding="utf-8") as attempted:
        for split in config["splits"]:
            started = perf_counter()
            counts = Counter()
            for case in cases(config, split):
                _, descriptor, history = materialize(case, config["max_conditioning_attempts"])
                assert descriptor["instance_sha256"] not in fingerprints
                assert descriptor["geometry_sha256"] not in geometries
                assert case.seed not in seed_keys
                fingerprints.add(descriptor["instance_sha256"])
                geometries.add(descriptor["geometry_sha256"])
                profile_set = shifts if split == "physics_shift" else fitted
                profile_set.add(descriptor["charging_profile_sha256"])
                seed_keys.add(case.seed)
                for row in history:
                    attempted.write(json.dumps(row, allow_nan=False) + "\n")
                descriptor.update(locked=split in LOCKED)
                manifest.write(json.dumps(descriptor, allow_nan=False) + "\n")
                counts[descriptor["status"]] += 1
                counts["attempts"] += len(history)
            summary["splits"][split] = dict(counts, generation_s=perf_counter() - started,
                                            locked_from_solver_runs=split in LOCKED)
            print(split, summary["splits"][split], flush=True)
    assert shifts.isdisjoint(fitted), "Physical shift curves overlap earlier profiles"
    summary["instance_manifest_sha256"] = hashlib.sha256((args.output / "instances.jsonl").read_bytes()).hexdigest()
    (args.output / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n",
                                             encoding="utf-8")


if __name__ == "__main__":
    main()
