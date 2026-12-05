"""Freeze independent B5 targets and load verified Stage 3 development cases."""

from argparse import ArgumentParser
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

from evrp_v2.instances import cases, fingerprint, make_instance
from scripts.experiments.run_stage2 import append, run_method, write_record

ROOT = Path(__file__).resolve().parents[2]
SETTINGS = ROOT / "configs/v2/stage3_development.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def sha(path):
    with Path(path).open("rb") as stream:
        return sha256(stream.read()).hexdigest()


def setup():
    settings = read(SETTINGS)
    threads = settings["threads"]
    if any(os.environ.get(name) != str(count) for name, count in threads.items()):
        raise SystemExit("Set OMP_NUM_THREADS, MKL_NUM_THREADS and OPENBLAS_NUM_THREADS to 1")
    return settings, read(ROOT / settings["frozen_gate"])


def manifest(settings, split, sources):
    tracked = [SETTINGS, Path(__file__), ROOT / settings["frozen_gate"],
               ROOT / settings["split_manifest"], ROOT / settings["b5_selection"],
               ROOT / "charging.py", ROOT / "data.py", ROOT / "evrp_v2/classical.py",
               ROOT / "evrp_v2/moves.py", ROOT / "evrp_v2/bounds.py", ROOT / "evrp_v2/instances.py",
               ROOT / "scripts/experiments/run_stage2.py"]
    return dict(
        code=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True, cwd=ROOT).strip(),
        sources={p.relative_to(ROOT).as_posix(): sha(p) for p in [*tracked, *sources]},
        platform=platform.platform(), python=sys.version.split()[0],
        processor=os.environ.get("PROCESSOR_IDENTIFIER", platform.processor()),
        threads=settings["threads"], split=split,
    )


def development_cases(settings, protocol, split):
    if split not in ("train", "validation"):
        raise ValueError(f"Split unavailable in Stage 3: {split}")
    selected = {row["instance_id"]: row for row in rows(ROOT / settings["split_manifest"])
                if row["split"] == split and not row["locked"]}
    for case in cases(protocol, split):
        info = selected[case.key]
        instance, _, _ = make_instance(case, info["attempt"])
        if info["status"] != "WITNESSED" or info["instance_sha256"] != fingerprint(instance):
            raise ValueError(f"Development instance verification failed: {case.key}")
        yield case, instance, info


def b5_method(settings):
    return read(ROOT / settings["b5_selection"])["selected"]


def targets(output):
    settings, protocol = setup()
    output.mkdir(parents=True, exist_ok=True)
    selected = b5_method(settings)
    plan = [(case.key, case.seed + settings["target_seed_offset"])
            for case in cases(protocol, "validation")]
    details = manifest(settings, "validation", [])
    details.update(b5=selected, planned=plan, wall_s=settings["target_wall_s"],
                   multiplier=settings["target_multiplier"])
    journal = output / "target_runs.jsonl"
    with journal.open("x", encoding="utf-8") as stream:
        write_record(output / "target_manifest.json", details)
        for case, instance, info in development_cases(settings, protocol, "validation"):
            result = run_method(instance, selected, case.seed + settings["target_seed_offset"],
                                protocol["pilot"], settings["target_wall_s"], None)
            value = result["full_h"]
            append(stream, dict(instance_id=case.key, instance_sha256=info["instance_sha256"],
                                size=case.size, regime=case.regime, **result,
                                target_h=value * settings["target_multiplier"]
                                if value is not None else None))
    target_rows = list(rows(journal))
    write_record(output / "targets.json", dict(
        sha256=sha(journal), planned=len(plan), observed=len(target_rows),
        unavailable=[row["instance_id"] for row in target_rows if row["target_h"] is None],
        targets={row["instance_id"]: row["target_h"] for row in target_rows},
    ))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    targets(parser.parse_args().output)
