"""Audit a verified historical bundle without checking out obsolete source."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


BASELINE = "e4f06883c0ecc3558b1ad4e8c0d501324acdf4db"
TAG = "hat-evrp-nl-v2-frozen-e4f0688"
SAMPLE = (
    "results/raw/bc_rl_full_v1/runs/H2_seed42/bc_best.pt",
    "results/v2/stage3/final_gate.json",
    "dataset/montoya-et-al-2017/tc0c10s2cf1.xml",
    "paper_draft.md",
)


def git(*args, cwd=None):
    return subprocess.check_output(["git", *map(str, args)], cwd=cwd)


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def historical_inventory(output):
    raw_tree = git("ls-tree", "-r", "-l", "-z", BASELINE)
    entries = []
    for row in raw_tree.split(b"\0"):
        if row:
            meta, path = row.split(b"\t", 1)
            mode, kind, obj, size = meta.decode().split()
            if kind != "blob":
                raise ValueError(f"Unexpected historical Git object: {kind}")
            entries.append((mode, obj, int(size), path.decode()))
    hashes = {}
    # The streaming cat-file protocol avoids materializing the old checkpoints in RAM.
    with subprocess.Popen(["git", "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as process:
        for _, obj, size, _ in entries:
            if obj in hashes:
                continue
            process.stdin.write((obj + "\n").encode())
            process.stdin.flush()
            actual, kind, physical = process.stdout.readline().decode().split()
            if (actual, kind, int(physical)) != (obj, "blob", size):
                raise ValueError(f"Historical blob header disagrees: {obj}")
            left = size
            checksum = sha256()
            while left:
                buffer = process.stdout.read(min(left, 1024 * 1024))
                if not buffer:
                    raise ValueError(f"Truncated blob {obj}")
                checksum.update(buffer)
                left -= len(buffer)
            if process.stdout.read(1) != b"\n":
                raise ValueError(f"Historical blob delimiter missing: {obj}")
            hashes[obj] = checksum.hexdigest()
        process.stdin.close()
        if process.wait():
            raise ValueError("Git historical inventory failed")
    totals = Counter()
    with output.open("x", encoding="utf-8", newline="\n") as stream:
        for mode, obj, size, path in entries:
            totals[path.split("/")[0] if "/" in path else "(root)"] += size
            stream.write(json.dumps(dict(path=path, git_blob=obj, mode=mode, bytes=size, sha256=hashes[obj]),
                                    separators=(",", ":")) + "\n")
    return dict(paths=len(entries), tracked_git_bytes=sum(totals.values()), bytes_by_top_level=totals,
                files_over_10_mib=sum(n > 10 * 1024**2 for _, _, n, _ in entries),
                manifest_sha256=digest(output))


def recover(bundle):
    if git("rev-parse", TAG).decode().strip() != BASELINE:
        raise ValueError("Historical tag does not identify its frozen commit")
    subprocess.run(["git", "bundle", "verify", str(bundle)], capture_output=True, check=True)
    with TemporaryDirectory(prefix="rf-recover-") as directory:
        root = Path(directory) / "git"
        git("clone", "--quiet", "--no-checkout", "--branch", TAG, bundle, root)
        if git("rev-parse", "HEAD", cwd=root).decode().strip() != BASELINE:
            raise ValueError("Archive recovered a different baseline")
        checked = {}
        for name in SAMPLE:
            expected = git("show", f"{BASELINE}:{name}")
            restored = git("show", f"HEAD:{name}", cwd=root)
            if expected != restored:
                raise ValueError(f"Restored artifact mismatch: {name}")
            checked[name] = dict(bytes=len(restored), sha256=sha256(restored).hexdigest())
        return checked


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--bundle", type=Path, required=True)
    cli.add_argument("--preserved-spec", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    spec_digest = digest(args.preserved_spec)
    if spec_digest != digest(Path("prompts/RF_NCO_V3_CODING_AGENT_MASTER_PROMPT.md")):
        raise ValueError("The archived owner specification differs from the workspace")
    result = dict(
        commit=BASELINE, tag=TAG, restored=recover(args.bundle.resolve()),
        bundle=dict(bytes=args.bundle.stat().st_size, sha256=digest(args.bundle)),
        owner_specification=dict(bytes=args.preserved_spec.stat().st_size, sha256=spec_digest),
        inventory=historical_inventory(args.output / "historical_blobs.jsonl"),
    )
    (args.output / "verification.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
