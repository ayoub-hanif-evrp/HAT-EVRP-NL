"""Package matched inference weights and verify the local training archive."""

from argparse import ArgumentParser
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from experiments.v4_stage1 import new


def fingerprint(data):
    return sha256(data).hexdigest()


def bundle(root, training_archive):
    records = []
    path = root/"inference_weights.zip"
    with ZipFile(path, "x", ZIP_DEFLATED) as models, ZipFile(training_archive, "x", ZIP_DEFLATED) as recovery:
        for folder in sorted([*root.glob("warm_*/fit.json"), *root.glob("continuation_*/fit.json")]):
            directory = folder.parent
            best = directory/"best.pt"
            original = best.read_bytes()
            checkpoint = torch.load(BytesIO(original), weights_only=True, map_location="cpu")
            raw = fingerprint(original)
            if raw != json.loads(folder.read_text())["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint fingerprint mismatch: {best}")
            for candidate in sorted(directory.glob("*.pt")):
                recovery.write(candidate, f"{directory.name}/{candidate.name}")
            if directory.name.startswith("continuation_"):
                buffer = BytesIO()
                torch.save(dict(model=checkpoint["model"], epoch=checkpoint["epoch"]), buffer)
                data = buffer.getvalue()
                name = f"{directory.name}/best.pt"
                models.writestr(name, data)
                records.append(dict(entry=name, sha256=fingerprint(data), original_sha256=raw, epoch=checkpoint["epoch"]))
    if len(records) != 9:
        raise ValueError("Unexpected matched inference checkpoint count")
    with ZipFile(path) as models, ZipFile(training_archive) as recovery:
        for row in records:
            if fingerprint(models.read(row["entry"])) != row["sha256"]:
                raise ValueError("Inference archive read-back mismatch")
            original = recovery.read(row["entry"])
            if fingerprint(original) != row["original_sha256"]:
                raise ValueError("Training archive read-back mismatch")
            raw_weights = torch.load(BytesIO(original), weights_only=True, map_location="cpu")["model"]
            clean_weights = torch.load(BytesIO(models.read(row["entry"])), weights_only=True, map_location="cpu")["model"]
            if raw_weights.keys() != clean_weights.keys() or any(not torch.equal(w, clean_weights[k]) for k, w in raw_weights.items()):
                raise ValueError("Inference weights changed in transfer")
        if recovery.testzip() is not None:
            raise ValueError("Invalid training archive")
    with new(root, "checkpoint_manifest.json") as f:
        json.dump(dict(inference_archive=path.as_posix(), inference_sha256=fingerprint(path.read_bytes()),
                       local_training_archive=training_archive.as_posix(),
                       local_training_sha256=fingerprint(training_archive.read_bytes()),
                       checkpoints=records), f, indent=2)
        f.write("\n")


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument("--root", type=Path, required=True)
    arg.add_argument("--training-archive", type=Path, required=True)
    args = arg.parse_args()
    bundle(args.root, args.training_archive)


if __name__ == "__main__":
    main()
