"""Inventory the original checkout and identify recoverable generated duplicates."""

from argparse import ArgumentParser
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[2]
TAG = "hat-evrp-nl-v1-frozen-e3e130f"
TEXT = {".py", ".md", ".yaml", ".yml", ".json", ".txt", ".tex", ".rst"}
ARCHIVED_STUDY = "results/raw/bc_rl_kl_v1/"


def leaf_files(path):
    return (p for p in path.rglob("*") if p.is_file())


def file_sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def links(paths):
    paths = tuple(paths)
    names = defaultdict(set)
    importers = defaultdict(set)
    modules = {path.removesuffix(".py").replace("/", "."): path for path in paths if path.endswith(".py")}
    entries = []
    for relative in paths:
        path = ROOT / relative
        if path.suffix not in TEXT:
            continue
        content = path.read_text(encoding="utf-8", errors="replace")
        for item in set(re.findall(r"[\w./-]+\.[a-zA-Z0-9]{1,8}", content)):
            names[item.rsplit("/", 1)[-1]].add(relative)
        if path.suffix != ".py":
            continue
        try:
            tree = ast.parse(content)
        except SyntaxError:
            continue
        packages = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                packages.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                packages.add(node.module)
                packages.update(f"{node.module}.{alias.name}" for alias in node.names)
        for name in packages:
            if name in modules:
                importers[modules[name]].add(relative)
        is_entry = any(isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                       and isinstance(node.test.left, ast.Name) and node.test.left.id == "__name__"
                       for node in tree.body)
        entries.append((relative, is_entry, sorted(packages)))
    return names, importers, entries


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="directory containing the verified archive")
    parser.add_argument("--apply", action="store_true", help="remove only verified duplicate exports and bytecode")
    args = parser.parse_args()
    archive = args.archive
    recovered = archive / "recovery-checkout"
    tag_paths = subprocess.check_output(
        ["git", "ls-tree", "-rz", "--name-only", TAG], cwd=ROOT
    ).decode().strip("\0").split("\0")
    with zipfile.ZipFile(archive / "preexisting-work-verified.zip") as handle:
        preserved = json.loads(handle.read("files.json"))
    names, importers, entries = links(path for path in set(tag_paths) | preserved.keys()
                                     if (ROOT / path).is_file())
    directories = (ROOT, ROOT / "search", ROOT / "scripts", ROOT / "tests")
    bytecode = sorted({p for directory in directories if directory.is_dir()
                       for cache in (directory.glob("__pycache__") if directory == ROOT
                                     else directory.rglob("__pycache__"))
                       for p in cache.glob("*.pyc") if p.is_file()})
    recorded = []
    for relative in sorted(set(tag_paths) | preserved.keys()):
        file = ROOT / relative
        baseline = recovered / relative
        if relative in preserved:
            original = preserved[relative]
            digest, size = original["sha256"], original["bytes"]
            recovery = f"preexisting-work-verified.zip#working/{relative}"
            classification = "ACTIVE" if not relative.startswith(("tools/", "results/")) else "ARCHIVE"
            rationale = "Preserved pre-existing workspace evidence or changes"
        else:
            if not baseline.is_file():
                raise ValueError(f"Archived path missing: {relative}")
            digest, size = file_sha(baseline), baseline.stat().st_size
            recovery = f"{TAG}:{relative}"
            classification = "LEGACY_REPRODUCIBLE" if relative.startswith(
                ("results/", "checkpoints/", "docs/", "scripts/experiments/", "scripts/reporting/", "paper_draft")
            ) else "ACTIVE"
            rationale = "Tracked historical evidence and dependencies" if classification == "LEGACY_REPRODUCIBLE" else "Current code, tests, or original benchmark input"
        refs = (names[file.name] | importers[relative]) - {relative}
        recorded.append({
            "original_path": relative, "size_bytes": size, "type": file.suffix or "file",
            "sha256": digest, "references_imports": ";".join(sorted(refs)),
            "classification": classification, "proposed_action": "retain", "recovery_location": recovery,
            "rationale": rationale, "status": "KEPT" if file.is_file() else "ARCHIVED",
        })
    groups = defaultdict(list)
    for row in recorded:
        if row["size_bytes"]:
            groups[row["sha256"]].append(row["original_path"])
    for row in recorded:
        relative = row["original_path"]
        duplicates = set(groups[row["sha256"]]) - {relative}
        canonical = sorted(path for path in duplicates if path.startswith(("results/final/", "results/tables/")))
        orphan_export = relative.startswith("results/raw/") and Path(relative).suffix in {".png", ".pdf", ".svg"}
        if relative.startswith(ARCHIVED_STUDY) and relative not in preserved:
            row.update(classification="ARCHIVE", proposed_action="archive frozen KL v1 study",
                       rationale="Closed historical study. Current KL driver targets bc_rl_kl_v2; use v1 tag for replay.")
        elif canonical and orphan_export and not row["references_imports"]:
            row.update(classification="DUPLICATE_VERIFIED", proposed_action="archive redundant generated export",
                       rationale=f"Byte-identical to {canonical[0]} with no discovered file references")
        else:
            continue
        file = ROOT / relative
        if args.apply and file.is_file():
            if not file.resolve().parent.is_relative_to(ROOT) or file_sha(file) != row["sha256"]:
                raise ValueError(f"Refusing to remove a changed or out-of-workspace file: {relative}")
            file.unlink()
            row["status"] = "ARCHIVED"
    for file in bytecode:
        relative = file.relative_to(ROOT).as_posix()
        source = file.parent.parent / (file.name.split(".cpython-", 1)[0] + ".py")
        if not source.is_file() or not file.resolve().parent.is_relative_to(ROOT):
            continue
        recorded.append({
            "original_path": relative, "size_bytes": file.stat().st_size, "type": ".pyc",
            "sha256": file_sha(file), "references_imports": source.relative_to(ROOT).as_posix(),
            "classification": "GENERATED", "proposed_action": "remove reproducible bytecode",
            "recovery_location": "Regenerate with python -m compileall",
            "rationale": "Python bytecode with an available source file",
            "status": "REMOVED" if args.apply else "KEPT",
        })
        if args.apply:
            file.unlink()
    docs = ROOT / "docs/v2"
    with (docs / "CLEANUP_MANIFEST.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(recorded[0]))
        writer.writeheader()
        writer.writerows(recorded)
    evidence = ROOT / "results/v2/stage1"
    with (evidence / "import_graph.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("path", "main_guard", "imports"))
        writer.writerows((relative, entry, ";".join(packages)) for relative, entry, packages in sorted(entries))
    summary = {
        "baseline_paths": len(tag_paths),
        "inventory_bytes_before": sum(row["size_bytes"] for row in recorded),
        "inventory_bytes_after": sum((ROOT / row["original_path"]).stat().st_size
                                     for row in recorded if (ROOT / row["original_path"]).is_file()),
        "archived_or_removed_bytes": sum(row["size_bytes"] for row in recorded
                                         if row["status"] in {"ARCHIVED", "REMOVED"}),
        "archive_bundle_bytes": (archive / "hat-evrp-nl-v1.bundle").stat().st_size,
        "dirty_snapshot_bytes": (archive / "preexisting-work-verified.zip").stat().st_size,
        "git_object_store_bytes": sum(path.stat().st_size for path in leaf_files(ROOT / ".git/objects")),
        "counts": dict(Counter(row["classification"] for row in recorded)),
        "actions": dict(Counter(row["status"] for row in recorded)),
        "duplicate_groups": sum(len(group) > 1 for group in groups.values()),
    }
    (evidence / "inventory_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
