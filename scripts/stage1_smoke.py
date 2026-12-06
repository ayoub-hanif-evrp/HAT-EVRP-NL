"""Install the Stage 1 CPU environment on request and exercise the repository."""

from argparse import ArgumentParser
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="install into an isolated environment first")
    parser.add_argument("--environment", type=Path, default=ROOT / ".venv-stage1")
    args = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Stage 1 is frozen to CPython 3.12")
    scratch = ROOT / ".stage1-scratch"
    scratch.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               MPLBACKEND="Agg", PYTHONPYCACHEPREFIX=str(scratch / "pycache"))

    def run(*argv):
        display = [str(arg).replace(str(ROOT), ".") for arg in argv]
        if display[0] == sys.executable:
            display[0] = "python"
        print(subprocess.list2cmdline(display), flush=True)
        subprocess.run(argv, check=True, cwd=ROOT, env=env)

    python = sys.executable
    if args.install:
        destination = args.environment.resolve()
        run(python, "-m", "venv", "--without-pip", str(destination))
        target = destination / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run(python, "-m", "pip", "--python", str(target), "install", "-r", "configs/v2/requirements-stage1-cpu.txt")
        run(python, "-m", "pip", "--python", str(target), "check")
        python = str(target)
    modules = ["artifact_io.py", "bc_rl.py", "charging.py", "charging_surrogates.py", "data.py",
               "evaluate.py", "export_dimacs_xml.py", "model.py", "solver.py", "solver_ls.py", "train.py",
               "evrp_v2", "scripts", "tests"]
    if (ROOT / "search").is_dir():
        modules.append("search")
    run(python, "-m", "compileall", "-q", *modules)
    # Use a scratch directory in the checkout for tests that exercise temp-file writes.
    run(python, "-c", "import tempfile, unittest; tempfile.tempdir = '.stage1-scratch'; unittest.main(module=None)",
        "discover", "-s", "tests", "-p", "test_*.py", "-q")
    run(python, "evaluate.py", "--mode", "sanity", "--data", "dataset")
    run(python, "-c", "from pathlib import Path; from train import load_policy; "
        "p = Path('results/raw/bc_rl_full_v1/runs/H2_seed42/bc_best.pt'); load_policy(p); print(p)")


if __name__ == "__main__":
    main()
