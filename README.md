# RF-NCO research project

V4 studies whether learned customer-specific queries of a continuous battery–time frontier help electric vehicle routing under hard time windows and a limited fleet. The active study is defined by the [V4 specification](prompts/RF_NCO_V4_RESEARCH_EXECUTION_PROMPT.md), [problem contract](docs/v4_problem_and_gap.md) and [progress ledger](docs/v4_progress.md).

The preceding V3 nonlearning study is recoverable at `6f29f0f7f10d7e17474cebd4cf1115e41b5d78ae`. [V3 development report](paper/development_report.md) · [Recovery index](docs/v4_archive.md)

## Run the verification

Use Python 3.12. Windows uses `.venv\Scripts\python.exe` and `.venv\Scripts\rf-nco.exe`. Linux and macOS use `.venv/bin/python` and `.venv/bin/rf-nco` where compatible wheels are available.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r configs/v3/requirements-core.txt
.\.venv\Scripts\python.exe -m pip install --no-deps --no-build-isolation .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\rf-nco.exe smoke
.\.venv\Scripts\rf-nco.exe smoke-frontier
.\.venv\Scripts\rf-nco.exe verify-montoya dataset/montoya-et-al-2017
```

The optional CPU tensor smoke test uses the separate lock and exercises a forward and backward pass. It complements the independently validated routing smoke.

```powershell
.\.venv\Scripts\python.exe -m pip install -r configs/v3/requirements-learning-cpu.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\rf-nco.exe smoke --learning-dependency
```

## Research records

- [Problem definition and proofs](docs/problem.md)
- [Prior-art matrix](docs/literature_matrix.md) and [research gap](docs/research_gap.md)
- [Data provenance and frozen splits](docs/data_provenance.md)
- [Stage 1 report](docs/stage_01_report.md) and [decision log](docs/DECISIONS.md)
- [Continuous frontier proof](docs/frontier_math.md), [Stage 2 report](docs/stage_02_report.md) and [final review](docs/final_review.md)
- [Independent closeout audit](results/v3/stage5/independent_audit.json) and [reproduction commands](paper/reproducibility.md)
- [Historical archive and recovery](archive_manifest.json)

On the recorded Python version, reproduce the input descriptors and development exposure audit into new output directories.

```powershell
.\.venv\Scripts\python.exe -m experiments.build_data_v3 --output .rf-nco-scratch/replay-data
.\.venv\Scripts\python.exe -m experiments.stage1_audit --manifests .rf-nco-scratch/replay-data exposure --output .rf-nco-scratch/replay-exposure
```

The confirmation protocol controls access to labels and objectives for locked suites. Original Montoya scoring uses travel plus charging. The primary objective also records service and adds the frozen per-vehicle penalty. See the data provenance for attribution and source terms.
