# HAT-EVRP-NL v2

This repository contains a development study of classical screening and learned move ranking for electric vehicle routing with nonlinear charging. The model uses static travel, a homogeneous vehicle fleet, and partial charging on station-specific curves. `frvcpy` solves charging at a fixed customer order. The search checks the resulting routes independently for feasibility.

**Result.** The learned methods failed the preregistered development gate after one corrective run. The official and confirmatory benchmarks remain locked. In nine exhaustive one-step comparisons, the screened classical method B2 matched B1's final objective and reduced expensive charging solves from 14,919 to 848. On six high-charging development instances with 80 customers, B2 and B4 reached 10 of 12 primary targets. The adaptive neural ranker reached 40 of 60 across five fitted models. [Development report](paper_draft.md) · [Final audit](docs/v2/FINAL_RESEARCH_AUDIT.md)

## Install and run a checked example

Use Python 3.12. The Windows CPU lock was exercised on Python 3.12.10. From the repository root:

```powershell
python scripts/stage1_smoke.py --install
$stagePython = '.venv-stage1/Scripts/python.exe'
& $stagePython -m scripts.experiments.report_development --example results/v2/replay_development/example_b4.json
```

The smoke runner installs the [CPU lock](configs/v2/requirements-stage1-cpu.txt), runs the tests and checks a trusted archived checkpoint already in the repository. The B4 example needs no model download. It returns customer orders, charging stops and amounts, and the independently checked objective. [Saved example](results/v2/development/example_b4.json)

Use full duration in hours for the development study, including travel, service and charging. Literature-compatible duration excludes the constant customer-service sum. Route duration limits still include service. [Mathematical model](docs/v2/RESEARCH_SPEC.md)

## Regenerate the development results

```powershell
& $stagePython -m scripts.experiments.report_development --output results/v2/replay_development
```

The command verifies the 72 frozen quality targets and both archived matrices. It independently rebuilds the paired effects, bootstrap intervals, and gate decisions, then generates tables and figures from the stored traces. Use a fresh directory for each report replay. The command performs no benchmark optimization. [Stage 1](docs/v2/STAGE_01_REPORT.md) · [Stage 2](docs/v2/STAGE_02_REPORT.md) · [Stage 3](docs/v2/STAGE_03_REPORT.md) · [Checksums and provenance](results/v2/development/summary.json)

| Location | Contents |
|---|---|
| [`evrp_v2/`](evrp_v2) | Customer-order moves, mathematical screening, exact search and learned ordering |
| [`configs/v2/`](configs/v2) | CPU lock, frozen development criteria and confirmatory skeleton |
| [`results/v2/`](results/v2) | Raw timing and feasibility logs, target traces, checkpoints and report artifacts |
| [`docs/v2/`](docs/v2) | Stage reports, source register, data provenance, decisions and final audit |
| [`dataset/`](dataset) | All 120 original Montoya files |

## Recover the archives

The byte-preserving raw development tag is `hat-evrp-nl-v2-stage-03-archive` at `95e07f7d101f04bb55f58061be03c63f67d1006e`. Its main journals are checked against their recorded SHA-256 digests. The original report is tagged `hat-evrp-nl-v2-development-report`. The audited revision is tagged `hat-evrp-nl-v2-development-report-audit1`. To inspect the raw snapshot in a separate directory:

```powershell
git worktree add --detach ../hat-evrp-nl-stage3 hat-evrp-nl-v2-stage-03-archive
```

The historical Cycle-3 and locked v1 behavior cloning and REINFORCE studies are separate results under `hat-evrp-nl-v1-frozen-e3e130f` at `e3e130fd9c4faa2aef214c302e91a4bc131a8656`. The legacy index documents bundle verification, retrieval, the historical manuscript, saved checkpoints and original commands. [Historical archive](docs/v2/LEGACY_INDEX.md)

The primary timing result comes from six development instances and one Windows host. A concurrent process was observed during timing. The tested search is heuristic at the routing level, and generalization to new charging curves, larger instances and geography remains untested. See the final audit for claim-by-claim scope.

The project inherits its benchmark from Montoya et al. and uses the published `frvcpy` implementation. The repository has no declared project license. Distribution terms for the benchmark and other third-party materials are indexed alongside source provenance. [Benchmark](https://doi.org/10.1016/j.trb.2017.02.004) · [Fixed-route solver](https://doi.org/10.1287/ijoc.2020.1035) · [Data provenance](docs/v2/DATA_PROVENANCE.md)
