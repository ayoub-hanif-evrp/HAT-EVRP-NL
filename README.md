# RF-NCO research project

The coordinated reassignment study certified the minimum vehicle changes for all 36 saved failures. Exact analytical repair beat the complete relocate/swap neighborhood on 15 of 64 common incumbents. The frozen learned policies failed the matched comparison. [Research report](docs/coordinated_repair_report.md)

BRF-NI studies flexible neural insertion with forward and backward charging resources on the verified V4 problem. The development campaign improved on the frozen append-only policy, while the strong classical and matched neural comparisons left independent confirmation locked. [Progress](docs/brf_ni_progress.md) · [Development manuscript](paper/brf_ni_development_report.md)

V4 studied whether learned customer-specific queries of a continuous battery–time frontier help electric vehicle routing under hard time windows and a limited fleet. The [V4 specification](prompts/RF_NCO_V4_RESEARCH_EXECUTION_PROMPT.md), [problem contract](docs/v4_problem_and_gap.md) and [progress ledger](docs/v4_progress.md) preserve the comparator design.

V4 ran all three matched neural policies through training and validation. The frozen primary gate missed, so locked confirmation stayed unopened. [V4 technical manuscript](paper/v4_development_report.md) · [Pilot report](docs/v4_stage3_report.md) · [Reproduction and closeout](docs/v4_stage5_report.md)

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

The CPU learning environment uses a separate lock. Use it to exercise the policy tests and reproduce the corrected development comparison from the saved schedules.

```powershell
.\.venv\Scripts\python.exe -m pip install -r configs/v3/requirements-learning-cpu.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\rf-nco.exe smoke --learning-dependency
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_v4_policy.py -q
.\.venv\Scripts\python.exe -m experiments.v4_pilot_report --scope cpu --root results/v4/stage3 --prefix corrected_ --output reproduced-v4
```

## Research records

- [V4 data and difficulty](docs/v4_stage1_report.md), [exact transition validation](docs/v4_stage2_report.md) and [decisions](docs/v4_decision_log.md)
- [V4 fitted weights](results/v4/stage3/checkpoint_manifest.json) and [experiment manifest](results/v4/stage3/run_manifest.json)
- [V3 development report](paper/development_report.md) and [historical recovery](docs/v4_archive.md). The preceding nonlearning study is reproducible at `6f29f0f7f10d7e17474cebd4cf1115e41b5d78ae`.

Original Montoya scores use travel plus charging. V4 uses summed travel, service, charging and waiting with a per-vehicle penalty. The [V4 problem and data sources](docs/v4_problem_and_gap.md) document the objective and source attribution.
