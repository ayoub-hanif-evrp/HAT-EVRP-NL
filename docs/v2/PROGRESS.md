# HAT-EVRP-NL v2 progress ledger

| Stage | Status | Revision | Next action |
|---|---|---|---|
| 1 | PASS | Local gate tag `hat-evrp-nl-v2-stage-01` | Stage 2 gate completed |
| 2 | PASS | Local gate tag `hat-evrp-nl-v2-stage-02` and [stage report](STAGE_02_REPORT.md) | Stage 3 development study completed |
| 3 | FAIL | Local decision tag `hat-evrp-nl-v2-stage-03-fail` and byte-preserving archive tag `hat-evrp-nl-v2-stage-03-archive` | Preserve negative results, classical controls and locked splits |
| 4 | NOT_STARTED | — | Stage 3 gate failed. Confirmation stays locked |
| 5 | PASS | Audited development report at `hat-evrp-nl-v2-development-report-audit1` and [closeout](STAGE_05_REPORT.md) | Archive the negative result. Stage 4 remains closed |

## Stage 1 entries

| Command or action | Inputs | Outputs and evidence | Runtime or deviation |
|---|---|---|---|
| Read all 460 lines of the master plan | `prompts/HAT_EVRP_NL_RESEARCH_AGENT_MASTER_PLAN.md` | Stage 1 requirements and 30% research gate | Completed before changing files |
| `git status --short`, `git branch -av`, `git remote -v`, `git log -6 --oneline`, `git count-objects -vH` | Local checkout | `main` and `bc-rl-v1` at `e3e130f`. Five modified files plus untracked decoder code, tests, documentation, and pilot results | The checkout was already dirty |
| `git tag hat-evrp-nl-v1-frozen-e3e130f e3e130f`; `git switch -c research/oracle-efficient-v2` | Local baseline and user working changes | Local tag and branch | The sandbox required approval to write Git refs. No push |
| Preserve pre-existing working copies and both binary Git diffs | Modified and untracked files plus the ignored DIMACS checker tree | `preexisting-work-verified.zip` under the local external archive directory `hat-evrp-nl-v2-e3e130f`. 206 files. ZIP CRCs, per-file SHA-256, and the captured working diff verified | 8,682,665 bytes, SHA-256 `46f842e43575a9b657048269b8e3db3bd064643985808fa3b875be5b2c860386` |
| Attempt isolated Windows install from PyPI and the PyTorch CPU index | Python 3.12.10, repository pins | Package indexes yielded no usable candidates under the network-restricted shell | Retry with locally cached wheels |
| `git bundle verify` and clone the v1 tag from the bundle | Verified baseline branches and local tag | `hat-evrp-nl-v1.bundle` and detached recovery checkout at `e3e130f` | Verified complete Git history and recovered all 1,654 tracked paths |
| Fresh Windows venv install, CPU wheel first and pinned requirements second | CPython 3.12.10, PyPI and official PyTorch CPU index | PyTorch 2.14.0+cpu, measured lock in `configs/v2/requirements-stage1-cpu.txt`; pip check clean | Escalated package retrieval succeeded. Cache-only fallback lacked required wheels |
| Inspect GitHub Actions run `40226221861`, job `121268053467` | Authenticated job list and log | `results/v2/stage1/historical_ci.json` | Install failed on Python 3.11 and NumPy 2.5.3. Syntax, tests and sanity skipped remotely |
| `python -m unittest tests.test_stage1_oracle -v` | Analytical fixtures and independent continuous station-interleaving reference | 35 tested instances, including 24 deterministic stress fixtures | Initial manual full-charge fixture expected 2.65 h; corrected arithmetic to 2.75 h after inspecting the charge at each visit |
| `python -m scripts.experiments.verify_stage1 --archive-checkout <v1-checkout> --output results/v2/stage1/correctness` | 120 official XMLs, the saved legacy XML, 288 fresh synthetic orderings | Published raw replay, per-file hashes and route-by-route comparison | Initial BC/RL comparator referred to a different route plan. Preserved first attempt and compared the export with the charging study that matches its decomposition |
| `python -m pytest -q -p no:cacheprovider` with the host's existing environment | Existing suites before smoke scratch fix | 128 passed and 3 temporary-file permission failures | All three failures involved Windows sandbox access to the default temp directory. Final checks use a workspace scratch directory |
| `python -m scripts.experiments.profile_stage1 --output results/v2/stage1/profile` | Stage 1 CPU environment and frozen 416-row matrix | Raw rows, strata, memory samples and counter audit | 718.720 s timed work, 312 feasible, 80 timeouts, 24 no solution. Research feasibility gate passes |
| `python -m scripts.experiments.profile_stage1_large_phases results/v2/stage1/large_phase_pilot` | Same 160/320 instances with checked singleton starts | 48 completed and independently checked search runs | Supplement excluded from original gate ratio |
| `python -m cProfile` on separate runs | n=80 synthetic, first profile seed and one original feasible seed | Two unsuccessful profiler traces and one completed three-phase attribution trace | Measured ratios use the unprofiled matrix |
| `python -m scripts.experiments.inventory_stage1 --archive <verified-archive> --apply` | Verified frozen tag, cloned recovery checkout, archived working-state files | `CLEANUP_MANIFEST.csv`, path-import graph, storage audit | Archived 82 closed-study files and removed 35 bytecode caches |
| `python scripts/stage1_smoke.py --install --environment .venv-stage1/lock-verified` | Fresh CPU lock and archived trusted checkpoint | Installation log and historical smoke | 177.955 s. Final smoke after export and test-scratch fixes 26.588 s. Pytest 137 passes and 39 subtests in 29.37 s |
| Validate saved XMLs with official schema and run `scripts/experiments/check_stage1_dimacs.ps1` | Unmodified DIMACS XSD and Java checker, legacy and fresh export | Legacy errors kept alongside fresh feasibility and objective reports | Fresh XML valid. Independent Java objective differs by 8.87e-10 h |
| `git checkout-index --all --prefix=<scratch-checkout>`; `python scripts/stage1_smoke.py` | Staged Stage 1 snapshot without unrelated pre-existing decoder changes | `results/v2/stage1/smoke_gate_snapshot.log` | 126 tests pass in 20.371 s. Compilation, sanity and checkpoint load pass. Total smoke 28.121 s |
| Compare current source and pre-existing file hashes against the timing manifest and durable working backup | 5 timing-source files, 206 backed-up working files | All timed workload files match. Existing working files match except the deliberately integrated workflow and constructor changes | Stage 1 gate confirmed. Historical datasets, export and figures remain byte-identical in Git |

See [Stage 1 report](STAGE_01_REPORT.md) for gate evidence and reproduction commands.

## Stage 2 entries

| Command or action | Inputs | Outputs and evidence | Runtime or deviation |
|---|---|---|---|
| Freeze the protocol, hypothesis, code and split manifests locally | Stage 1 gate and stable user checkout | `67cd47561e6e0b61e35b25cb034912414f8b12e7` and `configs/v2/protocol_dev.yaml` | No official benchmark solves and no model fitting |
| `python -m scripts.experiments.build_stage2_splits --output results/v2/stage2/splits` | Versioned synthetic descriptors and seed bands | 851 instances, all conditioning attempts, 14 unresolved stress draws | Reported generation times by split in manifest |
| `python -m unittest tests.test_stage2_classical -v` | Tiny continuous references, directed metric, move coverage, deadline and deterministic-start contracts | Seven focused regression tests passed | 0.176 s |
| `python -m scripts.experiments.run_stage2 bounds --output results/v2/stage2/bounds` | Separate fresh 27-case audit subset | 2,808 route labels, 2,808 move labels, 2,701 safe rejections | 5.395 s, zero false safe rejections or unknown oracle statuses |
| `python -m scripts.experiments.build_stage2_geography` twice with raw sources and the archived points | 2026 Census Places, DOE AFDC public CCS points, Renault and Ford manufacturer data | 40 locked, witnessed geographic cases and both curve calibrations | Byte-identical scenario manifests. Pipe-delimited Gazetteer schema recognized after initial parser error |
| `python -m scripts.experiments.build_stage2_references --sources results/v2/stage2/references/source_rows.csv --output results/v2/stage2/references` | Froger supplement Tables 3–4 and Wang author copy Tables C1–C2 | All 120 reference values, legacy audit, explicit Wang mismatch | Published 60 values all matched; 32 verified later improvements |
| `python -m scripts.experiments.run_stage2 pilot` | 24 matched development instances and the archived H2 checkpoint | 594/594 validated runs including all 18 H2 rows. Geometry priority selected for B5 | 1,547.907 summed wall seconds. A background process was observed during part of the matrix |
| `python -m scripts.experiments.run_stage2 headroom` | 24 fresh instances at two search states and the frozen B5 selection | 3,846 exact labels. At n=80 high, 25% median regret at top 20 and 44.14% oracle share. Six of six cases had positive exact gain | Gate passes. 4.612 exclusive label-solver seconds. Pooled absolute gain missed was 1.03% |
| `python -m scripts.experiments.audit_stage2 --stress` | Frozen pilot rows, raw labels, official inventory and historical seed records | 576 exact incumbent replays and nine exhaustive one-step controls. The stress split has 10 feasible and 14 unresolved cases | 7.578 s for the replay audit and 42.284 summed wall seconds for stress |
| Stage 1 lock smoke and Stage 2 compilation on the workspace and isolated gate snapshot | Locked Python 3.12 CPU environment | 144 workspace tests and 133 gate snapshot tests. Compilation, oracle sanity and frozen checkpoint loading passed in both | 29.895 s workspace smoke and 39.413 s snapshot verification. The first snapshot path exceeded the Windows bytecode path limit. A shorter temporary path resolved it |

See the [Stage 2 report](STAGE_02_REPORT.md) for measurements, limitations and reproduction commands.

## Stage 3 entries

| Command or action | Inputs | Outputs and evidence | Runtime or deviation |
|---|---|---|---|
| Freeze the Stage 3 operational protocol | Stage 2 gate, frozen development criteria and selected B5 geometry control | `configs/v2/stage3_development.json` | No locked cases or learned outputs used |
| `python -m scripts.experiments.stage3_data --output results/v2/stage3/targets` | 72 Stage 2 validation descriptors and the selected B5 priority | 72 frozen B5 target values, underlying runs and SHA-256 verifier | 217.649 summed wall seconds, 48,515 expensive solves. Separate target seeds and 12 s soft limit per instance |
| `python -m unittest tests.test_stage3_ranking -v` | Locked CPU environment | Six focused tests passed, including feature leakage, fallback, independent validation and expansion | 0.105 s |
| `python -m scripts.experiments.stage3_labels --output results/v2/stage3/labels_verified` | 360 training and 72 validation instances, with two fixed classical sampling policies | 61,385 exact outcomes in 1,250 distinct states, 46 duplicate states logged, zero unknown labels or false safe rejections | 452.226 s wall, 445.813 s CPU, 26.273 exclusive label solver seconds |
| `python -m scripts.experiments.stage3_train --labels results/v2/stage3/labels_verified --output results/v2/stage3/models` | Separate train, calibration and diagnostic instance groups | One B6 checkpoint, five L1 checkpoints, one geometry ablation and complete diagnostic tables | 34.900 s wall and 21.344 s CPU |
| `python -m scripts.experiments.stage3_matrix --targets results/v2/stage3/targets --models results/v2/stage3/models --output results/v2/stage3/matrix` | Fixed search protocol, same validation descriptors, frozen target and model hashes | All 2,064 planned runs returned validated incumbents. No learned arm passed | 5,368.969 summed run seconds |
| `python -m scripts.experiments.stage3_matrix --correction` and `stage3_evaluate` | Predeclared B6 adaptive variant, same checkpoint and matched budgets | All 156 correction runs returned validated incumbents. The final decision remained FAIL | 333.445 summed run seconds. The first evaluator stopped on JSON serialization. A type conversion resolved it without changing the calculations |
| `python -m scripts.experiments.stage3_verify` | All 72 targets and 2,220 comparison runs, plus a deterministic stratified sample of 600 labels | 2,292 incumbent replays reproduced the objectives exactly. All sampled features and labels agreed | 6.304 s |
| Stage 1 lock smoke and Stage 3 compilation | Isolated gate snapshot and full working checkout | 140 snapshot tests and 151 workspace tests passed. Compilation, historical oracle sanity and H2 loading passed | 41.764 s snapshot and 30.141 s workspace |
| Verify journal and artifact digests in Git | Completed Stage 3 artifacts | Byte-preserving archive keeps manifest hashes independent of checkout newline conventions | The gate commit retained its original tag |

See the [Stage 3 report](STAGE_03_REPORT.md) for paired estimates, uncertainty, raw evidence and reproduction commands.

## Stage 5 development-only closeout

| Command or action | Inputs | Outputs and evidence | Runtime or deviation |
|---|---|---|---|
| Rewrite the active manuscript and README | Stage 1–3 frozen evidence and prior work | [Development report](../../paper_draft.md), [README](../../README.md) and [final audit](FINAL_RESEARCH_AUDIT.md) | Stage 4 confirmation remains locked |
| `python -m scripts.experiments.report_development --output results/v2/development` | Tagged Stage 3 matrix and independent Stage 2 scans | Four canonical tables, figure and checksums | All paired point estimates independently reconciled |
| Verify artifacts in a clean Windows snapshot | Locked CPU environment, verified report generator and checked synthetic example | 140 tests passed. All seven regenerated artifacts matched byte-for-byte | 26.413 s. The first attempt exposed a Git newline-dependent protocol digest in the reporting index |
| Recover and check archived evidence | Git bundle and raw Stage 3 tag | Historic v1 objective independently replayed. 13 Stage 3 artifact digests, 120 official XML files and 25 pre-existing working files checked | No official scoring campaign |
| Remove verified ignored bytecode | Three directories containing only regenerable Python bytecode | 8,980 cache files removed, 205,443,570 bytes | Historical data, local environment and user work retained |
| Review screening claims and reconstruct the decision from raw evidence | Nine Stage 2 scans, 72 fixed targets and all 2,220 Stage 3 comparison rows | Objectives match on nine scans, eight improving. Both gate decisions and paired intervals independently reproduced. Added budget and anytime artifacts | Reporting-only audit of existing development runs |
| Clean Windows smoke and archive replays | Audited reporting code, original CPU lock and unchanged Stage 3 journals and labels | 144 tests, ten matched report and example files, both gate outputs matched, 2,292 replayed solutions and 600 labels | 55.496 s |
