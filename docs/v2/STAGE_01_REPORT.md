# Stage 1 — Baseline recovery, correctness and bottleneck diagnosis

**Stage 1 gate: PASS.** The charging oracle accounts for more than 30% of total optimized runtime at 10, 20, 40 and 80 customers in the charging-intensive regime. The verified gate snapshot is tagged locally as `hat-evrp-nl-v2-stage-01`. Stage 2 remains outside this work session.

## Preservation and cleanup

- Verified the starting revision as `e3e130fd9c4faa2aef214c302e91a4bc131a8656`. Created `hat-evrp-nl-v1-frozen-e3e130f` and `research/oracle-efficient-v2` locally. Recovered all 1,654 tracked paths from a complete verified bundle. Verified the persistent archive copy and independently recovered the 206-file pre-existing working-state snapshot.
- All 120 official XMLs matched the recovered v1 checkout byte-for-byte. The per-file manifest records the SHA-256 of the Windows checkout bytes and of the underlying Git blob so other platforms can account for line endings. The locked official BC/RL evaluation retains all 12,000 rows and its published digest.
- Archived 82 files from the historical KL v1 study after checking the current runner and verifying recovery. Removed 35 bytecode files with matching local sources. The inventory records 130 identical-content groups and retains referenced artifacts and study outputs with independent lineage. Figure-regeneration tests now write to scratch directories to protect canonical figures.
- The inventoried checkout footprint moved from 1,172,038,084 to 1,072,487,298 bytes. The archived or removed files account for 99,564,127 bytes. The Git object-store measurement was 866,443,747 bytes at the cleanup audit. No Git history shrinkage is attributed to the worktree cleanup. The persistent archive contains a 799,258,098-byte bundle and an 8,682,665-byte working snapshot. Workspace environments and new Stage 1 evidence are outside the original-inventory totals. [Cleanup manifest](CLEANUP_MANIFEST.csv) · [Archive inventory and recovery](LEGACY_INDEX.md)

## Correctness and reproducibility

- **Oracle.** Version-checked the `frvcpy==0.1.1` terminal adapter, checked input physics and metrics, added the independently validated exact no-charge path and direct duration rejection, and retained separate feasible, infeasible, timeout and error states. Errors and timeouts do not enter the instance-local cache. A cold cache starts every timed run and retains at most 32,768 route results.
- **Independent reference.** The oracle agreed with separately enumerated station sequences and continuous PWL optimization on 35 tiny fixtures. Both shortcut modes agreed with archived v1 on 288 identical synthetic orderings to the declared 1e-7 h objective tolerance. Audited assumptions and the bounded test domain are documented separately. [Physical and numerical audit](ORACLE_MODEL.md)
- **Legacy replay.** The saved `tc0c10s2cf1` export served all ten customers and reproduced 24.7532504646 h full and 19.7532504646 h travel plus charging. The 5 h difference is customer service. The first comparison picked a distinct locked BC/RL plan. Its failed comparison remains in the evidence.
- **DIMACS.** The archived XML failed official XSD validation and the original Java checker could not read its incomplete machine metadata. The exporter now requires host measurements, records solver CPU milliseconds and independently validates before writing. A fresh export on the same historical smoke instance passes the official XSD and unmodified Java checker. The checker reported 19.753250463751 h travel plus charging, within 8.87e-10 h of the independent simulator. The original historical XML remains intact. [Schema and executable checker evidence](../../results/v2/stage1/correctness/dimacs_checker.json)
- **Environment.** A fresh isolated Windows install from the CPU lock passed dependency checks and the smoke procedure. The final working-checkout runs passed 137 unittest tests and 137 pytest tests with 39 subtests. A clean staged snapshot without the pre-existing decoder changes passed 126 tests, compilation, dataset sanity and the trusted checkpoint load. The restricted shell could not write some temporary fixtures, and those failures were retained before the successful runs with normal temporary-file access. The historical remote job failed at install under Python 3.11. The v2 workflow uses CPython 3.12.10 and a single lock-driven install. The new workflow has no remote run, and no local Linux runtime was available. [Historical GitHub Actions evidence](../../results/v2/stage1/historical_ci.json) · [CPU lock](../../configs/v2/requirements-stage1-cpu.txt) · [Clean gate snapshot transcript](../../results/v2/stage1/smoke_gate_snapshot.log)

## Timed classical search

The frozen matrix contains 104 distinct synthetic instances, covering both region-span regimes with ten seeds each through 160 customers and two each at 320. It crosses two cold-cache arms and two measurement replicates for 416 final rows. The arms use the same randomized-greedy constructor, balanced exact local search and bounded ruin-and-repair. The control disables the new shortcuts and retains caching. The synthetic geography is unfiltered. An unsuccessful construction records failure without inferring that the instance is infeasible.

| Customers | Ordinary optimized solver share | Charging-intensive optimized solver share | Charging-intensive optimized validated solutions |
|---:|---:|---:|---:|
| 10 | 84.5% | 83.4% | 18/20 |
| 20 | 86.8% | 88.4% | 16/20 |
| 40 | 87.0% | 92.1% | 14/20 |
| 80 | 85.1% | 95.5% | 20/20 |
| 160 | 89.2% | 97.3% | 0/20 |
| 320 pilot | 88.8% | 97.7% | 0/4 |

The denominator pools the entire timed run, including oracle initialization and unsuccessful work. Generation time is recorded separately. The numerator is the exclusive elapsed time inside the version-checked `frvcpy` adapter, including graph creation for each solver execution. Per-run times distinguish cache, cheap checks, validation, candidate generation, oracle bookkeeping and remaining search bookkeeping. Local search move enumeration is timed directly. Candidate route materialization inside the local operators stays in search bookkeeping. These classical workloads contain zero model and feature time. Aggregate counters and the exclusive timing sums reconciled for all 416 rows. The run used a single Python process on Windows 11 with a Core i7-13700 and 16 GiB of RAM. Peak process working set observed by Windows sampling was 95,797,248 bytes, including the interpreter and its in-run data. [Measured environment](../../results/v2/stage1/environment_windows.json) · [Timing and counter audit](../../results/v2/stage1/profile/audit.json)

The matrix consumed 718.720 measured solver-workload seconds plus 1.486 s of synthetic instance generation. It returned 312 independently validated solutions, 24 completed attempts without a solution, and 80 construction timeouts. Both modes on 320 and the two charging-intensive arms on 160 reached the construction cap in every replicate. A separately logged, validated singleton-start supplement measured all 48 local-search and repair runs at 160 and 320. It does not enter the gate denominator. The profiling-only probes retained a timeout, a no-solution outcome and a completed three-phase run. The successful profile confirms graph construction and label expansion as major consumers inside the oracle. [Timed strata](../../results/v2/stage1/profile/strata.csv) · [Raw timing ledger](../../results/v2/stage1/profile/runs.jsonl) · [Large phase supplement](../../results/v2/stage1/large_phase_pilot/strata.csv) · [Separate cProfile](../../results/v2/stage1/cprofile_completed_phases/top_functions.txt)

## Reproduction

From the checkout root, create a clean environment and run the smoke procedure. Use a new output directory for each replay.

```powershell
python scripts/stage1_smoke.py --install
$stagePython = '.venv-stage1/Scripts/python.exe'
$archivePath = Join-Path $env:LOCALAPPDATA 'HAT-EVRP-NL/research-archives/e3e130f'
git clone --branch hat-evrp-nl-v1-frozen-e3e130f (Join-Path $archivePath 'hat-evrp-nl-v1.bundle') (Join-Path $env:TEMP 'hat-evrp-v1-replay')
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
& $stagePython -m scripts.experiments.verify_stage1 --archive-checkout (Join-Path $env:TEMP 'hat-evrp-v1-replay') --output results/v2/replay_stage1/correctness
& $stagePython -m scripts.experiments.profile_stage1 --output results/v2/replay_stage1/profile
& $stagePython -m scripts.experiments.profile_stage1_large_phases results/v2/replay_stage1/large_phase_pilot
& $stagePython -m cProfile -o .stage1-scratch/stage1-replay.prof scripts/experiments/profile_stage1.py --profile-only --output results/v2/replay_stage1/cprofile
```

To reproduce the historical objective from a new XML export on equivalent hardware, run the command below with the measured machine values for the execution host. Stage 1 used the local registry clock snapshot and Windows physical core and RAM queries. CPU milliseconds are measured on each run.

```powershell
& $stagePython export_dimacs_xml.py --instance tc0c10s2cf1 --checkpoint checkpoints/H2_n10_seed42_c3.pt --output results/v2/replay_stage1/tc0c10s2cf1.xml --cpu-ghz 2.112 --cores 16 --ram-gb 17.179869184
& scripts/experiments/check_stage1_dimacs.ps1 -Jdk <portable-jdk-directory> -Solution results/v2/replay_stage1/tc0c10s2cf1.xml
```

The checker was compiled from commit `e5a2c2e5eae62310c74d88398d706ea3620c25c1` and run against a copy of the official XML in scratch storage. The portable JDK and checker source are local tooling. [DIMACS checker source](https://github.com/ncabrera10/SolutionChecker_E-VRP/tree/e5a2c2e5eae62310c74d88398d706ea3620c25c1)
