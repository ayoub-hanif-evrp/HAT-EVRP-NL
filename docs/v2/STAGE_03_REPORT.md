# Stage 3 development study

**Gate outcome: FAIL after the single predeclared correction.** Stage 4 remains locked.

The Stage 3 operational design was frozen at `4b9b43f`. The learned implementation and archived independent targets were committed at `03b5774` before model comparison. The original Stage 2 gate thresholds are in `configs/v2/protocol_dev.yaml`. [Stage 3 design](../../configs/v2/stage3_development.json) · [Frozen criteria](../../configs/v2/protocol_dev.yaml)

## Data and methods

Each of the 72 validation instances has a separately seeded B5 target equal to 1.01 times its validated full objective at 12 seconds. Candidate labels use development instances regenerated from the frozen split descriptors and verified against instance hashes. The generator logs early, middle and late classical search states, with a seeded uniform reservoir for each move kind and safe-bound outcome. Each row carries its sampling probability, candidate move, features computed before new solves, exact status and objective change, and the oracle counters and timings. Repeated states, censored labels and bound-rejected strata remain in the raw evidence. [Target journal](../../results/v2/stage3/targets/target_runs.jsonl)

The target runs used 217.649 summed wall seconds and 48,515 expensive charging solves. The label generator processed 360 training instances and 72 validation instances. It retained 50,911 training and 10,474 validation move outcomes across 1,250 search states, with a further 46 duplicate states logged. Of the retained labels, 43,083 were feasible and 18,302 infeasible. There were no unresolved oracle labels or observed false safe rejections. Labeling took 452.226 s wall and 445.813 s CPU, of which exact offline move-label solves accounted for 26.273 s of wall time. [Label summary](../../results/v2/stage3/labels_verified/label_summary.json) · [State journal](../../results/v2/stage3/labels_verified/state_rows.jsonl) · [Portable labels](../../results/v2/stage3/labels_verified/labels.jsonl.gz)

B6 fits regularized logistic heads for feasibility and joint feasibility/improvement, with a robust log-gain regression on improving rows. L1 uses the same targets in a two-hidden-layer MLP. The score is joint improving probability multiplied by predicted positive gain, with the joint probability capped at the feasible probability. Scaling is fit on training instances. Two validation instances per size/regime cell are used for probability calibration and the remaining four for label diagnostics. The three partitions contain 34,251, 2,176 and 4,971 rank-eligible rows, respectively. The training weight is the inverse inclusion probability capped at 10 before normalization. Search evaluation uses the full development validation grid. Inference consumes portable NumPy weights, and each timed run includes loading its checkpoint.

L2 uses the same MLP with adaptive ranked blocks. Two analytical arms use that identical expansion rule. The fixed-block controls retain the Stage 2 ranking and search methods. A single exact charging evaluator, independently checked incumbent, deterministic perturbation policy and shared customer-order move generator serve all arms. The bound ablation bypasses screening of local-search moves. Ruin repair uses the same feasibility bounds in every arm. Failed prediction falls back to the B4 priority and is logged.

Model fitting produced all seven planned checkpoints in 34.900 s wall and 21.344 s CPU. All B6 heads reached the fixed 150-iteration optimizer limit without a convergence certificate. Probability calibration converged. On the 12 diagnostic states in the high-charging n=80 stratum, both hand-crafted priorities and all fitted models found the best sampled improving move by rank 20. The physics-aware MLP gave a joint-label Brier score of 0.0842–0.0868 across five seeds, compared with 0.1028 for B6 and 0.1014 for the geometry-only MLP. Those scores measure the quality of predictions in the sampled groups. The search gate uses observed end-to-end outcomes. [Fit records](../../results/v2/stage3/models/training.jsonl) · [Ranking and calibration diagnostics](../../results/v2/stage3/models/ranking_diagnostics.json)

## Development acceptance rule

The primary population is the six high-charging n=80 validation instances. Each has two matched search seeds and a common per-instance quality target. The primary time metric charges every missed target the full 12 seconds. Calls to target are compared on common successes and reported with their denominators. The numerical bars are 30% fewer expensive charging solves and 15% lower restricted time to target, with at least the comparator's target attainment. Across paired feasible no-charge and low-charging runs the median relative objective loss may be at most 1%, with feasibility coverage preserved. The paired percentile intervals resample instance IDs while retaining each instance's search and model seeds. This treats the primary data as six instance groups. The reference benchmarks and locked confirmation splits remain outside the stage.

The matrix interleaves methods within each instance, budget and search-seed cell. It ran on a Windows workstation with an Intel Core i7-13700 and about 15.7 GiB of addressable RAM, using one numerical thread for each sequential run. Sampled process telemetry showed a concurrent Python workload, so elapsed-time comparisons describe this local session. The two primary repetitions use different matched search seeds and reflect both timing and trajectory variation. [Hardware and package versions](../../results/v2/stage3/hardware.json) · [Host observations](../../results/v2/stage3/host_observations.jsonl)

## Initial matrix

All 2,064 planned runs returned feasible, independently checked incumbents, including all ablations. Starting objectives agreed across all matched cells. The matrix used 5,368.969 summed run seconds. Of 1,032 execution-capped rows, 532 consumed the full call allowance. The remaining runs retained their actual call counts and wall durations. [Initial gate](../../results/v2/stage3/initial_gate.json) · [Raw matrix](../../results/v2/stage3/matrix/runs.jsonl)

| Method, high-charging n=80 | Target attainment | Mean restricted time (s) |
|---|---:|---:|
| B2, safe-bound exhaustive ordering | 10/12 | 3.149 |
| B4, charging priority | 10/12 | 3.307 |
| B5, geometry ILS | 8/12 | 5.328 |
| B4 with the same adaptive blocks as L2 | 9/12 | 4.496 |
| B6, tabular | 8/12 | 5.425 |
| L1, fixed-block MLP | 40/60 | 5.386 |
| L2, adaptive MLP | 40/60 | 5.186 |

L2 used 27.89% fewer expensive calls than B5 on 40 common successes, with a paired 95% interval from 11.51% to 40.33%. Its restricted time saving was 2.67%, with an interval from −1.17% to 7.49%. Compared with B4 on the same paired observations, L2 used 33.27% more calls on common successes, took 56.84% more restricted time and reached 40 of 60 targets against B4's 50 of 60. The 60 paired observations repeat the matched classical rows across the five model fitting seeds. Compared with charging-prioritized adaptive ILS, L2 used 0.12% more calls and took 15.35% more restricted time. These results show how much of the difference against B5 can arise from the block policy.

Feature construction, model scoring and checkpoint loading together accounted for about 0.81% of L2's primary wall time. With move bounds bypassed, the canonical MLP spent about 32.4% of primary wall time on feature construction and scoring and attained 7 of 12 targets. The geometry-only MLP attained 8 of 12, as did the canonical physics model. The diagnostic Brier improvement did not translate to a clear search advantage. Ordinary-regime median objective changes were zero in the initial comparisons, with full feasibility.

## Corrective run and gate decision

The single correction applied the existing adaptive block policy to B6. It retained the original tabular checkpoint and ran all 156 planned comparisons, with 156 validated incumbents. The adaptive tabular arm reached 8 of 12 primary targets with a mean restricted time of 5.000 s. B4 reached 10 of 12 in 3.307 s, and B2 reached 10 of 12 in 3.149 s. Against B4, the correction used 33.40% more expensive calls on eight common successes and took 51.21% more restricted time. Against B5, it saved 13.10% of calls on seven common successes and 6.16% of restricted time, below both thresholds. The final matrix contains all 2,220 feasible outcomes and 5,702.414 summed comparison seconds. Initial objective checks agreed in all 156 matched validation cells across both matrices. [Correction rows](../../results/v2/stage3/correction/runs.jsonl) · [Final decision and paired intervals](../../results/v2/stage3/final_gate.json)

The development evidence supports retaining the safe-bound classical controls. The highest target attainment and fastest restricted time came from B2, with B3 and B4 close behind. L2's savings against B5 largely vanished once the classical priorities used the same expansion rule. The defensible research output at this gate is a development-only study of the classical controls and the tested learned rankings.

| Training-cost comparison | Median restricted seconds saved per primary instance | Illustrative break-even |
|---|---:|---:|
| L2 vs. B2 | −0.42 s | No positive median saving |
| Adaptive B6 vs. B2 | −0.36 s | No positive median saving |
| Adaptive B6 vs. B5 | 0.0063 s | About 77,600 instances |

The illustrative count divides the observed 487.126 s spent on this label and model study by the paired median saving. It excludes reference generation and search tuning time, and assumes the same observed workload and target mix. The B5 time-saving interval spans zero, and the adaptive tabular method loses against stronger classical controls.

## Independent verification

An independent replay reconstructed all 72 target solutions and 2,220 comparison solutions from their returned customer orders. Every solution passed the physical checks and reproduced its recorded objective exactly. A stratified audit independently rechecked 600 sampled moves, including both retained and safely rejected candidates. It found no feature, eligibility or label differences. The isolated CPU snapshot passed 140 tests and the working checkout passed 151. Compilation, historical oracle sanity and H2 checkpoint loading passed in both environments. [Independent replay](../../results/v2/stage3/independent_audit.json) · [Snapshot smoke](../../results/v2/stage3/smoke_gate_snapshot.log) · [Workspace smoke](../../results/v2/stage3/smoke_windows.log)

The gate decision is tagged `hat-evrp-nl-v2-stage-03-fail`. The portable artifact tag `hat-evrp-nl-v2-stage-03-archive` preserves the exact JSON and JSONL journal bytes referenced by the recorded hashes, including their original line endings.

## Reproduction

Use the locked Stage 1 CPU environment. Choose fresh output directories when replaying a completed run.

```powershell
$stagePython = '.venv-stage1/lock-verified/Scripts/python.exe'
$stage3 = 'results/v2/replay_stage3'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $stagePython -m scripts.experiments.stage3_data --output "$stage3/targets"
& $stagePython -m scripts.experiments.stage3_labels --output "$stage3/labels"
& $stagePython -m scripts.experiments.stage3_train --labels "$stage3/labels" --output "$stage3/models"
& $stagePython -m scripts.experiments.stage3_matrix --targets "$stage3/targets" --models "$stage3/models" --output "$stage3/matrix"
& $stagePython -m scripts.experiments.stage3_evaluate --matrix "$stage3/matrix" --output "$stage3/initial_gate.json"
```

If the initial numerical gate fails, the one predeclared adjustment applies the same adaptive policy to B6 with its existing checkpoint. Record both the initial and final decisions.

```powershell
& $stagePython -m scripts.experiments.stage3_matrix --targets "$stage3/targets" --models "$stage3/models" --output "$stage3/correction" --correction
& $stagePython -m scripts.experiments.stage3_evaluate --matrix "$stage3/matrix" --correction "$stage3/correction" --output "$stage3/final_gate.json"
& $stagePython -m scripts.experiments.stage3_verify --targets "$stage3/targets" --labels "$stage3/labels" --matrix "$stage3/matrix" "$stage3/correction" --output "$stage3/independent_audit.json"
```
