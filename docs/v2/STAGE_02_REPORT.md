# Stage 2 — Classical search, safe bounds and development protocol

**Gate status: PASS.** The Stage 2 protocol and initial implementation were frozen at `67cd47561e6e0b61e35b25cb034912414f8b12e7` before the pilot and ranking diagnostic. The scientific gate measures whether B4 leaves material ranking headroom on fresh high-charging n=80 development cases. Stage 2 does not fit a model or run the official or confirmation suites.

## Classical implementation and correctness

B1 enumerates distinct exact moves in a common neighborhood. Its two ablations add instance-local caching and the Stage 1 fast path separately. B2 adds the safe duration and improvement bounds. B3 ranks by direct travel delta and B4 by the charging bound with a station-access term. The two B5 arms use the same ILS framework, with bounded scans of ordered moves and seeded ruin-and-regret repair. The pilot chooses their priority under a predeclared paired rule. B0 runs the original H2 constructor in a separate v1 process from a frozen behavior-cloning checkpoint and has its own recorded inference cap. It is a historical reference.

Classical arms obtain exact singleton plans and apply the same greedy insertion choices to initialize. The search keeps the best independently checked incumbent, even when ILS accepts a worsening perturbation for exploration. The soft deadline is checked around noninterruptible solves. A move with two affected routes is committed only after both plans are known and the complete incumbent validates. The B4 station-access term changes priority only. [Mathematical specification](RESEARCH_SPEC.md) · [Frozen protocol](../../configs/v2/protocol_dev.yaml)

The focused suite passed seven tests, including the continuous reference, valid asymmetric metric, two-route delta, move deduplication and deadline behavior. An independently executed audit tested 2,808 routes and 2,808 moves from a separate 27-instance development subset. The audit found zero false safe rejections or unknown oracle states. The move sample had 2,701 certified rejections. [Exact candidate audit](../../results/v2/stage2/bounds/summary.json)

## Data and comparability

The 120 original XMLs and legacy reference CSV stay intact. The numeric snapshot verifies all 60 legacy values against Froger's 2022 supplement, covers 160 and 320 customers, and adds 32 lower reference values from the separately identified Wang special-case author table. The one Wang identifier absent from the official set is retained as an unmatched source row. Exact global status is unknown in this snapshot.

The 851 synthetic cases are generated in distinct bands. All core cases have an independent singleton witness. The unfiltered stress set produced 10 independently validated B5 solutions and retained 14 unresolved draws. The geographic extension has 40 locked Boston and Los Angeles cases crossed with two source-calibrated, engineering-simulated van profiles. Both geographical code paths produce the same point-based descriptor hash. [Data provenance](DATA_PROVENANCE.md) · [Reference snapshot](../../results/v2/stage2/references/references.csv)

The literature review identified prior exact-evaluation screening and lower-bound move priorities in Froger's ILS, learned subproblem selection in Learning to Delegate, and explicit learned candidate-graph restriction in recent routing work. The v2 question concerns the incremental value of learned ranking over strong charging-aware screening measured under matched budgets. [Literature matrix](LITERATURE_MATRIX.md)

## Matched development pilot

The matrix includes 24 fresh synthetic instances at n=20, 40, 80 and 160, two regimes, two wall-clock repetitions and one execution-budget repetition for each of eight classical arms. The frozen H2 constructor adds 18 historical-control runs. Wall-clock arms enforce soft limits of 0.6, 1.5, 3.5 and 5 s. The execution-cap arms retain a soft wall guard at three times these limits. Per-row status, validation, trace, call counters and exclusive timings remain available. The Windows experiment ran single-threaded per method. A background Python process was observed during part of the matrix, so the timing selection is local pilot evidence. [Planned matrix](../../results/v2/stage2/pilot/manifest.json) · [Host observation](../../results/v2/stage2/pilot/host_observation.json)

All 594 planned rows returned validated feasible solutions, using 1,547.907 summed wall seconds. In the execution-budget arm, 148 of 192 runs reached the intended cap, 24 stopped on algorithmic exhaustion and 20 reached the wall guard with fewer calls. All 18 B0 results ran from the archived checkpoint under their separate process cap. [Pilot rows](../../results/v2/stage2/pilot/runs.jsonl) · [Pilot strata](../../results/v2/stage2/pilot/strata.csv)

The preregistered comparison selected **geometry-prioritized ILS as B5**. Both ILS arms achieved 12/12 coverage across paired n=40/80 high-charging wall runs. Charging-prioritized ILS had a mean relative objective 0.1723% above geometry-prioritized ILS over the paired rows. On the n=80 high subset, B4 and B2 had lower median full objectives than either ILS arm. These controls must remain in any later learning comparison under the master plan's strongest-comparator rule. [Selection result](../../results/v2/stage2/pilot/selected_b5.json)

| n=80 high, 3.5 s, six runs per arm | Median full duration (h) | Median expensive solves | Oracle share |
|---|---:|---:|---:|
| B1 | 78.7040 | 2,804.5 | 96.2% |
| B1 with cache | 78.3118 | 2,784.0 | 96.3% |
| B1 with cache and cheap exact path | 78.3118 | 2,318.5 | 93.2% |
| B2 | 73.2267 | 530.0 | 35.7% |
| B3 | 73.2866 | 532.0 | 34.8% |
| B4 | 73.1477 | 533.5 | 31.3% |
| B5 geometry | 74.1960 | 1,082.5 | 45.0% |
| B5 charging | 74.0907 | 1,013.0 | 41.2% |

These are descriptive medians and pooled solver shares. Timed runs can finish different amounts of exact work. The independent audit re-solved and validated all 576 classical pilot incumbents and reproduced every full objective. It matched starting objectives across all 72 strong-control cells. In nine complete n=20 scans from fixed shared incumbents, B1 and B2 matched final objective values to 10⁻⁷ h. Eight scans improved the start and one kept the starting objective. Their expensive execution counts were 14,919 and 848, respectively, across 9,524 possible moves. The archived field `same_best_neighbor` records the objective comparison. [Independent audit](../../results/v2/stage2/independent_audit.json) · [Reconciled screening table](../../results/v2/development/screening_replay.csv) · [Unfiltered stress outcomes](../../results/v2/stage2/stress_runs.jsonl)

## Fresh headroom gate

The predeclared headroom criterion passed. In the high-charging n=80 stratum, all six fresh instances had a sampled improving move and the per-instance median relative regret at B4's top-20 cutoff was **25%**. B5 used **44.14%** of pooled wall time in the expensive oracle on those cases. The required margins were 15% and 30%, respectively. The complete diagnostic covered 48 distinct search states and 3,846 sampled moves with exact outcomes, of which 2,762 were feasible and 1,084 were infeasible. The primary stratum contributed 1,484 labels. Exclusive solver time for the complete diagnostic's offline labels was 4.612 s. [Headroom gate](../../results/v2/stage2/headroom/headroom.json) · [Exact candidate journal](../../results/v2/stage2/headroom/candidate_labels.jsonl)

The absolute gap is small. B4's top 20 captured the best sampled gain at every shared-start state and missed it at three of six post-ILS states. Those misses were 0.0167–0.0898 h each, or about 1–5.4 min. Together they account for 1.03% of summed best available gain across the 12 primary states. At top 40, median relative regret is zero and two sampled late-state misses remain. B4 therefore already captures most of the pooled absolute gain in this pilot. The next research question is whether a learned priority reaches a common solution-quality target sooner, given the small absolute gain left by B4. The fixed Stage 3 call and timing thresholds provide that test.

The locked Windows CPU smoke passed 133 tests in the isolated Stage 2 snapshot and 144 tests in the full working checkout. Stage 2 compilation, the oracle sanity check and historical H2 checkpoint loading passed. [Gate snapshot smoke](../../results/v2/stage2/smoke_gate_snapshot.log) · [Workspace smoke](../../results/v2/stage2/smoke_windows.log)

## Reproduction

Use the Stage 1 lock in the same working directory for the commands below. Keep the frozen experiment artifacts and use fresh output paths for replays.

```powershell
$stagePython = '.venv-stage1/Scripts/python.exe'
$archive = Join-Path $env:TEMP 'hat-evrp-nl-v2-e3e130f/recovery-checkout'
$env:OMP_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'

& $stagePython -m scripts.experiments.build_stage2_splits --output results/v2/replay_stage2/splits
& $stagePython -m scripts.experiments.build_stage2_geography --points results/v2/stage2/geography/source_points.csv --output results/v2/replay_stage2/geography
& $stagePython -m scripts.experiments.build_stage2_references --sources results/v2/stage2/references/source_rows.csv --output results/v2/replay_stage2/references
& $stagePython -m unittest tests.test_stage2_classical -v
& $stagePython -m scripts.experiments.run_stage2 bounds --output results/v2/replay_stage2/bounds
& $stagePython -m scripts.experiments.run_stage2 pilot --archive $archive --output results/v2/replay_stage2/pilot
& $stagePython -m scripts.experiments.run_stage2 headroom --selection results/v2/replay_stage2/pilot/selected_b5.json --output results/v2/replay_stage2/headroom
& $stagePython -m scripts.experiments.audit_stage2 --archive $archive --stage results/v2/replay_stage2 --output results/v2/replay_stage2/audit.json --stress
```

If the archived v1 directory has been cleared, restore a detached checkout from the [verified v1 bundle](LEGACY_INDEX.md) and supply it as `--archive`. Stage 1 establishes the frozen H2 code identity and checkpoint recovery.
