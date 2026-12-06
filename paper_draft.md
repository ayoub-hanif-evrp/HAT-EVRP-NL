# Safe screening and learned move ranking for electric vehicle routing with nonlinear charging

**HAT-EVRP-NL v2 development report**

## Abstract

We measured whether learned move ranking can reduce exact nonlinear charging evaluations and reach a common routing-quality target sooner than classical screening. On nine bounded exhaustive one-step scans, the screened classical implementation matched the final objectives of exhaustive exact evaluation and reduced expensive charging solves from 14,919 to 848. On six high-charging development instances with 80 customers, the adaptive neural ranker saved 27.9% of calls against the selected geometry-prioritized iterated local search and reduced restricted time to target by 2.7%. Against charging-aware local search, it used 33.3% more calls on common successes, took 56.8% longer in restricted time, and attained the target less often. A single preregistered adaptive tabular correction also fell short. The Stage 3 acceptance gate failed. The evidence is limited to development experiments, with official performance, confirmatory generalization, and deployment speed left untested.

## 1. Research question and prior work

When local search changes customer order, the required charging stops and amounts may change. Reoptimizing charging for every candidate can consume a substantial part of the search budget. The study asks whether a learned move ranker can improve the trade-off between routing quality and compute after applying proven analytical screening, caching, and a cheap exact path.

Montoya et al. give the original nonlinear charging formulation and benchmark. Froger et al. study optimal and approximate fixed-route charging and later use cost estimates to prioritize and filter moves in an iterated local search. Kullman et al. supply the fixed-route oracle used here. Learning to Delegate and NeuroLKH provide prior examples of using learned priorities to manage expensive routing search. The contribution tested here is an incremental comparison within a shared nonlinear charging engine. [Montoya et al. (2017)](https://doi.org/10.1016/j.trb.2017.02.004) · [Froger et al. (2019)](https://doi.org/10.1016/j.cor.2018.12.013) · [Froger et al. (2022)](https://doi.org/10.1287/trsc.2021.1111) · [Kullman et al. (2021)](https://doi.org/10.1287/ijoc.2020.1035) · [Literature matrix](docs/v2/LITERATURE_MATRIX.md)

## 2. Problem and search

A homogeneous vehicle fleet serves every customer once. Each route starts at the depot with battery capacity $Q$, returns within a duration limit, and can recharge partially at stations with different piecewise-linear curves. Travel and energy matrices are static, nonnegative and metric. The full objective $Z$ sums travel, service and charging hours over all routes. The official reference convention omits the constant customer-service sum and retains service in the duration constraint. The scope includes unlimited vehicles and station access, with vehicle payload, time windows, queueing, changing traffic and prices outside the model.

For a fixed customer order $r$, let $T(r)$ and $E(r)$ be direct-route travel and energy, $S(r)$ the service time and $P_{\max}$ the fastest available charging slope in Wh/h. The duration lower bound is

$$
L(r) = T(r) + S(r) + \frac{\max(0, E(r)-Q)}{P_{\max}}.
$$

Triangle inequalities make direct travel and energy lower bounds on paths with station insertions. Energy conservation requires at least $\max(0,E(r)-Q)$ Wh of charging, and each Wh takes at least $1/P_{\max}$ h. The implementation handles unavailable charging explicitly, rejects unsupported instances during oracle initialization, and applies a conservative numerical margin. For a local move it compares the sum of lower bounds on replacement routes with the exact duration of affected incumbent routes. The no-charge shortcut returns an exact fixed-route solution when the direct route already meets both constraints. Any charged route returned by the oracle receives an independent physical check. Global customer sequencing remains heuristic. [Mathematical specification](docs/v2/RESEARCH_SPEC.md) · [Oracle audit](docs/v2/ORACLE_MODEL.md)

The matched search arms share a validated insertion start and canonical customer-order neighborhood. B1 exhaustively evaluates the declared move set. B2 adds safe bounds, cache and the exact shortcut. B3 orders by travel delta and B4 uses a charging-aware priority. B5 adds bounded iterated local search with geometry priority. The learned alternatives use either tabular regressions (B6) or a compact MLP (L1). L2 uses the same MLP with adaptive scan blocks. The tabular correction uses those adaptive blocks and the original B6 checkpoint. B3 and B4 also have adaptive controls with the same scan rule. The search ranks surviving moves, evaluates affected routes exactly, checks every accepted incumbent, and returns the best validated solution available within the budget. It records budget-limited scans separately from exhaustive termination. [Development protocol](configs/v2/protocol_dev.yaml) · [Stage 3 settings](configs/v2/stage3_development.json)

## 3. Study design

The Stage 2 pilot ran 594 comparisons, including 18 runs of the frozen historical H2 constructor. A separate exact headroom diagnostic met the predeclared thresholds. B4's top 20 had 25% median relative regret and expensive charging represented 44.14% of elapsed time in the primary stratum. B4 missed only 1.03% of pooled best sampled gain. The two denominators show that the absolute improvement left on the table was small. The independent synthetic sets use distinct seeds and instance fingerprints. The official Montoya files and 40 geographic cases remain preserved for other evaluations. [Stage 2 report](docs/v2/STAGE_02_REPORT.md) · [Dataset provenance](docs/v2/DATA_PROVENANCE.md)

Stage 3 labeled 61,385 candidate moves across 360 training and 72 validation instances. Exact labels cover feasibility, objective change and oracle work. Features use the proposed move and information available before solving its affected routes. Calibration and label diagnostics use separate validation-instance groups. The development search matrix includes both groups. Model fitting produced one tabular checkpoint, five physics-aware MLP fits and one geometry-only fit. Search timing includes model loading and features where applicable, exact evaluation, and independent incumbent checks. The evaluation uses an Intel Core i7-13700 on Windows, with one numerical thread and separate wall and execution caps. A separate Python workload was active during part of the local timing session. [Stage 3 report](docs/v2/STAGE_03_REPORT.md) · [Hardware and software](results/v2/stage3/hardware.json)

For each validation instance the target is 1.01 times a separately measured 12-second B5 objective. The primary population is six high-charging instances with 80 customers. Each has two matched search seeds and the MLP results carry all five fit seeds. A miss contributes 12 seconds to restricted time. Calls to target use the common-success pairs and are shown with their denominators. Paired 95% percentile intervals resample instances with their search and fit seeds intact. The gate required at least 30% fewer expensive calls and 15% lower restricted time against the mandatory comparators, with target coverage preserved and at most 1% median objective loss on ordinary regimes without feasibility loss.

## 4. Development results

### Safe screening

B2 matched B1's final objective to the recorded 10⁻⁷ h tolerance on all nine fixed-incumbent exhaustive scans, across 9,524 possible moves. Both methods improved eight starting solutions and kept one unchanged. The replay compared objective values. B1 used 14,919 expensive fixed-route charging solves and B2 used 848, a **94.3% reduction** for these scans. Because B2 combines safe bounds, caching and the exact shortcut, this comparison measures the combined configuration. The timed B1 ablations switch those mechanisms on in sequence. At 80 customers under high charging, the B1 median was 2,804.5 expensive solves at 3.5 seconds, compared with 2,784.0 with cache, 2,318.5 with cache and the shortcut, and 530.0 in B2. These timed arms perform different amounts of search. The safety audit across 2,808 routes and 2,808 moves found zero false safe rejections. [Fixed-incumbent replay](results/v2/development/screening_replay.csv) · [Timed high-charging pilot](results/v2/development/pilot_high80.csv) · [Safety audit](results/v2/stage2/bounds/summary.json)

### Learned ranking

All 2,220 runs, including the correction, returned feasible incumbents. The table shows the primary 12-second comparison. The 60 observations for each MLP method carry five model fits per matched instance and search-seed pair. Their uncertainty is grouped by the six distinct instances.

| Method | Target attainment | Mean restricted time (s) |
|---|---:|---:|
| B2, safe screening and original move order | 10/12 | 3.149 |
| B4, charging priority | 10/12 | 3.307 |
| B5, geometry-prioritized ILS | 8/12 | 5.328 |
| Adaptive B4 | 9/12 | 4.496 |
| B6, tabular | 8/12 | 5.425 |
| L1, fixed-block MLP | 40/60 | 5.386 |
| L2, adaptive MLP | 40/60 | 5.186 |
| Adaptive B6, corrective run | 8/12 | 5.000 |

![Target attainment and restricted time for the classical and learned methods](results/v2/development/primary_target.png)

L2 used 27.89% fewer expensive calls than B5 on 40 common successes. Its 95% interval was [11.51%, 40.33%]. Its time saving was 2.67% with an interval of [−1.17%, 7.49%]. With the same adaptive policy, B4 reached 45 of 60 paired targets and L2 reached 40. L2 then used 0.12% more calls on common successes and took 15.35% more restricted time. Against nonadaptive B4, L2 used 33.27% more calls on common successes and took 56.84% more restricted time. The adaptive tabular correction used 33.40% more calls and took 51.21% more restricted time than B4, with two fewer target hits out of 12. [All primary method summaries](results/v2/development/primary_methods.csv) · [Paired effects and intervals](results/v2/development/paired_effects.csv) · [Frozen negative decision](results/v2/stage3/final_gate.json)

The archived outcomes also show what happens before the 12-second endpoint and under an execution cap. At the primary execution cap of 1,200 expensive solves and a 24-second wall guard, B4 reached 10/12 targets, B5 reached 7/12, and L2 reached 35/60. Across all sizes and regimes, 574 of 1,110 execution-capped runs reached the ceiling. The other runs used fewer calls because the cap was an upper limit. These descriptive results retain the actual budgets and separate the two run types. [Anytime attainment curve](results/v2/development/primary_attainment_curve.png) · [Underlying event table](results/v2/development/primary_attainment_curve.csv) · [Matched budget strata](results/v2/development/budget_strata.csv)

Model loading, feature construction and scoring accounted for about 0.81% of L2's primary runtime. The geometry-only MLP and the canonical physics MLP each reached 8 of 12 targets. Physics improved the joint-label Brier score, but all ranked methods captured the best sampled move by rank 20 on the 12 high-charging diagnostic states. Bypassing move bounds raised feature and scoring overhead to about 32.4% of primary runtime and reduced target attainment to 7 of 12. Ordinary-regime median objective losses were zero in the initial comparisons. Label construction and model fitting cost 487.126 wall seconds. The adaptive rankers had negative median time savings against B2, which precludes a positive break-even estimate against that control. [Diagnostics, ablations and resource accounting](docs/v2/STAGE_03_REPORT.md)

## 5. Interpretation and limits

The strongest observed savings came from the classical screening configuration in the fixed-incumbent replay. The learned comparison gave a narrower result. Adaptive expansion reduced the cost of finding some improvements relative to fixed-block B5, and a hand-crafted adaptive ordering reproduced most of that advantage. Tested learned policies failed the joint development gate against the strongest controls. The small primary sample, shared training set, local timing environment, and capped tabular optimization limit extrapolation. The official benchmark, size and physics transfer suites, and geographic scenarios remain locked. The 14 unresolved synthetic stress cases carry an unresolved status and remain in the evidence.

Retention of B2 and B4 is justified as a reproducible classical reference for the development setting. Existing charging-aware filtering and route-evaluation work limits a novelty claim based solely on analytical screening. A publishable follow-up would need a distinct mechanism relative to that prior work and a fresh, registered evaluation protocol.

## 6. Reproducibility

The active report can be regenerated from the locked CPU environment and the locally archived experiment artifacts. A separate small B4 example contains concrete station visits and charge amounts with an independent feasibility and objective check. The Stage 3 archive retains raw traces, target provenance, checkpoints, counters, label outcomes and both gate decisions. The v1 tag retains the earlier Cycle-3 and locked BC/RL studies. The final audit documents the tested checkout and which claims are supported by each artifact. [Run commands and archive recovery](README.md) · [Final research audit](docs/v2/FINAL_RESEARCH_AUDIT.md) · [Historical evidence](docs/v2/LEGACY_INDEX.md)
