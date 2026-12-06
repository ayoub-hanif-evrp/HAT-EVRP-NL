# HAT-EVRP-NL v2 — Research and Implementation Master Prompt

**For:** Autonomous coding/research agent (Cursor, Codex, Claude Code or equivalent)  
**Repository:** https://github.com/ayoub-hanif-evrp/HAT-EVRP-NL  
**Review basis:** historical `main` HEAD `e3e130fd9c4faa2aef214c302e91a4bc131a8656` (25 October 2026); verify actual HEAD at execution.  
**Plan date:** 4 December 2026  
**Working paper title (provisional):** *Oracle-Efficient Learning-Guided Search for Electric Vehicle Routing with Heterogeneous Nonlinear Charging*  
**Primary target:** Computers & Operations Research (methodological OR contribution); alternatives depend on the eventual evidence. No journal acceptance or positive result is guaranteed.

---

## 0. Mission: read this entire document before writing code

Act as a senior operations research scientist, optimization engineer, ML researcher, reproducibility auditor and demanding journal reviewer. You are not tasked with making an existing architecture look successful. You are tasked with producing a scientifically defensible, computationally competitive method, or clearly demonstrating why the proposed hypothesis fails.

**The chosen direction is a single coherent algorithmic paper:** learning-guided, budget-aware search that reduces the burden of exact fixed-route nonlinear charging evaluation while preserving feasibility and competitive routing quality. Retain the original Montoya E-VRP-NL formulation as the principal benchmark, then add a separate physically calibrated, static, homogeneous-vehicle scenario suite. Within each instance vehicles remain homogeneous; charging technologies and curves may differ across stations. Do not conflate heterogeneous charging with heterogeneous fleets.

### Scientific question

Can a charging-aware learned move ranker, combined with valid analytical bounds, exact evaluation, and adaptive candidate expansion, improve the solution-quality/time trade-off of E-VRP-NL search relative to optimized non-learning screening and strong classical search, and does its advantage generalize across instance sizes and charging regimes?

### Why this direction was selected

The existing code has an exact fixed-route charging interface, independent route validation, a sizeable experiment corpus, and a historical neural constructor. The full Transformer + DeepSets architecture has not shown a dependable advantage over the simpler history model. REINFORCE repeatedly improved stochastic sample means without reliably improving greedy returned routes. The exact charging oracle, invoked for many candidates, is a plausible but not yet proven dominant bottleneck. This is a tractable research opportunity: test whether the search spends expensive evaluations on the right candidates, rather than inventing another arbitrary architecture.

Do not make the old paper's novelty depend on REINFORCE, DeepSets, or the mere fact that nonlinear charging matters. Do not add time windows, payload constraints, queueing, dynamic traffic, battery degradation, prices, or heterogeneous fleets to the core paper. Those extensions change the problem and can invalidate the current fixed-route solver. A clearly scoped static model is preferable to an unvalidated realistic-looking model. The physically calibrated suite is an extension of parameters and geography, not a different VRP variant.

### Hard scientific rules

- Never fabricate, interpolate missing results, silently drop failed runs, manipulate seeds, or cherry-pick favorable instances. A failure is a result.
- No unconditional claim of novelty, state-of-the-art, exact global optimization, general feasibility, or practical deployment. Exactness is conditional on the fixed customer order, charging solver assumptions and validated implementation. The overall routing method is heuristic.
- All returned feasible solutions must pass independent checking. Learned predictions never certify a feasible plan or mathematically rule out a feasible/improving move.
- No official benchmark, confirmation split or external holdout used for model fitting, architecture selection, threshold tuning, early stopping, budget selection or result-driven reruns. The official Montoya set has already been explored historically: treat it as a standard external benchmark, not a pristine statistical holdout. Establish fresh locked confirmation sets.
- Training, label generation, hyperparameter search, preprocessing, oracle execution, hardware, wall-clock, memory and inference overhead must be measured, not estimated as results. Count failures and timeouts.
- Do not replace all code before preserving the previous research. Do not overwrite old results or checkpoints. No forced pushes, history rewrites, destructive `git clean -fdx`, `git reset --hard`, unreviewed dependency changes, or bulk deletion of unknown files. No external uploads, paid services or new public releases without authorization. Work locally/on a new branch; commit each gate if permitted.
- A strong classical result is not a problem to hide. If the learned model cannot beat optimized non-learning screening, report the negative result, keep the strongest honest algorithm and do not sell it as an ML breakthrough.
- Keep the implementation lean. Use the smallest model and most direct algorithm that answer the research question. No architecture zoo, endless parameter sweeps, or automatic expansion of scope.

### How to execute this prompt

Execute **exactly five sequential stages**. Do not begin a subsequent stage until the preceding stage's gate is satisfied. If a gate fails, diagnose and perform only the bounded corrective actions explicitly permitted; if it still fails, record a blocker and stop that stage. Never mark work complete merely because code exists. Run commands and retain outputs. If the available hardware/time is insufficient, checkpoint and report the actual completed work; never label a pilot as a complete study.

Maintain `docs/v2/PROGRESS.md` with current stage, status (`NOT_STARTED`, `RUNNING`, `PASS`, `FAIL`, `BLOCKED`, `NOT_RUN`), commit, command, inputs, outputs, evidence, runtime, next action and deviations. Use `docs/v2/DECISIONS.md` for design and protocol decisions, `docs/v2/ISSUES.md` for blockers, and `docs/v2/STAGE_0X_REPORT.md` at every gate. A future agent must be able to resume from these files without guessing. At each gate, summarize what was done, what remains, the key evidence and the exact commands to reproduce. Continue automatically only when the gate passes and compute/resources are available.

---

## Stage 1 — Freeze, clean, establish correctness and diagnose the actual bottleneck

**Goal:** start from a reproducible, lean, trustworthy research codebase, not a broken historical experiment collection.

### 1.1 Audit and preserve the original project

1. Inspect `git status`, branch, remote, HEAD, untracked files, repo size, tracked-file inventory, dependency/import graph, entrypoints, test discovery, checkpoints, experiment manifests, result and figure provenance, and all existing active/historical documentation. Do not overwrite user changes; if dirty, preserve and document them before proceeding.
2. Create a local archival tag such as `hat-evrp-nl-v1-frozen-<shortsha>` at the verified committed baseline; create a new research branch, e.g. `research/oracle-efficient-v2`. Do not push automatically. Where needed, create a verified local Git bundle outside the active repo (including the relevant historical references) and a SHA-256 manifest of any essential untracked research artifacts. Test recoverability. If storage is insufficient or an artifact is not recoverable, do not remove it.
3. Inventory all historical artifacts that substantiate claims: the 120 official XML files; locked 12,000-row BC/RL evaluation; original checkpoints; charging studies; historical search results; later REINFORCE diagnosis and confirmation; associated data splits, logs, scripts and manuscript. Keep an explicit mapping to their immutable Git paths/commits or verified archive location. Preserve all unique negative evidence and lineage.
4. Create `docs/v2/CLEANUP_MANIFEST.csv`: original path, size, type, hash (for files), references/imports, classification (`ACTIVE`, `LEGACY_REPRODUCIBLE`, `ARCHIVE`, `GENERATED`, `DUPLICATE_VERIFIED`, `UNKNOWN`), proposed action, recovery location, rationale, status. Do not infer that a file is useless from its name, timestamp or lack of Python imports alone; check documentation and experiment dependencies too.
5. Remove from the active working tree only proven disposable caches, temporary plots, duplicate exports, orphaned generated outputs and superseded experiment copies once recovery has been verified. Archive recoverable historical scripts, checkpoints and results out of the active tree (prefer immutable Git references for committed files; a verified local archive for other files). Preserve the ability to reproduce legacy claims by checking out the tag. Do not blanket-delete `results/`, `checkpoints/`, `docs/`, `tests/`, or `scripts/`. Keep official data read-only. Avoid exposing personal absolute paths, credentials or machine-specific secrets in new artifacts. If old files contain sensitive material, flag it for owner review; do not rewrite Git history on your own.
6. Document disk usage before/after: active checkout versus `.git` object store versus external archive. Deleting a tracked large binary from a new commit does not shrink existing Git history. A fresh clone/archive strategy or approved history migration is a separate maintenance operation. Do not claim repository size reduction you did not measure.
7. Use a single coherent layout for active code (below is a suggested target, adapt minimally if existing interfaces make a different structure safer). Preserve compatibility entrypoints where inexpensive. Do not refactor and change scientific behavior in one untraceable commit.

```text
src/evrp_nl/             # or an equivalent single package
  instance.py            # parsing, validation, immutable problem data
  physics.py             # charging curves, physical assumptions, units
  oracle.py              # fixed-route exact adapter and instrumentation
  validator.py           # independent route/solution checker
  bounds.py              # provably safe analytical bounds
  moves.py               # deterministic candidate generation
  search.py              # shared ILS/ALNS search and budget control
  screening.py           # analytical and learned rankers
  features.py            # cheap, leakage-free move features
  learning.py            # training and model export
  benchmark.py           # timing, manifests, run logging
configs/                 # frozen YAML/JSON configs and split manifests
scripts/                 # small runnable experiment/report drivers
dataset/                 # original official benchmark, read-only
  external/              # optional local/downloaded data, ignored as needed
results/v2/              # canonical tables/manifests; bulky raw runs external
  runs/
  tables/
  figures/
docs/v2/                 # reports, protocol, source register, progress
tests/                   # unit, integration, regression (no leading space in actual path)
paper/                   # one active manuscript, references and generated tables
```

Avoid duplicating legacy and active implementations unnecessarily. Use `.gitignore` for venvs, caches, local bulk artifacts, temporary files, and generated datasets with a reproducible builder. Keep small fixtures, manifests, canonical tables and essential source. Provide `scripts/fetch_artifacts.py` or equivalent to reconstruct explicitly archived dependencies if redistribution is permitted. Obtain/record licenses and attribution for code, benchmark and external data; do not invent a license or redistribute data without permission. If the owner has not chosen a code license, flag it for decision.

### 1.2 Repair reproducibility first

The previously reviewed GitHub Actions run `40226221861` failed before tests: Python 3.11 could not install pinned `numpy==2.5.3` (requires Python >=3.12). Recheck the current workflow and logs. Align the CI interpreter to a clean, verified compatible environment (historical research used Python 3.12.10), resolve dependency pins through actual install tests, and avoid redundant contradictory PyTorch installs. Separate lightweight core dependencies from optional training/reporting/solver extras if justified; pin the actual tested environment and record platform/CPU/PyTorch/BLAS threads. Test Linux and the user's development OS if available. Remote CI cannot be claimed green without a successful run; local green is separately recorded.

Run and save the equivalent of:

```bash
python -m compileall -q src scripts tests  # adapt paths before refactor
python -m pytest -q                       # or existing unittest discovery
python -m unittest discover -s tests -p 'test_*.py' -q  # if applicable
python evaluate.py --mode sanity --data dataset  # historical smoke command
```

Add a one-command environment/smoke procedure. Baseline reproduction may use the frozen historical tag instead of moving all old scripts forward. Recover at least one small legacy solution, validate its full and literature objectives, and compare against saved values to a documented numerical tolerance. A transcript of 111 passing tests is historical evidence, not proof of current correctness.

### 1.3 Audit the mathematical model and exact charging adapter

Document the original static E-VRP-NL assumptions and units (Wh, km, hours). Each customer is served exactly once; a route starts and ends at the depot, starts with a full battery, obeys `0 <= SOC <= Q`, allows partial charging at stations, and satisfies route duration `<= T_max`. Multiple en-route station visits allowed subject to model and solver. Interior depot visits forbidden. Vehicles are homogeneous and fleet size is not fixed by the original problem. No load or time windows. Use original unrounded input conventions and preserve official XML bytes.

For fixed customer order `r`, define `D*(r)` as minimum feasible travel + service + charging duration, or `+inf` for certified infeasibility under the supported oracle model. Define `Z_full = sum_r D*(r)` and `Z_lit = Z_full - sum_customer service` for official comparisons. Use `F_s(q_out)-F_s(q_in)` for charging with cumulative time `F_s`; check strictly increasing energy/time points and the shape requirements of the chosen solver (concave energy vs time, convex inverse, when applicable). Never infer that any approximate linear charging plan is valid under the true curves.

Check `frvcpy` documentation/source for triangle inequalities, nonnegative energy/time, monotone/concave charging curve assumptions, capacity, depot handling, multi-insertion, supported graph and numeric tolerances. Audit the terminal helper and internal `frvcpy` mutations in current `charging.py`. Encapsulate them in a version-checked adapter. Run regression tests for repeated charging, multiple inserted stations, unreachable routes, near-zero charges, exact breakpoints, full charge, threshold duration, malformed curves, NaN/Inf, negative inputs, and coverage. No silent coercion of invalid physics. Distinguish `INFEASIBLE`, `TIMEOUT`, `ERROR`, and `FEASIBLE`; do not cache timeouts/errors as infeasibility. Keep independent validator free of ranking/bounds code and ideally cross-check external DIMACS solution checker for exported official solutions. Checker validates feasibility, not optimality.

Independently verify a set of tiny FRVCP fixtures: known analytical solutions (including no-charge, one charge, and two chargers with competing technologies) and a separately implemented small MILP or complete station-sequence enumeration plus exact PWL optimization on a demonstrably bounded test domain. Record the test domain, station-repeat bounds and tolerances. A discretized SOC grid alone is not an exact reference. If no independent MILP is available, use analytical fixtures and explicitly disclose limited coverage; do not claim full independent optimality verification. If an oracle mismatch is found, isolate/fix before further experiments.

### 1.4 Diagnose whether the oracle is the bottleneck

Profile current exact construction, local search and ILS/repair on **fresh synthetic development** instances of sizes 10, 20, 40, 80, 160 and a bounded 320 pilot. Use deterministic seeds, CPU thread controls and known budgets. No official tuning. Use at least 10 instances per size where feasible and multiple runs for timing noise. Record actual cumulative and exclusive times for feature creation, candidate generation, cache lookup, actual `frvcpy` executions, validation, neural inference, and search bookkeeping; avoid double counting nested timers. Instrument the number of requests, cache hits, solver executions, failures, route lengths, feasible candidate ratio and oracle latency p50/p95. Record whole-run wall-clock independently. Use cProfile or a comparable profiler in a separate profiling run, not as the timed benchmark.

Establish a fast exact no-charge route check: when the direct customer sequence itself meets battery and duration constraints and direct travel is a lower bound on any inserted detour (under verified metric assumptions), it is already optimal for fixed-route duration because charging costs are nonnegative. Return a concrete no-charge plan and independently validate it. Count this as a cheap exact fast path, not a `frvcpy` execution. Test carefully; do not enable it on unsupported inputs. Compare historical and fast-path results on identical routes. Add instance-scoped cache keys/fingerprints including all physical data and solver config; do not contaminate across methods, instances or repeated timing runs. Cap cache memory if needed and report policy.

### Stage 1 gate and deliverables

- `STAGE_01_REPORT.md`, `CLEANUP_MANIFEST.csv`, preserved v1 reference/archive, environment lock, working smoke command, oracle correctness evidence, external checker status, profiling tables and baseline snapshot.
- Clean local install and unit/integration/sanity checks pass; known correctness discrepancies resolved or stage blocked. Remote CI status accurately reported.
- All 120 original XML files present and hashed. Historical unique evidence recoverable. Active dead code removed only when justified and verified.
- **Research feasibility gate:** quantify whether expensive charging evaluation represents a material share of runtime on charging-intensive development workloads after cheap exact optimizations. As a provisional criterion, investigate learning only if oracle time is >=30% in at least two relevant size/regime strata, or an independently measured candidate-screening pilot shows material end-to-end headroom. If not, do not force the oracle bottleneck story: optimize the actual bottleneck or stop and recommend a revised research question. Record the gate and evidence. This is a proposed internal criterion, not a publication threshold.

---

## Stage 2 — Establish strong classical controls, safe bounds and a defensible data protocol

**Goal:** build the search engine and the difficult baselines before training any new ML model. Freeze the hypothesis and data splits before touching official benchmark scores.

### 2.1 Lock the research scope and review related work

Read the source register at the end. Check current literature (including exact route evaluation, heuristic approximate evaluation, move pruning, learning-guided neighborhood search and EV charging). Write `docs/v2/LITERATURE_MATRIX.md`: citation/DOI, problem variant, evaluation mechanism, learned target, pruning strategy, guarantees, benchmark, compute protocol, availability of code/data, and precise difference from the proposed method. Search forward/backward citations. Verify publication status and dates; do not rely on generated summaries or claim priority without evidence.

Write a short mathematical specification. Pre-register these main hypotheses before model selection:

- H1: the learned ranker spends fewer actual expensive oracle calls to find high-quality improvements than the strongest analytical/heuristic ranking control.
- H2: that gain survives full wall-clock accounting at matched quality or matched budget; H1 alone is not sufficient.
- H3: safe bounds and independent validation preserve accepted solution feasibility under the stated model (an engineering invariant, not a statistical claim).
- H4: charging-aware features add predictive/search value relative to geometry-only features and a simple tabular model on fresh operating regimes. Physical generalization is evaluated separately from size extrapolation.

Main contribution is H1+H2. H4 and the calibrated suite support, not substitute for, the main result. Use a frozen config and Git commit before each confirmatory phase. Make a source-register note distinguishing exact fixed-route evaluation from exact global VRP optimization.

### 2.2 Data architecture: use three tiers, do not rewrite the official benchmark

**Tier A — official Montoya benchmark.** Keep all 120 XML instances, 20 each for 10/20/40/80/160/320 customers. Use only for the final standard benchmark (and separate clearly labeled historical reproduction). Get official DIMACS solution checker/schema and compare the objective convention. Build `references.csv` with instance ID, size, reference value, units, objective definition, exact status if known, method, DOI/table or official URL, date, and verification flag. Audit the existing 60 Froger Table 13 values; correct the year/label discrepancy. Find 160/320 references and any later verifiable comparable improvements (DIMACS, Froger, Wang, Bacci or other sources). Do not overwrite values or call a historical reference a current BKS. If a value cannot be verified, use `NA`; never invent it. Store a dated, versioned reference snapshot and keep the old file unchanged. If a published number uses a different variant, do not import it.

**Tier B — independent synthetic training/development/confirmation suite.** Use two generator families: Montoya-like geometry/physics and physically diverse static scenarios. Vary battery capacity, energy per km, working duration, customer service distribution, station availability/density, depot offset, region scale, charging speeds and curve shape. Use joint vehicle profile configurations rather than independent unrealistic combinations. Do not force every instance to require charging; stratify no-charge, low, moderate and high charging burden by ex ante physical descriptors (e.g. region/range, station density, charging power). Retain all generated instances and provenance, including intrinsically impossible or unresolved cases. Use certified feasibility witnesses (e.g. independently validated complete solution) and certified impossibility only when proven, otherwise label `UNKNOWN`; a failed teacher is not a proof of infeasibility. For the core quality study construct a defined feasible-by-design suite, e.g. generate locations with checked singleton witness under unlimited vehicles, recording conditioning and rejected candidates; also keep an unfiltered stress suite with failure/coverage reporting. Do not drop hard instances post hoc.

**Tier C — physically calibrated and geographically grounded external scenarios.** First create a static homogeneous-vehicle suite with source-backed commercial-van configurations, e.g. Renault Kangoo and another documented van profile, and multiple charger curves. Use manufacturer technical data (usable vs gross capacity, power limits, consumption test conditions) and measured charging data where compatible. Download only necessary subsets; verify licenses/version/hash. Extract monotone PWL cumulative time curves from measured SOC/energy/time using documented units, measurement filtering, interpolation and fit error. Where convex inverse is needed, enforce the model restriction transparently and report fit loss. Do not treat a passenger car curve as measured van behavior. If suitable van measurements cannot be obtained, use transparent engineering-simulated curves bounded by sourced vehicle/charger limits and label them as calibrated/synthetic, not measured. Train/test separation must include whole curve families or vehicle/charger profiles, not random points from the same curve. Do not equate maximum charger kW with power at all SOCs.

For geographic validation, inspect EVRP-TW-D source data (Zenodo 18529191) or public road/charger data; if using it, construct an explicitly named **derived static E-VRP-NL projection**. Remove time windows and payload constraints only as a documented change of variant; do not claim results solve original EVRPTW. Preserve real customer/station/depot geography only where the source actually supplies it, document synthetic demand and sampling. Require valid static metric travel and energy matrices for `frvcpy`: if using directed road shortest-distance matrices, calculate travel at fixed documented speed and energy proportional to those same distances, confirm directed support and triangle inequalities (and valid reachable nodes) before using. Do not independently take time-optimal and distance-optimal paths if resulting costs are physically inconsistent. Do not feed arbitrary time-dependent/negative regenerative energy costs to the oracle. If compatible road matrices cannot be obtained, retain a geography-based Euclidean or road-metric-inspired stress suite and say so; do not claim road-network realism. Never present derived scenarios as observed electric delivery operations. Realistic battery parameters alone do not make a full logistics simulation realistic.

Scope limit: no time windows, payload, station congestion, dynamic traffic, pricing, stochastic driving physics or heterogeneous fleets in this paper. A future EVRPTW/charging-capacity paper needs an extended solver and separate objectives. Document omitted operational constraints and their implications (including unlimited fleet and full initial batteries). Optional fixed vehicle cost sensitivity only after core results and only if declared as a different objective with all baselines rerun; not needed for this stage.

### 2.3 Data splits and computational plan

Use deterministic instance IDs and seed namespaces disjoint from existing legacy ranges; verify against historical ledgers. Group by underlying layout/territory/day or curve profile to prevent near-duplicate leakage. Example starting scale (adjust only before freezing based on Stage 1 compute measurements):

| Split | Suggested count | Sizes | Access |
|---|---:|---|---|
| Training | 300–600 instances | 20, 40, 80 (balanced) | labels/model fitting |
| Validation/development | 60–120 | 20, 40, 80, optional 160 dev | tuning, early stopping |
| Locked in-distribution confirmation | >=120 | 20, 40, 80 | one final evaluation |
| Locked size extrapolation | >=40 each | 160, 320 | one final evaluation |
| Locked physics/geometry shift | >=40 per defined regime | 40, 80, 160 | one final evaluation |
| External geographic suite | target >=2 territories, >=20 scenarios each | 40–160 or available | final evaluation only |
| Official benchmark | 120 | 10–320 | final benchmark only |

Counts are initial design suggestions, not achieved results. A profile-driven pilot may justify a smaller or larger frozen plan; retain all planned cells in the ledger. Reserve a separate fresh confirmation seed band if a protocol is changed after opening an earlier holdout; never silently recycle the opened one as independent. Use at least three development data seeds and later five independent model training runs at minimum (prefer 10 if power/compute permits); vary data generation seeds in a separately reported replication if possible. Declare inference seeds, data seeds, model seeds, exact split manifests and hashes before any final tests. Do not tune on official benchmark outcomes.

Make `configs/v2/protocol_dev.yaml` and `protocol_confirmatory.yaml` immutable snapshots at the proper gate. Include hardware, threads, time budgets, oracle caps, failure handling, comparison families, primary metric, effect size thresholds, confidence intervals, bootstrap resampling structure, tuning allowance, artifact paths and budget ceilings. Use a resource estimate with measured throughput and explicit caps. No unlimited training/research loop.

### 2.4 Implement safe lower bounds and cheap screening

Use physically meaningful analytical bounds before ML. Under verified nonnegative, triangle-inequality travel and energy matrices, full initial battery Q, nonnegative charging time and no additional station service cost that would invalidate assumptions, consider sequence `r=(0,c1,...,cm,0)`:

```text
T_direct(r) = sum of direct arc travel times along r
E_direct(r) = sum of direct arc energy along r
S(r) = sum of customer service times
P_max = max_s,k (q[k+1]-q[k])/(F_s(q[k+1])-F_s(q[k]))  # Wh/hour
LB(r) = T_direct(r) + S(r) + max(0, E_direct(r)-Q)/P_max
```

Proof sketch: every allowed station-inserted path between successive required nodes has at least the direct travel time and direct energy by triangle inequality, hence total charging energy >= max(0,E_direct-Q) with nonnegative final SOC; no segment charges faster than P_max. Bound is in hours. If charging is unavailable, treat the energy deficit via explicit logic; do not divide by zero. If premises do not hold, disable this bound or use a separately proved conservative alternative. Add tolerance in the safe direction. Safe infeasibility: `LB(r) > T_max + tolerance`. For a feasible incumbent and an improving-only move replacing affected routes A by A', compare `sum LB(new affected) - sum D*(old affected)` with the improvement threshold; if it cannot strictly improve under the stated numerical tolerance, skip exact evaluation. Count these as certified bound rejections, distinct from learned deferrals. For move acceptance that allows worsening, use the appropriate acceptance threshold or disable improvement-only rejection (especially perturbation/ALNS repair). Do not use a lower bound to certify feasibility. Do not claim a global lower bound or global optimality from this local filter. Optionally add sound station reachability bounds only with written proof and tests; no unproved hard masks.

Add tests: lower bound <= independently verified exact D* for diverse feasible routes, bound never rejects known improving feasible moves, tolerance near boundaries, no-charge edge cases, no stations, invalid assumptions, asymmetric supported metrics, split/merge moves and two-route delta accounting. Test thousands of generated development candidates against exact results. Empirical tests do not replace the mathematical proof. Any observed false safe rejection blocks release.

### 2.5 Build a shared strong search engine

Reuse proven parts of `solver.py`, `solver_ls.py`, `charging.py`, `evaluate.py`; remove historical complexity from active paths. Implement an optimized deterministic candidate iterator with canonical route/move IDs and tie-breaks, affected-route evaluation only, deduplicated moves, cached route costs, shared safe bounds and common budget manager. Include intra-route 2-opt, relocate, swap, inter-route relocate/swap, 2-opt*, route elimination/split as supported, and regret insertion or ruin-and-repair perturbations. Empty routes handled consistently. Use exact oracle for accepted route costs; enforce independent global coverage and duration checks at accepted incumbent updates and final output. Maintain best feasible incumbent separately from current search state. A single move with two affected routes must account for both exact costs; abort early only for a mathematically valid reason or explicitly budget-driven deferral. Never partially commit a move when budget expires.

Implement ILS or ALNS with a modest, documented perturbation/restart schedule, same start constructor (greedy/regret insertion with exact checks), same candidate universe and acceptance rule across screening arms. Add route-pool set partitioning as a separately controlled optional strong baseline if resources permit (exact cover of all customers over valid generated routes; time cap and solver status reported). Do not hide compute in a stronger initializer used only by the learned method. Use deadline checks before/after noninterruptible oracle calls; record overshoot and best feasible solution completed by each deadline. If solver cannot be interrupted, label deadline soft unless externally enforced; final verification must be included. Count all requested/evaluated/filtered/deferred moves and all affected-route oracle costs.

Required baseline IDs (freeze names):

| ID | Method | Purpose |
|---|---|---|
| B0 | Legacy H2 neural constructor, frozen checkpoint | historical learned reference, not the strongest control |
| B1 | Exhaustive exact move evaluation | reference within declared neighborhood, feasible only at manageable sizes |
| B2 | B1 + proven lower bounds + exact fast path + cache | optimized mathematical control |
| B3 | B2 + geometric nearest-neighbor / travel-delta ranking | simple non-learning screening |
| B4 | B2 + charging-aware analytical priority (LB, deficit, slack, station access, estimated cost/time) | strongest hand-crafted screening control |
| B5 | Strong non-learning ILS/ALNS with best development-selected B3/B4 priority | main wall-clock competitor |
| B6 | Same B5 engine + simple supervised tabular ranker | tests whether a neural model is necessary |
| L1 | Same engine + proposed learned ranking | main candidate, implemented Stage 3 |
| L2 | L1 + adaptive budget/expansion | incremental mechanism ablation |

Control for first-improvement vs best-improvement. Exhaustive best-improvement over the same neighborhood cannot be beaten in one-step exact move quality merely by reordering all candidates; the contribution is finding good moves sooner under a budget, not claiming better exhaustive optimization. In the main matched comparison use identical neighborhood, initial solution, acceptance, perturbation seeds, deadline and evaluation logic; only ranking/expansion varies. If candidate-list restriction is part of the method, apply the same cap and expansion opportunities to controls and report separate ablations. For global competitiveness compare a credible independent EVRP-NL implementation if available and legally usable, plus published verified references. Do not label your basic greedy baseline SOTA. If external executable is unavailable, document attempt and limit claims.

### Stage 2 gate and deliverables

- Mathematical specification/proofs, oracle preconditions, validated strong search engine, deterministic regression tests, `LITERATURE_MATRIX.md`, dataset builder and versioned splits/provenance, frozen development and confirmation protocol skeletons, B0–B5 pilot tables and timing profiles.
- No false safe rejection, all accepted solutions validated, official files unmodified. Classical bounds/fast path measured separately, and optimized B5 established before training.
- **Headroom gate:** using exact candidate labels on a small fresh development sample, estimate the gap between B4 ranking and an unattainable oracle-perfect ranking (offline optimistic upper bound, not a deployable solver). If optimized B4 already captures almost all improvement within the target budgets, or oracle savings cannot plausibly affect wall time, stop or revise the hypothesis before expensive ML. Quantify evidence, don't use an arbitrary accuracy claim. Confirm that at least one charging-intensive regime has meaningful ranking headroom.

---

## Stage 3 — Learn a charging-aware move ranking and integrate adaptive exact evaluation

**Goal:** build one targeted learning mechanism, not another end-to-end route policy. Use exact oracle supervision from search states; compare against cheap classical and tabular models. No new REINFORCE training.

### 3.1 Collect representative, leakage-free labels

Run B5 and a small diversified mixture of classical constructive/search policies on training instances only. Sample states from early, middle and late search, various solution qualities, route lengths, move types and physical regimes. At each sampled state, enumerate a manageable candidate pool identically to deployment; collect exact labels for all candidates in selected groups if feasible, or a documented stratified/random subset with selection probabilities. Include non-improving and infeasible moves; use the same exact oracle, cost and tolerances as search. Label affected-route feasibility, exact objective delta, number of oracle executions, cache/fast-path status and measured oracle latency. Do not train a classifier by treating timeout/error as infeasible. Censored labels should be stored as such and excluded only from tasks requiring an observed exact target, with counts reported.

No label-dependent or candidate-exact features at inference: features must be computable before executing new affected-route charging solves. Features from the current already validated incumbent are allowed if equally available to all rankers. Record label-generation CPU cost. Avoid duplicate/reversed equivalent moves; preserve group `(instance_id, search_state_id)` for ranking. A validation set cannot be a random row split of candidates from the same training states. Use independent instance-level groups. Keep raw labels, schema, split manifests, code hash, and model preprocessing hashes. Use Parquet/CSV/JSON or another documented portable format; do not load arbitrary untrusted pickle files.

Suggested features: move type and affected route lengths, cheap direct time/energy delta, lower-bound delta, total direct energy/Q, route duration/Tmax and slack, current charge time and number of station visits, current minimum SOC, location/distance/energy to reachable stations, charging technology speed and PWL breakpoint slopes including high-SOC taper, fastest accessible charge speed, station density, physical route/vehicle parameters, and normalized route-position information. All features must be cheap enough for end-to-end gains. Preserve physical units and scale absolute charge times by a meaningful route or time reference. Do not use hardcoded 170 km or categorical fixed technology IDs as the sole physics representation. Support variable curve lengths via explicitly defined summary features or padding/masks; validate missing features. Benchmark feature computation time.

### 3.2 Define the model and targets precisely

For a move m from feasible incumbent s, let `delta(m)=Z(s')-Z(s)` for a feasible exact evaluation. `gain(m)=max(0,-delta(m))`. Exact labels may be infeasible or unknown. Learn:

1. `p_feas(m)` via binary cross-entropy on known labels.
2. `p_improve(m)` conditional on feasible, or jointly `p(feasible and improving)`; choose one consistent formulation and state which probability is used.
3. Expected positive improvement magnitude conditional on a feasible improving move (Huber or log-gain regression), optionally pairwise/listwise ranking within the same state.
4. Optional expected expensive-evaluation cost (calls or latency), only if timing labels are repeatable and the cost head outperforms a simple route-length/cache-based estimator on validation.

Start with logistic/linear or histogram-gradient-boosted tabular baselines (B6), then a compact MLP (e.g. 2–3 hidden layers, 64–128 units) with shared trunk and calibrated heads. Use a simple score, e.g. `p_feas * p_improve_given_feas * predicted_positive_gain / max(predicted_cost, epsilon)` or the joint-probability equivalent, with cost term omitted if not reliable. The score is a priority, never a certified bound. Avoid multiplying probabilities twice when using a joint improvement label. For multi-task training, declare masks, target scaling and loss weights. Consider a pairwise ranking loss on feasible candidates of same state with meaningful differences, emphasizing top candidates; retain BCE/Huber as simpler controls. Tune limited learning rate/model capacity on validation only, no more than a small predeclared set of configurations. No DeepSets, new transformer or RL unless a distinct, evidence-supported hypothesis later warrants a separate experiment. H2 can remain a frozen reference or optional warm-start control shared across arms.

Model selection criterion must be linked to search: e.g. validation anytime objective/quality at fixed budget, with label metrics as diagnostics. Report precision@K, best-improving recall@K, top-K oracle gain regret, calibration/Brier score, and feasible-vs-infeasible confusion, grouped by size and regime. For ties, define tolerance. Do not report conventional accuracy alone on an imbalanced label set. Include exact number of missed best candidates and improvement quality, latency and memory. Ablate geometry-only vs physics-aware features, and safe bounds vs no bounds under the same budget. If the tabular model wins, use it; ML complexity is not a scientific virtue.

### 3.3 Implement adaptive screening without false safety claims

At each search state:

```text
1. Generate the declared neighborhood lazily; deduplicate.
2. Apply only proved safe feasibility/improvement bounds where appropriate.
3. Compute cheap features and order remaining candidates by chosen ranker.
4. Evaluate initial K candidates exactly (K counted in moves, calls separately).
5. Keep best valid accepted candidate; expand to further ranked blocks when
   no acceptable improvement is found, when confidence is poor, or when the
   predeclared budget/periodic exploration policy permits.
6. Reserve a small reproducible random or diversity quota if selected on dev;
   log its realized benefit. Do not hard-prune by learned feasibility.
7. If no improving move is found and budget allows, exhaust remaining candidates
   before claiming a local optimum in the declared neighborhood; otherwise label
   the iteration budget-limited, not locally optimal.
8. Check both affected route costs and all constraints; update incumbent only
   after validation. Record quality/time and all budget events.
9. Perturb/restart using the same engine and rules as the classical controls.
10. Return best fully validated incumbent found within budget or explicit failure.
```

Choose K, block expansion, uncertainty criterion and exploration quota on development only. Example limited pilot grid K in {5, 10, 20}, doubling blocks to the available pool, one fixed exploration rule, and a small number of score variants. Do not build a giant tuning sweep. Use adaptive expansion without confidence if calibration proves unreliable. Include B3/B4 under the same expansion mechanism to isolate learning from expansion. For feasibility construction, if ranked candidates fail, broaden to exact fallback or new feasible route; never skip required customers silently. For improving-only local search, missed improvements are allowed only as a documented heuristic budget trade-off, not as guaranteed preservation of quality.

### 3.4 Evaluation discipline during development

Run B2–B6, L1, L2 with the same development instance/initial state and CPU resources. Compare cold-cache independent runs and separately report realistic warm cache inside each run. Match wall-clock limits and separately match actual expensive `frvcpy` execution caps; report both requests and cheap-path bypasses. Include neural preprocessing/model-loading if incurred for the deployment use case (report cold and warm separately). Include feature computation, final checking, route pool assembly, failed oracle calls and initialization. Do not compare a neural time with classical oracle time only. Use deterministic synthetic pilot budgets calibrated in Stage 1, e.g. 1/5/10/30/60 s and larger budgets for large instances; freeze primary sizes/budget before final tests. Compare quality at the same time, time to the same target quality and feasibility/timeout rates, not only calls saved.

Add a training-cost amortization table: if training and labels cost T_train, and median per-instance speed saving is positive, report illustrative break-even N=T_train/(per-instance saving), with conditions; if no saving, no break-even claim. Report hardware and total training/label generation wall-clock. Do not hide classical tuning cost either.

### Stage 3 gate and deliverables

- Portable label dataset/manifest, feature tests, B6 and learned model training logs, versioned checkpoints, calibration/ranking reports, complete matched-development search results, model and configuration hashes, `STAGE_03_REPORT.md`.
- No candidate oracle-result leakage, all returned solutions independently validated; adaptive fallback exercised by tests; model failures handled by B4 fallback and logged.
- **Development go/no-go criterion (predeclare in Stage 2):** example practical bar on charging-intensive n>=80 validation: >=30% fewer costly executions to reach a fixed common quality target AND >=15% reduction in end-to-end time-to-target, or a clear quality improvement at fixed wall-clock with no material feasibility drop. Set exact target/denominator and paired uncertainty rules before model testing. Also require no material degradation (e.g. >0.5 percentage-point reference-gap increase or >1% relative objective loss, choose one metric) on designated ordinary regimes. These are research targets, not fabricated outcomes. Evaluate against strongest B4/B5 and B6; merely beating B0/B1 is insufficient. For missed target or timeout use the predeclared censoring/success metric, not an average of successes only.
- If learning fails, diagnose feature cost, ranking recall, cache/fast-path effects, class imbalance, distribution shift and search dependence. Allow **one** bounded corrective cycle on development (e.g. remove expensive features, switch to B6, adjust ranking objective), with configuration ledger. If still no material advantage, do not open confirmation to fish for a win. Report negative result, recommend either an honest classical method with an empirical ML study or a new research direction requiring owner decision. Stop at the gate. If B6 works better than MLP, proceed with B6 as the selected learned method and describe it accurately.

---

## Stage 4 — Locked experiments, generalization, comparison and independent auditing

**Goal:** test the selected method exactly once on declared final suites, with no post-hoc tuning. This is the principal research evidence, not an opportunity to select better-looking settings.

### 4.1 Freeze and verify before launching

Commit/tag the candidate implementation, model(s), chosen classical controls, configuration, dataset and model hashes. Record an exact command for each planned cell. Final `protocol_confirmatory.yaml` must specify the selected model and score, expansion scheme, all comparison methods, primary and secondary budgets, dataset splits, primary metric, practical effect threshold, test/interval methods, failure handling, seed counts, hardware, time limit semantics, stopping criteria and planned outputs. Verify no overlap with training and development by IDs and fingerprints, including geometry/curve groups. If the target was chosen from development performance, document that fact. Have the agent write a short protocol review with unresolved risks before opening locked results.

Use a resumable job matrix. A run key must identify `(code_hash, config_hash, instance_hash, method, model_seed, inference_seed, budget_type, budget_value, replicate)`. Each row is immutable once finalized; retries for infrastructure failures must have explicit reason, original row retained, no model changes. Use atomic writes and per-run metadata. Interrupted runs remain visible as `INTERRUPTED`; timeout is not silently reclassified. Pin thread counts, use monotonic timers and consistent CPU allocation. Randomize/interleave method order to reduce load and thermal confounding; repeat timing measurements on a representative subset. Save actual CPU model, RAM, OS, Python, packages, GPU if applicable, and concurrency. No timing under unrelated heavy jobs. Do not compare neural GPU acceleration to single-thread classical CPU as an equivalent budget without separate disclosure.

### 4.2 Run the mandatory experiment matrix in this order

| Experiment | Dataset | Comparisons | Main purpose |
|---|---|---|---|
| E1. Exactness and feasibility | tiny fixtures + all final exported solutions | independent checker / oracle | verify physical validity and cost consistency |
| E2. Paired confirmation | fresh synthetic 20/40/80, charging regimes | strongest B4/B5, B6, L1/L2; B2 at feasible sizes | confirm quality and compute gains |
| E3. Size scaling | fresh 160/320 | strongest classical and selected learned method | test extrapolation, runtime, memory |
| E4. Official comparability | all 120 Montoya instances, 10–320 | B5, selected learned method, legacy H2 where practical; verified references | assess global competitiveness |
| E5. Physics/geography transfer | locked curve/vehicle/profile/territory groups | B5, selected learned method, geometry-only ablation | test transfer, reveal limitations |
| E6. Mechanism and ablations | predeclared subset of locked or separate test suite | bounds, ranking, expansion, physics features, simple vs learned | isolate which mechanism matters |
| E7. Resource accounting | representative subset of all sizes | matched CPU/time and calls, label/training cost | validate practical savings |

Ablations must be frozen before their associated test split is decoded. If compute is tight, preserve the primary comparison and all official instances; reduce secondary budget grids or optional variants *before* opening results, documenting changes. A suggested budget grid is 1/5/10/30/60 seconds plus 120/300 seconds for 160/320, but freeze attainable budgets after Stage 1/2 throughput. Use checkpointed anytime traces from a single run to derive smaller time points if the algorithm is independent of the ultimate budget; if it uses the remaining horizon in decisions, perform separate matched runs. Use separate exact-call capped runs. If a run consumes no oracle calls due to cheap exact checks, report it rather than treating it as a divide-by-zero savings. Record all plan failures, unexplained infeasibility and deadline overshoots.

At every size report coverage of all requested instances (not just solved instances), quality distribution, elapsed time, time-to-target, peak memory, exact solver calls, cache/fast-path/bound counts and learned/analytical ranking overhead. For official comparisons use the same `Z_lit` objective and per-instance reference gap, not `Z_full`; include `Z_full`, service, travel and charging as separate diagnostic components. Use the same fixed reference snapshot for all methods. If references are unavailable, report objective and baseline-paired difference, not a fabricated gap. Publish exact optimum gaps only where a certified optimum is available; reference gaps can be negative for a genuine improvement and must be independently checked. If a potential new best solution is found, independently validate the XML and source reference before reporting it; do not assume it is globally optimal.

### 4.3 Time-to-quality and primary metrics

Use a fixed quality target per instance, set without seeing learned final test results. For official data the target may be a predeclared tolerance above a verified historical reference; for synthetic data use a frozen independent high-budget reference construction generated by a declared baseline on those instances, not a learned-test-dependent target. Report the cost of generating reference targets separately; reference solutions must never become labels for final evaluation. For each method report the fraction reaching target by each deadline and a censored time-to-target summary, plus matched-quality call counts on clearly defined common-success subsets with coverage. If a common target is rarely reachable, the fixed-time primary comparison remains essential. Do not average only successful runs and claim overall superiority.

Suggested primary endpoint: paired difference in relative objective at a predeclared fixed wall-clock budget on feasible-by-design fresh n=80/160 charging-intensive strata, with a mandatory feasibility/coverage guard. Pick the exact aggregation and practical margin before final testing. Alternatively choose a fixed target attainment metric if the primary goal is speed, but not both as interchangeable outcomes chosen after viewing results. H1 calls reduction and H2 runtime/quality trade-off are separately measured. Report normalized per-instance ratios or percentage points consistently, not a ratio of pooled incomparable hours. For solution-time curves use best validated incumbent completed by the budget timestamp. Report separate no-solution rate and use a prespecified penalized/lexicographic composite only if justified; include sensitivity analyses rather than hiding failures behind arbitrary penalties.

### 4.4 Statistical protocol

- Pair by instance and common search initialization/seed when possible. Training seed is a separate uncertainty axis; 120 instances x 10 training seeds are not 1,200 independent model fits. Keep exact pairing keys and report unmatched cases.
- Report mean/median, paired per-instance effect, win/tie/loss (tolerance declared), 95% intervals, and a practically meaningful effect. For multiple runs of a learned model, use crossed instance/seed-aware resampling or report separate seed-mean and instance-mean uncertainty; resample the shared instance IDs consistently across methods and avoid pseudoreplication. Cluster related geography/layout families. Explain assumptions. A small set of training seeds is not sufficient for robust inference about model variability.
- Use appropriate paired tests (permutation/sign-flip only where exchangeability assumptions hold, sign/Wilcoxon, or t intervals with assumptions) with Holm correction for the predeclared primary comparison family. Report actual p-values and intervals; no one-sided switch after seeing results. Secondary analyses are exploratory unless preregistered. A confidence interval including zero does not prove equivalence; use a predeclared noninferiority/equivalence margin and corresponding method if claiming such.
- For censored time-to-target, use success curves or restricted time summaries defined in the protocol, alongside actual target attainment. Record repeated timing noise separately from optimization variability.
- Test transfer to whole unseen charging profiles and geometry groups; distinguish zero-shot from any retraining, adaptation or recalibration. If adaptation is studied, give it its own training/validation data and test split. Analyze failure regimes including no-charge cases, sparse chargers, tight ranges and large instances.

### 4.5 Required artifacts and figures (generated from raw data only)

Raw run schema must include at least:

```text
run_id, code_sha, config_sha, instance_id, instance_sha, split, size, regime,
method, model_sha, model_seed, data_seed, search_seed, replicate,
budget_type, budget_value, status, coverage, validated, reason,
full_h, literature_h, reference_h, reference_source, gap_pct,
travel_h, service_h, charge_h, route_count, station_visits, energy_charged_wh,
wall_s, init_s, feature_s, model_s, oracle_s, validation_s, search_other_s,
oracle_requests, oracle_executions, cache_hits, cheap_exact_checks,
solver_timeouts, solver_errors, candidate_count, safe_rejections,
heuristic_deferrals, exact_moves, accepted_moves, fallback_expansions,
peak_memory_mb, deadline_overshoot_s, solution_path, trace_path
```

Use unambiguous definitions for whether timing categories overlap. Maintain trace files with timestamp, incumbent objective, validation status, calls and moves. Add data/schema checks: no duplicate final keys, all planned rows accounted for, status consistent with coverage, objective identities hold within tolerance, no missing reference silently used, counters reconcile by explicit definitions, all figure inputs traceable. Recompute selected tables independently from raw runs using a small separate audit script (do not reuse the exact aggregation function under test). Export official solutions via the DIMACS schema and run the independent checker wherever available; store checker output and compare objective units. Never equate checker pass with an exact optimum certificate.

Required figures/tables: algorithm schematic; dataset coverage and physical-profile provenance; exactness/checker results; safe-bound/fast-path reduction; ranking precision/recall and regret diagnostics; main equal-time quality table by size; anytime curves with uncertainty; time-to-target and target coverage; exact-call vs wall-time trade-off; physical/size/geography generalization; component ablation; training amortization and negative regimes. Avoid redundant plots, misleading truncated bars and unrelated old figures. Every plotted value must be reproducible from the canonical table. Store reference sources next to gap tables.

### Stage 4 gate and deliverables

- `STAGE_04_REPORT.md`, frozen protocols, full run ledger, raw data/checksums, validated exported solutions, independent summary audit, tables and figures.
- Every required cell complete or explicitly `TIMEOUT`, `ERROR`, `NOT_RUN`/`BLOCKED` with reason; feasibility and timing audited. Do not call a partial matrix complete. No silent protocol deviations.
- **Publication-evidence gate:** evaluate the prespecified primary result against strongest classical and simple learned controls, practical effect threshold, uncertainty and coverage. If the main hypothesis is not confirmed, state it. Do not retrain/tune on this opened test split. If a critical bug invalidates runs, document it, repair and version the protocol, retain old records and use a fresh locked split for revised confirmatory inference. Official benchmark reruns after a bug are transparently marked as corrected, not independent confirmations.
- Proceed to Stage 5 regardless of positive/negative scientific outcome *once the final evaluation is completed or a documented negative stop is reached*. Stage 5 must reflect the outcome, not rewrite the hypothesis. If Stage 3 stopped before confirmation, Stage 5 may produce a development-only negative report and archive, explicitly no confirmatory journal claim.

---

## Stage 5 — Manuscript, final cleanup and reproducible research release

**Goal:** turn actual evidence into a coherent scientific contribution and maintain a clean artifact. Do not manufacture a paper around results that failed the main hypothesis.

### 5.1 Decide the paper story from evidence

If the learning-guided method confirms material gains against optimized classical screening, write a methods paper focused on **charging-aware move ranking and budget-aware exact route evaluation**. The contribution is not a Transformer, a new charging solver, or an exact global E-VRP solution. The novelty claim must be specific to the demonstrated mechanism and limited by the literature matrix.

If only the analytical bounds/fast path improve performance, write the findings as a classical optimization improvement or technical report only if genuinely novel relative to prior work; report the learned ranker's negative outcome. If a simple tabular model is best, use it as the final method. If the method is faster but worse quality, present the trade-off and compare relevant operating points. If neither quality nor speed is competitive, report the negative investigation and recommend the next research direction; do not submit an inflated superiority paper. A good journal is an aspiration, not a gate that the agent can guarantee.

### 5.2 Rewrite the active manuscript in a single canonical location

Suggested structure:

1. **Introduction:** why repeated nonlinear charging evaluation matters, scoped application (static routing with homogeneous vehicles per instance), research gap supported by evidence, concrete contributions and hypotheses.
2. **Related work:** Montoya; Froger and Kullman; latest exact/heuristic EVRP-NL and related variants; learning-guided search/candidate reduction; fair ML-routing benchmarking. Distinguish comparable and noncomparable problem variants. No unsupported priority claim.
3. **Problem formulation:** sets, units, constraints, nonlinear charging, objective, fixed-route subproblem, assumed metric and curve conditions, proof of safe bound and no-charge exact shortcut. Use a separate subsection for limitations (no capacity/TW/congestion, unlimited vehicles, full initial SOC, static travel).
4. **Method:** shared search, features, labels, learning loss, candidate priority, adaptive evaluation, exact validation, pseudocode, complexity and budget semantics. Explain how classical controls differ only where relevant. Distinguish learned priority and safe pruning explicitly.
5. **Datasets/protocol:** official 120, synthetic split/provenance, calibrated scenario assumptions and fit error, geographic projection if available, hardware, budgets, seed strategy, data independence, baseline implementations, exact reference definition.
6. **Results:** primary matched-time comparison first; reference competitiveness, anytime/target results, then oracle savings, ablations, transfer and statistical uncertainty. Include negative regimes and failures. Discuss training cost and use cases where amortization is plausible.
7. **Discussion/limitations:** generalization scope, artificial vs semi-synthetic vs measured data, solver exactness preconditions, lack of operational constraints, possible confounders, existing work and failure cases. Explain no global optimality guarantee. Distinguish stochastic sampling findings from the new learning mechanism; refer to archived v1 evidence rather than mixing protocols.
8. **Conclusion:** answer the prespecified questions without exaggeration.
9. **Reproducibility appendix:** environment, versioned artifact identifiers, commands, configuration tables, split hashes, schema and checker results. Citations with verified titles, authors, year, DOI/URLs. Optional supplement for historical negative RL studies, not a second inconsistent active paper.

Use provisional title at the top of this prompt only if results support it. Ensure paper, README, figures, tables, code documentation and experiment summaries use the same naming, reference objectives and version. Correct old 2019/2022 reference contradiction. Do not reproduce copied text from sources; paraphrase and cite. Explicitly distinguish historical Cycle-3, locked v1 BC/RL and new v2 results. Do not mix them into one aggregate. Keep research questions stable after preregistration; if a secondary exploratory question is introduced, label it.

### 5.3 Final cleanup and user-facing project structure

Repeat the file inventory and dependency/reference audit after all changes. Remove unused temporary experiments, abandoned duplicate outputs, generated figures that do not support the final paper, caches and debugging files from active checkout only after confirming recoverability and ensuring no active documentation references them. Preserve uniquely informative negative pilot results, frozen protocols, final raw tables, canonical models, validation records and source provenance. Old outputs can live in the verified v1 tag or artifact archive; keep only a small legacy index in active repo. If raw v2 runs are large, archive with hashes and a fetch/rebuild guide; ensure the public code does not depend on private absolute paths. Do not delete data necessary to reproduce final paper results. Never delete original official benchmark files merely to shrink checkout. Keep a single authoritative README and a single active paper; historical materials indexed by version. Check for stale import paths, dangling links, obsolete CLI flags, duplicate methods, dead scripts, redundant dependencies and unreferenced figures. Avoid opportunistic changes to stable numerical code in the cleanup commit.

README should contain: problem scope, scientifically supported claims only, quick install, smoke test, CLI examples, official data source, archived v1 link/reference, architecture summary, result summary with units and budget, reproduction guide, license/attribution status and limitations. Include commands to reproduce each main table and figure, e.g. use implemented interfaces equivalent to:

```bash
python -m evrp_nl.cli validate-data --config configs/v2/protocol_confirmatory.yaml
python -m evrp_nl.cli benchmark --config configs/v2/protocol_confirmatory.yaml --resume
python -m evrp_nl.cli validate-results --runs results/v2/runs
python -m evrp_nl.cli report --runs results/v2/runs --output results/v2/tables
```

These are proposed interfaces; implement them or document actual tested commands. Do not put nonfunctional examples in the final README. Provide a fast smoke run requiring no model downloads and a tiny example solution validated independently. Record disk footprint and artifact availability. Do not assume archive uploads or remote CI succeeded; verify if authorized, otherwise flag pending. A public release or DOI archive is optional and requires owner authorization.

### 5.4 Independent reviewer-style final audit

Produce `docs/v2/FINAL_RESEARCH_AUDIT.md` with claims/evidence matrix:

| Claim | Supporting raw artifacts | Comparator | Dataset and budget | Uncertainty | Status |
|---|---|---|---|---|---|
| Learned screening reduces costly evaluations | paths | B5/B6 | frozen tests | effect + CI | supported/inconclusive/negative/not tested |
| End-to-end quality-time advantage | paths | B5/B6 | frozen tests | effect + CI | ... |
| Physical feasibility under modeled constraints | checker logs | independent validation | all accepted | failures | ... |
| Transfer to unseen physics and sizes | paths | matched controls | locked shifts | effect + CI | ... |
| Competitive official benchmark results | paths | verified refs/external algorithms | 120 cases | gaps/coverage | ... |

Ask these adversarial questions and answer with evidence: Could cheap geometry reproduce the speedup? Did analytical bounds do all the work? Does model overhead cancel call savings? Were best candidates deferred? Is runtime comparable? Did any test leak into learning? Are current references correct? Did modern vehicle profiles eliminate charging need? Does geography actually reflect a road network? Are all accepted moves physically checked? Does any claim imply a stronger solver guarantee than established? Can a different researcher reproduce one complete experiment? Is negative evidence still accessible? Which result would a demanding reviewer reject and why?

Run clean-checkout test and one reproducible end-to-end smoke/mini-benchmark; regenerate main tables from stored raw results; verify expected row counts, figure paths, numbers and hashes; check Git diff and remaining unused files. Record remote CI separately. Test archival recovery for one historical command and one final artifact. If external independent checker or baseline execution is unavailable, state why and constrain claims. If any primary claim cannot be traced to data, remove or weaken it before finalizing.

### Stage 5 gate and final handoff

Deliver one active manuscript, one README, verified code and tests, final cleanup manifest, archive recovery instructions, canonical data/figures/tables/solution files, frozen environment/protocol/source register, and `FINAL_RESEARCH_AUDIT.md`. Include exact git commit, completed/blocked matrix, reproducibility commands, measured results and limitations. No fabricated journal decision, no unsupported SOTA claim, no hidden negative runs. Provide a short owner-facing report recommending submission only if novelty, competitiveness, rigor and reproducibility are actually demonstrated; otherwise recommend targeted additional work or a reframed manuscript.

---

## Source register — starting points for the agent's literature and data audit

Sources below were located in a targeted search for this plan; they are a starting point, not an exhaustive novelty review. Read the primary papers and verify current versions, licenses and comparable problem variants. The agent must record exact citations and findings in `LITERATURE_MATRIX.md` and the data provenance manifest. Do not claim that no prior work has used learning for candidate screening merely because this list is incomplete.

| Source | Why it matters | URL |
|---|---|---|
| Montoya et al. (2017), *The electric vehicle routing problem with nonlinear charging function* | Original E-VRP-NL and benchmark | https://doi.org/10.1016/j.trb.2017.02.004 |
| Froger et al. (2019), *Improved formulations and algorithmic components for the electric vehicle routing problem with nonlinear charging functions* | Fixed-route exact/heuristic evaluation; indispensable prior work | https://doi.org/10.1016/j.cor.2018.12.013 |
| Kullman et al. (2021), *frvcpy: An Open-Source Solver for the Fixed Route Vehicle Charging Problem* | Existing oracle, not a new contribution | https://doi.org/10.1287/ijoc.2020.1035 |
| frvcpy source and package | Verify version, triangle inequality, solver interface and licensing | https://github.com/e-VRO/frvcpy ; https://pypi.org/project/frvcpy/ |
| Froger et al. (2022), *The Electric Vehicle Routing Problem with Capacitated Charging Stations* | ILS and route-pool assembly; uncapacitated comparison references | https://doi.org/10.1287/trsc.2021.1111 |
| DIMACS EVRP challenge | All 120 Montoya instances, solution XML schema/checker, comparison conventions | https://dimacs.rutgers.edu/programs/implementation-challenges/vehicle-routing/implementation-challenge-vehicle-routing/electric-vehicle-routing-problem |
| Wang et al. (2025), *The Heterogeneous-Fleet Electric Vehicle Routing Problem with Nonlinear Charging Functions* | Problem-specific evaluation, ILS/set partitioning; check comparable E-VRP-NL special case | https://doi.org/10.1016/j.trc.2024.104932 |
| Nafstad et al. (2025), *Branch-Price-and-Cut for the Electric Vehicle Routing Problem with Heterogeneous Recharging Technologies and Nonlinear Recharging Functions* | Modern exact nonlinear/time-window approach, charging simplification experiments | https://doi.org/10.1287/trsc.2024.0725 |
| Bacci, Gentile and Pizzari (2026), *On tackling non-linear charging functions in the electric vehicle routing problem* | Contemporary exact modeling and continued Montoya relevance | https://doi.org/10.1007/s11590-026-02319-4 |
| *Electric vehicle routing with heterogeneous charging stations* (2026) | Dynamic tariffs/waiting and strong ILS; future variant, not direct objective comparison | https://doi.org/10.1016/j.cor.2025.107374 |
| Accorsi, Lodi and Vigo (2022), *Guidelines for the computational testing of machine learning approaches to vehicle routing problems* | Benchmarking, compute, reporting rigor | https://www.sciencedirect.com/science/article/pii/S0167637722000244 |
| Li et al. (2021), *Learning to Delegate for Large-Scale Vehicle Routing* | Learned selection of expensive subproblems; important novelty comparator | https://papers.neurips.cc/paper_files/paper/2021/hash/dc9fa5f217a1e57b8a6adeb065560b38-Abstract.html |
| Xin et al. (2021), *NeuroLKH* | Learned candidate lists with classical search; generic screening is not novel | https://arxiv.org/abs/2110.07983 |
| *Learning-Aided Neighborhood Search for Vehicle Routing Problems* (2025) | Related learned search mechanism | https://pubmed.ncbi.nlm.nih.gov/40126947/ |
| *Learning for routing: A guided review of recent developments and future directions* (2025) | Broader learned/OR hybrid landscape | https://doi.org/10.1016/j.tre.2025.104278 |
| *TuneNSearch* (2026) | Recent hybrid transfer learning and local search, not directly comparable EV variant | https://www.sciencedirect.com/science/article/pii/S0305054826000511 |
| *Neural Combinatorial Optimization Algorithms for Solving Vehicle Routing Problems: A Comprehensive Survey With Perspectives* (2026) | Generalization, scaling and comparison challenges | https://pubmed.ncbi.nlm.nih.gov/42479518/ |
| EVRP-TW-D (2026), Zenodo | Real-geography semi-synthetic data; check accessible fields, variant and license before projecting | https://zenodo.org/records/18529191 |
| KIT charging behavior measurements (2026), Zenodo | Measured charging profiles; check vehicle applicability and license | https://zenodo.org/records/17866847 |
| Renault commercial van specifications | Example vehicle calibration; verify usable capacity and test conditions | https://business.renault.co.uk/van-range/kangoo-van-e-tech-electric.html |
| Amazon Last Mile Routing Research Challenge (optional future variant) | Observed delivery operations, not EV benchmark; anonymization and EV augmentation constraints | https://registry.opendata.aws/amazon-last-mile-challenges/ |

Also inspect the current repository's `docs/REINFORCE_ROOT_CAUSE_AND_FIX.md`, `docs/FINAL_ALGORITHMIC_SUPERIORITY_STUDY.md`, `docs/NONLINEAR_FEATURE_ABLATION.md`, `docs/FINAL_STATISTICAL_ROBUSTNESS.md`, `docs/REMAINING_LIMITATIONS.md`, and `results/SCIENTIFIC_RESULTS_AUDIT.md` at the archived v1 reference. They provide important negative results and protocol distinctions; do not lose them during cleanup.

---

## Execution checklist (agent updates the progress ledger, not this original prompt)

- [ ] Stage 1 — immutable baseline, safe cleanup, install/CI, oracle audit, profiling and bottleneck gate.
- [ ] Stage 2 — literature differentiation, proofs, strong classical search, physical datasets and frozen development protocol, headroom gate.
- [ ] Stage 3 — leakage-free labels, simple versus learned ranking, adaptive exact search, development gate.
- [ ] Stage 4 — frozen final experiments, all 120 official instances where executable, locked generalization, independent statistical and feasibility audit.
- [ ] Stage 5 — evidence-aligned manuscript, second cleanup, reproducible artifact and final reviewer assessment.

**Final instruction to the agent:** start with Stage 1, not with a new Transformer. Inspect the real repository and actual environment first, execute and save the evidence, stop at failed gates, and proceed in order. The owner wants a rigorous journal-quality research project, not a codebase full of untested methods or a paper that promises results. Optimize for scientific truth, strong baselines, real measured performance, clear scope and reproducibility.
