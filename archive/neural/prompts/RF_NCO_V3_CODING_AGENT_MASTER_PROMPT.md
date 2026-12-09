# RF-NCO v3 — Research and implementation master specification

**Authoritative instructions for the coding agent | 6 December 2026**  
**Repository:** https://github.com/ayoub-hanif-evrp/HAT-EVRP-NL  
**Working title:** Resource-Frontier-Aware Neural Combinatorial Optimization for Capacitated Electric Vehicle Routing with Nonlinear Charging  
**Working method name:** RF-NCO (verify naming conflicts before publication)  
**Primary publication objective:** a rigorous methodological contribution appropriate for IEEE Transactions on Transportation Electrification or Transportation Research Part C; Computers & Operations Research is a natural alternative if the mathematical contribution dominates. No promise of acceptance.

---

## 0. Read this first: role, scope and rules of execution

You are acting as a senior operations research scientist, mathematical optimization specialist, neural combinatorial optimization researcher and research software engineer. Your job is to implement, test, falsify and, if supported by evidence, establish ONE coherent research method. Do not treat this as a request to accumulate architectures, maximize the number of experiments, or merely make the code run.

Read this entire file before modifying anything. Inspect the current checkout, Git history, existing experiments, environment, available CPU/GPU/RAM/disk and network. The last reviewed public commit was `e4f06883c0ecc3558b1ad4e8c0d501324acdf4db` (6 December 2026); verify the actual current commit and any uncommitted owner changes. The preceding v2 master plan is historical and does not override this specification. Do not overwrite an owner's uncommitted work.

Execute **five stages in order**. Complete each stage's deliverables, run real tests and experiments, independently check its results, fix defects, update the progress ledger and commit a reproducible snapshot before proceeding. Never leave partially implemented interfaces, placeholder metrics, TODOs disguised as features, or an unverified scientific claim. Do not ask the owner for routine implementation choices: use the defaults here, document minor justified changes *before* collecting the relevant evidence, and proceed. If an experiment fails for a technical reason, diagnose it and repeat using fresh output directories. Do not stop simply because the task is lengthy. Use resumable jobs/checkpoints within the available execution environment; report completed work truthfully at session boundaries. Do not claim background work is running when it is not.

There is a necessary distinction between an implementation gate and a scientific gate. Implementation defects must be corrected until the gate passes. A scientific hypothesis can be false: if a preregistered gate fails, perform the one bounded diagnostic/correction specified for that stage, preserve both outcomes, and close the branch as a negative result if it still fails. Do not change the problem, test set, thresholds, architecture family or comparator after seeing confirmation results. Do not bypass a failed scientific gate to produce a fake success. On a terminal scientific failure complete the cleanup, documentation, reproducibility and negative-result closeout tasks in Stage 5, **not** the locked confirmation campaign. Escalate only genuine blockers (missing authorization, unavailable essential resources, unresolved correctness or scientific no-go requiring a new research question). No infinite hyperparameter search. No invented evidence, hidden failures, selective reporting, or implied journal acceptance.

**One proposed method:** one autoregressive customer-routing policy, one continuous nonlinear resource-state engine, one common feasibility/closure protocol. Baselines, mathematical references and ablations are scientific controls, not modules of the proposed algorithm. No DeepSets fleet module, history Transformer stack, REINFORCE retraining, surrogate energy/cost regression, PINN, ACO, genetic algorithm, ALNS, beam-search ensemble, route pool or multi-method portfolio inside RF-NCO. A compact attention encoder and frontier-conditioned decoder are parts of ONE policy. A classical ILS is permitted only as a comparator/teacher; not as hidden postprocessing of RF-NCO. An independent fixed-route charging solver is a validator/reference, not a second learned decision maker. No online model selection or test-instance tuning.

### What previous work tells us

- V1: H2/H4 neural customer construction with exact closed-route charging reoptimization, behavior cloning and several RL variants. Better expected stochastic reward did not consistently improve deployed greedy outcomes. H4 did not convincingly outperform H2. Archive this research rather than restart it.
- V2: safe bounds, cache, exact no-charge shortcut and optimized B2/B4 search were effective. Nine bounded synthetic n=20 neighborhood scans reduced expensive calls from 14,919 to 848 with matching final objectives; this is not a new global algorithm or a verified wall-clock improvement of 94.3%. On six high-charging n=80 development instances, B2 mean restricted time to target was 3.149 s, B4 3.307 s, L2 neural ranking 5.186 s. The frozen learning gate failed. B4 captured 98.97% of pooled best sampled improvement in the earlier headroom diagnostic; the previous relative-regret criterion overstated absolute opportunity. Preserve these results and do not silently reopen Stage 4 of v2.
- The original oracle optimizes a fixed *closed* customer sequence, including return to depot. Its internal plan may change when another customer is appended. It is not necessarily physically infeasible or suboptimal for the current order. Its closure-optimal witness is simply not a sufficient representation of every attainable open-route state. A new frontier-conditioned policy must prove useful information beyond that witness, not claim that the old exact oracle lost feasibility or committed charging in the physical world.
- Existing assets include 120 Montoya instances, 851 diversified synthetic descriptors, 40 geographic projections, reference objectives, 35 independent tiny charging fixtures, `charging.py`, `data.py`, `evrp_v2/bounds.py`, B2/B4 search and tests. Most old experiment-specific code is not required at runtime. Reuse verified foundations; do not carry the whole historical framework into the new package.

### Research question (freeze before training)

Can a constructive neural routing policy exploit the **continuous attainable time–battery trade-off of an unfinished customer route** to choose customers and route boundaries better than an otherwise identical policy that observes only a single charging realization or summary, while respecting payload and nonlinear partial charging and remaining computationally competitive?

The novelty hypothesis is **frontier-conditioned customer compatibility in a neural decoder**, not Pareto dominance, nonlinear charging, attention, RL, or the capacitated EVRP individually. Classical continuous labeling and neural-guided DP already exist. Do not claim to be the first without a source-backed comparison. The scientific claim must survive a same-engine scalar-state ablation, a same-engine simple mathematical policy, and strong classical comparators. If the exact resource engine alone explains gains, attribute them to the engine, not learning. This is combinatorial decision learning, not prediction of energy or costs. The learned model outputs action logits only.

### Canonical research hypotheses and endpoints

H1: The continuous frontier contains useful action-conditional information not available in the scalar representation, measured on naturally occurring states and genuine completion regret, not only hand-crafted examples.

H2: A frontier-conditioned policy improves the *returned complete solution* at matched construction budgets relative to an otherwise identical scalar-state attention policy. This is the primary learning hypothesis.

H3: The effect is material in charging-constrained regimes and transfers to held-out charging curves and instance sizes without reducing feasibility; it should disappear or become small in no-charge regimes (negative control).

H4: The complete RF-NCO method has a credible quality–time trade-off against strong classical algorithms on the same problem. This is a separate competitiveness requirement; H2 alone is insufficient for a broad solver-superiority claim.

Use the exact objective, not sampled reward, feasibility probability, or neural cross-entropy, as the principal performance outcome. Report all endpoints, negative findings and scope restrictions.

---

## STAGE 1 — Freeze, clean, establish the precise problem and data protocol

### 1.1 Preserve and migrate the repository safely

1. Inventory tracked/untracked/ignored files, large blobs, imports, executable entrypoints, tests, configuration references, data provenance, checkpoints and results dependencies. Record current SHA, branch, status, file counts, tracked byte sizes and `.git` size. Check current CI logs, not just local smoke. Run `git diff` and archive user working changes before migration. Never use `git clean -fdx`, `git reset --hard`, force push or history rewriting as a cleanup shortcut.
2. Create a v2 preservation tag and a new research branch (e.g. `research/rf-nco-v3`). Record exact commit IDs. Verify a recoverable Git bundle or equivalent durable archive, including untracked scientific artifacts, hashes, configs and old manuscript. Make a manifest mapping old files to commit/blob/archive URI and SHA-256. Verify bundle and restore a small representative selection, including a historical checkpoint, raw gate output and official XML. A local tag alone is not a durable external archive. If no authorized external storage is available, preserve data in Git history or a verified local backup and report the portability limitation. Do not push or publish new releases without the owner's authorization. Do not purge history.
3. Remove verified dead/duplicate v1/v2 code from the *active* tree after dependency and recovery checks. Candidate historical-only files: `bc_rl.py`, old `model.py`, `train.py`, historical `search/` beam/route-pool implementations, `charging_surrogates.py`, `evrp_v2/ranked_search.py`, `ranking.py`, `ranking_model.py`, old experiment scripts, obsolete reports/figures/tables and redundant checkpoints. These are candidates, not blanket deletion commands. Migrate necessary parsers, oracle, lower bounds, classical comparator, independent simulator, official exporter and regression tests first. Keep old code accessible via frozen archive for historical reproduction and H2 reference if required. Remove only proven regenerable bytecode, scratch, duplicate outputs and stale unused code. Don't remove original data or source notices.
4. Keep the active tree concise. Proposed target layout (modify only for sound packaging reasons):

```text
README.md
pyproject.toml
CITATION.cff
LICENSE                       # only after owner selects license / verifies rights
.gitignore
.github/workflows/ci.yml
rf_nco/
    instance.py               # immutable validated schema; units
    charging.py               # PWL functions and fixed-route reference adapter
    frontier.py               # continuous propagation and reconstruction
    environment.py            # constructive state, masks, actions
    policy.py                 # one attention architecture
    train.py                  # one supervised policy learning procedure
    decode.py                 # one rollout procedure
    validate.py               # independent simulator
    baselines.py              # comparator entrypoints, not production dependencies
    data.py                   # parsers/generators
    cli.py
configs/
    development.json
    confirmation.json
    requirements-*.txt
data/                         # immutable inputs and manifests
    montoya/                 # official immutable inputs or verified fetch script
    manifests/               # descriptor and source hashes; locked splits
tests/                        # independent math + integration + regression
experiments/                  # label generation, profiling, evaluation, analysis
docs/                         # math, protocol, literature, progress, decisions
paper/                        # active manuscript + reproducible figures
results/                      # small canonical tables, manifests, checksums
archive_manifest.json         # recoverable historical evidence, not duplicated blobs
```

The diagram is illustrative. Prefer a single active package, no copy-pasted implementations and no duplicate code for experiment variants. Keep large generated data and checkpoint files out of source control where verified archival storage is available. Aim for <100 MB active tracked content (excluding unavoidable immutable inputs); report actual achieved size and remaining blockers. Preserve historical results including negative outcomes through durable manifests, not dozens of active README reports. No deletion of licensing notices or data with uncertain permissions. If license not approved, record that limitation rather than choosing a license on the owner's behalf.
5. Fix CI properly. Last observed run `47707096158` failed at setup because Python 3.12.10 was unavailable on Ubuntu 26.04. Use a supported Python 3.12 release on an explicit runner (e.g. `ubuntu-24.04`), verify a matching CPU dependency lock and separate Windows lock if needed. Pin validated versions, document exact versions/OS and hashes, avoid unnecessarily installing GPU wheels in CI. Run minimal core and learning smoke tests, `pip check`, import/compile, full unit tests and a tiny end-to-end decode on a fresh environment. Use platform-independent temporary directories. A green local Windows test is not evidence of remote Linux success. If CI cannot be triggered with existing permissions, preserve logs and mark remote verification unresolved; do not claim green CI.

### 1.2 Freeze the mathematical scope: CEVRP-NL

One depot 0, customers C, stations S; homogeneous identical vehicles, unlimited vehicles available, a fixed charge-at-depot policy (full battery at start), deliveries only, no split service, no interior depot visits, every customer served exactly once. Customer demand `d_i >= 0` kg (or consistent load units), payload capacity `W`, battery capacity `B` kWh, service `s_i` hours, route horizon `H` hours. Static directed nonnegative travel times `tau_ij` and energy `e_ij` kWh. Primary energy model is load-independent, deterministic; payload is a separate capacity constraint. Do not introduce estimated consumption, dynamic traffic, time windows, queueing, electricity prices, heterogeneous vehicles or regenerative negative energy. Multiple station visits, including repeated stations and station-to-station transitions, are allowed; no full-charge obligation or discretized charging quantities. Each station has strictly increasing convex cumulative charging time `F_s(q)`, a continuous PWL function on `[0,B]`; charging from `a` to `b >= a` takes `F_s(b)-F_s(a)`. The inverse is a concave energy-vs-time curve. Use kWh and hours internally; explicit Wh conversion for legacy XML. Reject inconsistent curves and unsupported data; do not silently repair physical inputs.

For primary datasets require full directed triangle inequalities for time and energy (not just station intermediaries), nonnegative energy, and strictly positive travel time between distinct nodes, with explicitly documented duplicate-node treatment. Euclidean instances satisfy these premises. Do not claim real road metrics automatically satisfy both; if road data used, verify both metrics for the *same physical path* or exclude unsupported data. Do not combine shortest-time and shortest-energy paths into a fictitious achievable arc. No artificial epsilon to co-located nodes without a documented change of model. Adjacent identical-station visits may be merged; different co-located technologies require careful semantics and are outside the first release unless proven supported.

For route r, demand <= W, duration <= H, SOC in [0,B], start/end depot. Minimize:

```math
Z = sum_r [T_travel(r) + T_service(r) + T_charge(r) + c_vehicle].
```

Primary scenario uses `c_vehicle = 0.5 h` in equivalent working-hour cost units (a designed deployment penalty, not an empirically measured monetary tariff). This discourages unlimited free full batteries. Report objective, total duration, travel, charge, service and vehicle count separately. Freeze sensitivity `c_vehicle in {0, 0.5, 1.0}` on a predefined subset; do not select whichever gives favorable results. No fleet bound in this paper; adding one would invalidate several proofs and feasibility guarantees. Alternative economic weighting needs explicit preregistration. The original Montoya mode is *exactly* its historical uncapacitated problem: W nonbinding, demands zero, c_vehicle=0, original data untouched. Preserve the DIMACS reporting convention of travel+charging (service is a fixed sum only for complete solutions). Never compare primary penalized objectives to published Montoya BKS.

Proof obligations: vehicle payload is independent of charging because energy is load-independent; the route engine need not optimize loading. A singleton feasible witness for each customer plus demand <= W guarantees global coverability with unlimited vehicles; under full metrics and nonnegative energy, removing other required customers and shortcutting preserves feasible completion, so prove the converse if using it for masks. If witness search is incomplete, use UNKNOWN, not infeasible. Explicitly prove under the chosen assumptions that the open prefix can be closed whenever a feasible full continuation exists: skip unserved customers using triangle inequalities and keep necessary station visits, with no increased time/energy and adjusted charging. If not proven for a data class, never use closure failure as a safe mask for that class.

### 1.3 Literature gate — do not rediscover existing work

Read the actual methods sections of the following publications, not only abstracts. Create `docs/literature_matrix.md` with verified authors, year, DOI, source link, access status, exact problem, resource representation, continuous/discrete charging, learned action, propagation, masking, proof, benchmark, objective, reproducibility and precise difference from RF-NCO. Do a forward/backward citation search and query combinations of `neural routing resource frontier`, `Pareto labels attention EVRP`, `nonlinear charging resource extension neural decoder`, `continuous charging state neural combinatorial optimization`, `dynamic programming EVRP learning`, `multi-label EV routing policy`. Search recent 2025–2026 papers/preprints and relevant public code. Distinguish Chao Wang (neural/evolutionary routing) from Weiquan Wang (heterogeneous fleet ILS). No unsupported first-ever claims.

Priority reading (verified discovery links; inspect full text where legally accessible):

- Montoya et al. (2017), E-VRP-NL: https://doi.org/10.1016/j.trb.2017.02.004 — foundational model; not our novelty.
- Froger et al. (2019), improved formulations and fixed-route charging: https://doi.org/10.1016/j.cor.2018.12.013 — charging labels and dominance, relevant algorithmic reference.
- Kullman et al. (2021), frvcpy: https://doi.org/10.1287/ijoc.2020.1035 ; https://github.com/e-VRO/frvcpy — fixed-order oracle, not global optimality.
- Nafstad, Desaulniers & Stålhane (2025), nonlinear resource extension and bidirectional labeling: https://doi.org/10.1287/trsc.2024.0725 — closest mathematical antecedent. Study forward/backward functions, merging and dominance. Do not present existing resource functions as novel.
- Kool et al. (2022), Deep Policy Dynamic Programming: https://doi.org/10.1007/978-3-031-08011-1_14 ; https://arxiv.org/abs/2102.11756 — closest neural/DP conceptual antecedent; compare their heatmap-guided restricted DP to our action-conditioned continuous frontier.
- Uroić & Đurasević (May 2026 preprint), Where to Split and When to Charge: https://arxiv.org/abs/2605.26816 — exact fixed-permutation splitting/charging. Verify objective and charging assumptions before comparison; do not claim joint split/charge DP is new.
- Chao Wang profile: https://www.researchgate.net/profile/Chao-Wang-382 ; AEDRL: https://doi.org/10.1109/TTE.2025.3574546 ; HAA: https://doi.org/10.1109/TVT.2026.3665950 ; interaction-enhanced coevolution: https://doi.org/10.1016/j.asoc.2024.112113 ; ACO-DHI: https://github.com/ACO-DHI/ACO-DHI ; SAEA: https://doi.org/10.1109/TTE.2024.3443515 — inspiration for domain-specific heterogeneous attention and routing/charging coupling. Not a request to reproduce every architecture or borrow a surrogate method. Verify each paper's partial charging and objective; use licensed code only with attribution.
- Kancharla & Ramadurai (2020), nonlinear charging and load-dependent discharging: https://www.sciencedirect.com/science/article/pii/S0957417420305388 — shows capacitated nonlinear variants already exist; our load-independent energy is narrower.
- Froger et al. (2022), ILS and route-pool methods: https://doi.org/10.1287/trsc.2021.1111 ; Wang et al. (2025), heterogeneous fleets: https://doi.org/10.1016/j.trc.2024.104932 — use comparable special cases for published references.
- Bacci et al. (2026), perspective cuts: https://doi.org/10.1007/s11590-026-02319-4 ; Layered graph models: https://doi.org/10.1002/net.22251 — recent exact/approximate formulations and SOC representations.
- Recent direct joint routing/recharging policy with battery swapping: https://www.sciencedirect.com/science/article/pii/S0957417425037315 ; dynamic-aware DRL for CEVRP-TWEP: https://www.sciencedirect.com/science/article/pii/S0306261926010159 — examine their state descriptions and action structure, not automatically comparable.
- Accorsi, Lodi & Vigo (2022), computational testing guidelines: https://doi.org/10.1016/j.orl.2022.01.018 — mandatory evaluation principles.

Write a one-page gap statement: what mathematical representation is established; what exactly changes in the neural compatibility computation; why the scalar witness may be insufficient; why the hypothesis is falsifiable; what closest competing method exists. If identical prior work is found, stop before model development and deliver a precise conflict analysis. Do not disguise existing work through new names.

### 1.4 Dataset protocol — freeze provenance and split roles

Use the following distinct suites. No mixing results across problem definitions.

| Suite | Purpose | Treatment |
|---|---|---|
| Original Montoya 120, n=10/20/40/80/160/320 | Historical comparability | Preserve XML and exact objective; no tuning; already exposed to historical development, therefore not a pristine test |
| New capacity-augmented Montoya | Controlled transfer | Add reproducible demands and W, fixed c_vehicle; new identifiers, no published BKS for original instances applies |
| Fresh capacitated synthetic | Primary training/development/confirmation | Diverse geometry, physical profiles, station density, demand and duration; fixed independent seed bands |
| External-derived capacitated NL | Transfer and realism | Prefer a published capacity+PWL dataset compatible with scope or transparently transform one, then recompute all references |
| Unfiltered stress | Coverage/robustness | Preserve all draws, including unknown and no-solution; no selection on method success |

Sources to inspect and license-check:

- Official DIMACS: https://dimacs.rutgers.edu/programs/implementation-challenges/vehicle-routing/implementation-challenge-vehicle-routing/electric-vehicle-routing-problem .
- Nafstad 2025 benchmark and supplement: https://doi.org/10.1287/trsc.2024.0725 . If time windows are removed to match our formulation, label it a relaxation with different references; do not use original E-VRPTW-NL scores.
- Mavrovouniotis et al. E-CVRP: https://zenodo.org/records/4018763 ; https://mavrovouniotis.github.io/EVRPcompetition2020/ ; https://github.com/Mavrovouniotis/e-cvrp_benchmark_instances . Check actual energy/charging policy, load-dependent assumptions and file semantics. Transform explicitly only if needed; don't claim same benchmark results.
- Hanif et al. 2026 data: https://doi.org/10.3390/data11040083 — Homberger-derived capacity and time-window/charging attributes. Time windows, waiting/prices and nonlinear curves may differ. Use only a named projection and compute new references, if it fits.
- EVRP-TW-D: https://doi.org/10.5281/zenodo.18529191 — semi-synthetic real geography. Existing v2 Census–AFDC points are another projection, not road data or actual deliveries. Only use data compatible with metric assumptions. If unavailable, transparently use verified point projections.
- Existing v2 manufacturer-calibrated scenarios (Renault/Ford) and KIT charging data: https://doi.org/10.5281/zenodo.17866847 . Do not claim measured van curves unless actual matching records are verified. Record source date, vehicle class, usable capacity, power limit, curve interpolation and assumption ranges. Jointly plausible capacity/consumption/speed/demand/service/horizon combinations, not independently arbitrary extremes.

Synthetic generator must vary demand distribution/capacity utilization, spatial clustering, depot location, station density, technology mixes, PWL breakpoints and slopes independently within plausible joint profiles. Stratify by ex ante range-to-region scale, no/low/high charging exposure, payload tightness and horizon tightness. Audit realized charging exposure using independent feasible reference solutions; never relabel strata based on the new policy's success. No-charge control must mathematically ensure no charging is necessary on horizon-feasible routes under its stated physics. Include crossing station curves if supported, varied absolute speeds, and curvature differences within charger types. Do not artificially create cases only where frontier wins. Modern battery size alone does not imply operational realism; calibrate demand and route scale for regional van delivery or field distribution, explicitly state static Euclidean limitations. Primary data are synthetic, not observed logistics records.

Use fresh v3 seed namespaces, e.g. starting 833000000, disjoint from historical 722... and all known seed lists; record actual seeds, attempted draws, input hashes and generation code SHA. Partition by *instance and underlying geography/profile family*, not by route or candidate. Freeze development and confirmation manifests before model selection. The old v2 locked confirmation sets remain frozen for historical study; they are not v3 tuning sets. If repurposing any, document previous exposure and call it a secondary historical suite. Do not access fresh confirmation labels or metrics before Stage 4.

Initial budgeted design (finalize counts using compute and power pilot BEFORE confirmation): training 2,000–10,000 independent instances n=20/40/80 with balanced strata, development >=120 instances including >=30 high-charging n=80, frontier diagnostic separate >=120 instances, confirmation >=300 independently generated instances with >=60 high-charging primary instances, scale >=30 each at n=160 and 320, held-out physics >=60, external transfer >=40, unfiltered stress >=100. Include tiny n=3–8 fixtures and exact optimal controls. Avoid calling a handful of seeds a large sample. Start small and scale only if gates justify it. Report unique instances, parent geometry groups, states and labels separately. If compute cannot support design, predeclare a narrower scope and smaller sample with uncertainty; never silently reduce after seeing outcomes.

### Stage 1 acceptance checklist

- [ ] Archive recovery verified; owner work preserved; before/after active tree inventory and removal manifest available; no dead imports.
- [ ] Clean install, dependency check, core tests and legacy oracle regression pass; CI status verified or blocker recorded.
- [ ] Exact problem, objective, units, assumptions, masks, data schema and reference semantics frozen; no scope creep.
- [ ] Prior-art matrix and distinct contribution hypothesis written; no unresolved duplicate claim.
- [ ] Fresh data protocol, source hashes, licenses, split IDs and metrics committed; confirmation locked.
- [ ] `docs/stage_01_report.md` and progress ledger updated; commit SHA/tag recorded. Proceed only if scientific and correctness foundations are defensible.

---

## STAGE 2 — Continuous nonlinear resource frontiers: mathematics, implementation, proofs and headroom

This stage is the central scientific feasibility test. Do not train an attention model yet.

### 2.1 Define the exact open-prefix state

An open prefix `p=(0,i1,...,ik)` fixes the order of already selected customers, not the station sequence or charge amounts. Its frontier contains all nondominated feasible `(t,q)` immediately after serving `ik`, where t is elapsed hours, q is remaining kWh. Stations may occur between consecutive required nodes. No future customer is visited and no depot return is included in the open frontier. Initial frontier at depot is the singleton `(0,B)`. The cumulative served demand is fixed by p, not by charging decisions. Remaining customer set and current location are part of the environment state. Completed routes contribute exact closed objective only. Open-route resources are *planning possibilities*, not multiple physically executed paths. The final station sequence and charge quantities are selected when closing the route. Never describe this as online adaptive driving under uncertainty.

For implementation use an exact-energy function `G_p(q)=inf{t : reach last customer after service with exactly q}` on its feasible domain; unreachable energy is +infinity. Its nondominated attainable lower envelope defines the frontier. Alternatively use the monotone at-least-energy function `V_p(q)=inf_{x>=q} G_p(x)`; if so prove each transfer and preserve an attaining actual SOC/backpointer. Do not mix exact-energy and at-least semantics. A frontier is not a fixed SOC grid and may consist of piecewise-linear segments and isolated points; the envelope can be nonconvex and disconnected. Do not assume all envelope segments are convex. Do not encode a convex hull if it inserts unattainable states.

For a travel arc u→v with energy e and time tau, exact-energy transfer:

```math
G_v(y) = G_u(y + e_uv) + tau_uv,  0 <= y <= B-e_uv.
```

If v is the required customer, add s_v once after travel; do not add it at station or depot. At station s, the charging operation is the min-plus transform:

```math
H_s(y) = min_{0 <= x <= y, x in dom G_s} [G_s(x) + F_s(y) - F_s(x)].
```

It includes no-charge (x=y). Compute with exact piecewise-linear intersections and running minima of `G_s(x)-F_s(x)` over x<=y; preserve domains and provenance. Alternative incoming walks combine by pointwise minimum. For nondominance: at the same current physical node and same required-prefix/other discrete resources, `(t1,q1)` can dominate `(t2,q2)` if t1<=t2 and q1>=q2. Prove the ability to mimic any continuation with no greater time: travel consumes equal nonnegative energy, at a station target at least the prior departure SOC by charging only if needed, with nondecreasing F, and no upper constraint on SOC other than B. If exact final SOC equality is required, this dominance does not preserve exact-energy functions; prove it preserves the attainable-at-least envelope and objectives. Keep witnesses, don't erase information needed to reconstruct a valid plan. Use conservative numeric tolerances and explicit tie-breaking. No approximate dominance for correctness claims.

Extension from last required node u to next customer j is a transfer through any feasible station walk, followed by j service; do not restrict to one station or forbid repeats without a theorem. Closing is the same transfer to depot with no service and minimum feasible elapsed t<=H; payload already checked. Reconstruction follows predecessor arcs, charge amounts and exact piecewise segment provenance to retrieve a concrete route. Closing objective equals optimal fixed-order charging duration under the model if the frontier is exact. Station visits have no capacity restrictions. Drop labels with t>H; because time is nonnegative they cannot recover. Prove station-loop treatment; positive distinct-node travel lower bound and H give a finite (possibly enormous) upper bound on number of arcs. No arbitrary repeat cap. Adjacent identical station charges telescope. Repeated station visits and different technologies can matter. An unexplored label, timeout or memory exhaustion is UNKNOWN, never INFEASIBLE.

### 2.2 Implement a trustworthy exact engine before optimizing

1. Implement independent small-domain station-walk enumerator and continuous PWL optimization for a fixed walk and optional terminal SOC requirement. Reuse the audited v2 tiny continuous reference only after checking independence; no use of the production frontier routines for the independent mathematical reference. Use exact rational fixtures where possible. For fixed path, use charging-energy breakpoint vertices, or a separately formulated piecewise linear MILP with verified optimal status. Include fixed terminal SOC lower bounds as additional constraints. Enumerate station walks with a mathematically justified horizon bound; record timeouts. Verify independent reference on analytic cases. A uniform grid is not an exact reference.
2. Implement PWL primitives: immutable segments (domain endpoints, affine coefficients, source and reconstruction rule), evaluation, shift/truncate, breakpoints, envelope intersections, min-plus charging transform, nondominated pruning and backtracking. Unit tests for identical slopes, ties, crossing curves, disconnected domains, singleton domains, interval endpoints, near-zero charge, tiny slacks and floating-point roundoff. No merging across gaps. Test operation composition against analytic reference and brute small paths.
3. Implement incremental gap propagation through reachable stations. Start with correct label-setting/label-correcting implementation based on verified resource extension methods; use precomputed travel/energy reachability, PWL charging transforms, horizon pruning, safe lower bounds and dominance. Track discrete path/station memory if needed for correct dominance or reconstruction. Termination argument and worst-case complexity must be documented. A cheap exact direct-route shortcut applies when no-charge attains the closed-route lower bound; **do not use it to discard useful high-SOC open-prefix alternatives**. Distinguish closed optimal evaluation and open frontier. Cache immutable prefix frontiers and instance fingerprints; do not include future customer labels or allow cross-instance contamination. Reuse frontier on append rather than reconstruct all preceding states. Ensure branches share immutable data, not mutable backpointers.
4. Optimize only after correctness: profile segment operations, station relaxations, dominance, reconstruction, allocations, cache hit/miss, peak bytes and candidate count. Bounded LRU and deterministic eviction; log segment/label growth. If full exact frontiers impractical, implement ONE explicitly named approximate representation (e.g. witness-preserving compressed frontier) only after analyzing error and writing a revised development protocol before evaluation. It must retain actual attainable states and reconstruct a feasible plan, not optimistic interpolation. Approximate failure is UNKNOWN and cannot justify an infeasibility mask. Use the existing full fixed-route oracle as an exact fallback only for unresolved feasibility/closure, report its overhead, and distinguish exact-frontier versus approximate-frontier results. Do not silently label approximate math exact. If approximation changes the central hypothesis, stop and report for owner approval before claiming the intended method.
5. Expose a small API, e.g. `initial_frontier(instance)`, `extend(frontier, customer) -> FrontierResult(status, frontier, counters)`, `close(frontier) -> RouteResult`, `sample_tokens(frontier, K) -> tensor, mask`, `validate_route(plan)` and `validate_solution`. Status enum includes FEASIBLE, PROVEN_INFEASIBLE, UNKNOWN/TIMEOUT/ERROR (prefer separate codes). Store units and input fingerprint. Policy cannot alter feasibility rules. Keep full continuous engine in float64; normalized model inputs may be float32. Define tolerance explicitly (legacy 1e-7 hours, legacy energy tolerance 1e-7 Wh; translate carefully; do not use a single unitless epsilon). Validate all boundary cases independently. Do not declare feasibility if witness cannot be reconstructed.

### 2.3 Required mathematical tests and evidence

- Hand-built example: same prefix endpoint, two nondominated attainable states where earliest arrival has insufficient SOC for a valuable next action while a later high-SOC state can take it. Construct a **real instance** with explicit geometry, energy, travel, PWL curves and horizon; verify via independent reference. Include a second example where closure-optimal witness differs from best continuation. Show no-change negative control where no charging is needed. A conceptual pair of arbitrary (t,q) values is not evidence.
- Compare at least 200 tiny independently enumerated prefix/gap cases across multiple station walks, including repeated stations, different technologies, crossing curves if supported, asymmetric metric cases, no stations, infeasibility, equality at B/H, two customer visits, and disconnected domains. For many SOC thresholds (all breakpoints, adjacent intervals, random interior points), compare minimum achievable time with independent constrained reference and verify returned actual energy. Closed cost equality alone is insufficient to validate an entire frontier.
- Compare at least 1,000 closed customer orders across original and fresh physics profiles to `frvcpy`/verified fixed-order adapter; classify oracle disagreements using tiny independent reference where possible. Log all disagreements, do not exclude difficult profiles. The prior adapter has known limits for crossing curves/directed metrics: validate those before enabling them. Tolerance 1e-7 h or justified numeric scale; separate exactness status and physical validation. Need zero unexplained feasibility disagreement and zero invalid accepted witnesses in the supported domain. A finite test suite is empirical validation, not a proof of universal correctness.
- Tiny global optimality controls n=3–8: enumerate customer partitions/orders with exact charging and capacity (or independent exact MILP with proven optimum). Build subset DP reference: for each nonempty capacity-feasible subset, minimize fixed-order route cost over its permutations, then minimize sum over disjoint subsets plus c_vehicle. Restrict by smallest uncovered customer for canonical partitions. Use only solved-to-optimality cases as exact gaps, record timeouts. Include all-customer, singleton and capacity-tight examples. Validate objective components and service accounting.
- Performance: measure repeated prefix appends and close, cold/warm memory, per-instance size, charging regime, peak segment count, p50/p95 time; compare to old repeated closure evaluation at the *same set of candidate actions* (not just single-route timing). Include feature extraction, candidate trials, cache and verification. Use common time caps. Avoid comparing new approximate engine to exact old oracle as equal fidelity.

### 2.4 Headroom diagnostic: does the representation actually matter?

Use the separate >=120-instance development diagnostic set, with at least 30 high-charging n=80 cases and balanced low/no-charge controls. Collect independent prefixes from deterministic greedy, randomized feasible construction and a strong classical teacher, with early/middle/late route positions, distinct physical profiles. Use predeclared sampling (e.g. at most 8 prefix states per instance/trajectory; deduplicate; include failures) to avoid thousands of highly correlated states dominating inference. Freeze candidate sets and common feasible action masks from the exact engine.

Compare the following representations on the *same exact frontier engine and action universe*:

- S: scalar closure-optimal witness at last customer (elapsed time immediately after customer and actual SOC, not after depot); includes exact closed duration, remaining payload, location and ordinary instance inputs. If several witnesses tie, deterministic tie rule. Can get witness from same frontier close/backtrack. This is the strongest historical-style scalar control, not a strawman.
- E: earliest-arrival witness plus maximum reachable SOC and min closure duration (small aggregate summary; no complete shape). Strong low-dimensional control.
- F: full frontier and action-dependent transfer quantities. In diagnostic, use actual frontier-derived candidate information, not a trained model.

All scalar policies may choose any action the common full engine can extend; do not artificially restrict them to a committed charging witness. Separately measure what a *physically committed* witness would miss, as a mechanism illustration only, never as a causal estimate of representation gain. Compute candidate completion outcomes with an independent bounded continuation procedure for all candidates on tiny cases and a frozen candidate sample on larger cases; include CLOSE. Use matched seeds and equal continuation budgets, actual resulting complete objective, failure rates, and confidence intervals. A candidate's oracle extension feasibility or immediate duration is not a full continuation value. Completion rollouts are approximations unless proven exact, and their selection bias must be measured. Same teacher/completion policy for all representations.

Predefine deterministic nonlearning priorities from scalar summaries and frontier (e.g. time to j + cheapest return, and feasible slack/energy accessibility from multiple states; both use payload and future station information). Record best sampled action, absolute and relative regret, best-vs-second margin, fraction of decisions with material difference, downstream realized objective and coverage. Measure counterexamples where scalar summaries are equal/close within predeclared tolerance but frontier-based continuation preferences differ; don't claim exact collisions from arbitrary normalization. Assess whether frontier shape beyond simple extrema matters. Analyze how often capacity or no-charge constraints dominate the action anyway. Report per-instance aggregates, not only pooled state counts.

**Gate G2 (preregistered development target, not guaranteed):** after independent correctness, show a plausible absolute opportunity: on high-charging diagnostic instances, a frontier-aware nonlearned action rule or frontier-aware limited lookahead improves actual complete objective versus the strongest scalar rule by >=1% mean paired relative objective OR reduces regret by >=0.5% of reference full solution objective in at least 20% of independent instances, without feasibility loss. Report instance-bootstrap 95% intervals and absolute minutes/hours, not merely relative regret among tiny gains. Also require p95 frontier update/closure times and memory to fit a practical budget declared after initial profiling but before headroom evaluation (default target n=80 complete construction <=5 s median on CPU and <=15 s p95, <=1 GiB frontier-specific peak memory; these are engineering targets, revise only prospectively). A full-information lookahead must be labeled computational diagnostic, not free production policy. If only hand-crafted counterexamples show benefit, G2 fails. If no-charge controls improve equally due to unrelated differences, investigate confounding. A single bounded correction may fix an identified implementation defect or fairness issue with a fresh diagnostic subset. No model training on G2 failure. Preserve negative outcome and close out.

### Stage 2 acceptance checklist

- [ ] Proofs of resource extension, dominance, closure, finite termination, reconstruction and any approximations documented in `docs/frontier_math.md`.
- [ ] Independent open-frontier verification and closed-order regression completed; zero unexplained errors, all accepted witnesses validated.
- [ ] Tiny optimal reference and adversarial fixtures committed; profiling and growth analysis reproducible.
- [ ] Headroom raw data, absolute effects, uncertainty, strong scalar controls, time/memory and G2 decision recorded.
- [ ] `docs/stage_02_report.md` completed and frozen. No policy training until G2 passes.

## STAGE 3 — One resource-frontier-conditioned neural routing policy

Proceed only after G2. The architecture must remain focused and scientifically interpretable. Do not launch a broad architecture search. Implement the same policy family for the primary method and its controlled scalar ablations.

### 3.1 Environment and one action space

State at construction step:

```text
instance I: immutable travel, energy, demand, station curves, B/W/H/c_vehicle
unserved U: set of customers not yet assigned
closed_routes: verified customer and charging plans, exact accumulated objective
open_order p: tuple of customers on current vehicle, last node u
remaining_payload w = W - sum(d_i in p)
frontier G_p: exact attainable open time-SOC envelope and witness provenance
```

Actions: choose one customer j in U to append to p, or choose CLOSE to return the current vehicle to depot, reconstruct its optimal charging schedule, record objective and start a fresh vehicle if customers remain. No station-selection action, no discretized charging-action head and no energy-prediction output. Charging remains mathematically optimized within the constructive environment. No empty-route CLOSE, no duplicate customer, no interior depot. If U empty and p nonempty, close automatically; if both empty, terminate. Finite action sequence: n customer selections and at most n closes. Do not count rejected probes as actions; report them as evaluation work.

The model predicts a categorical routing distribution over customer nodes and CLOSE. Static hard masks: already served, demand > remaining payload, certified lower-bound route duration failure. Exact dynamic feasibility: append and verify that some state can return to depot within H; only use this as a proof of impossibility under Stage 1 closure/metric premises. Exact masks and lazy candidate tests are different implementation strategies; select one default as follows:

- Default **lazy exact verification**: compute logits over cheap-safe candidates, try the highest ranked candidate (greedy) or sample from logits without replacement (stochastic evaluation), run `extend` and closure check, reject only proven infeasible candidates, try the next ranked candidate. Cache trial results during that decision. CLOSE is allowed only for nonempty, validated closable p. Never mark UNKNOWN as impossible; on unresolved extension use the separately audited full fixed-order oracle for closure/feasibility if allowed, and continue with a mathematically consistent frontier (do not pretend a scalar fallback reconstructs a full frontier). If the required frontier cannot be constructed, close the current valid route or return a documented incomplete/error result; record recovery and lost actions. A conservative early close due to resource limit is a heuristic decision, not a mathematical impossibility.
- If lazy verification causes excessive overhead, a single predeclared eager exact-mask control is allowed during development to measure trade-off, not a second production algorithm. Freeze one default before confirmation. All neural controls share identical verification, fallback, tie rules, action ordering and budget accounting. Any cheap-return test must be certified safe; heuristic scores may order but not hard-prune potentially feasible actions.
- For covered instances, singleton start feasibility plus unlimited vehicles permits a simple feasible completion in principle. If a decoder exhausts its budget, report incomplete unless an explicitly defined same-policy continuation or emergency singleton completion was invoked. If emergency singleton completion is enabled, use the same mechanism for all methods, include full cost/time and report its frequency separately. No hidden repair/metaheuristic.
- A full candidate frontier can contain alternatives that are not individually closable at that step. Do not accidentally delete open-state information using the closure-optimal plan alone. If trimming individually nonclosable labels, prove they cannot help any feasible future continuation under the supported full-metric assumptions, and test independently.

### 3.2 The architectural contribution: action-conditioned attention over a charging frontier

Use one compact encoder–decoder attention policy (initial d=128, 4 heads, 3 static encoder layers, dropout=0.0; adjust only through a documented small development choice). PyTorch, deterministic seeds, masks, numerically stable softmax. Encode the problem once per instance. Customer/depot and station inputs may use separate linear projections with a common latent dimension; no separate neural solvers. Stations are not selectable routing actions, but their positions and charging curves must affect customer compatibility.

**Static encoder:** node embeddings include type, normalized coordinates where valid, demand/W, service/H, depot travel/energy; station embeddings include technology-independent physical curve descriptors. Represent the full PWL curve by ordered breakpoint pairs `(q/B, F_s(q)/H)` with a mask and segment slopes normalized to physically interpretable power/capacity units. A small shared breakpoint projection and masked pooling is sufficient; preserve absolute rate, not just normalized curve shape. Fix the maximum supported number of breakpoint tokens from the supported input domain or use variable padding; never silently discard breakpoints. Use travel and energy arc descriptors as attention biases or pair features; do not assume Euclidean distances when directed metric inputs are used. Keep the static encoder identical across neural controls. Permit station–station interactions: forbidding them would conflict with multiple charging stops.

**Frontier tokenization:** the exact continuous envelope lives in the environment, not in the neural tensor. Derive a compact observation, default K=16 tokens, representing actual nondominated feasible witnesses. Sample deterministic SOC/time anchors across the attainable domain, include endpoints, selected PWL knees and closure-optimal witness if it lies on the frontier; allocate remaining slots to largest gaps or evenly spaced domain positions with a documented rule. Do not interpolate across disconnected domains or feed unattainable states. Store actual witness q,t, local segment slope or span if valid, horizon slack `(H-t)/H`, current payload fraction, plus masks. Exact math is unaffected by token compression. Quantify token coverage, errors in approximate observation and whether critical knees were missed. K=1 and aggregate extrema are controls. Use K=8/16/32 only as a tightly limited development sensitivity, default 16 unless evidence supports a single alternate choice. No uncontrolled model search. Duplicate padding tokens must be masked, not interpreted as extra probability mass. Prefer equal-length shared tensor allocation for matched controls, with padded masked positions; separately report true computational differences.

**Candidate-frontier compatibility:** let h_j be static embedding of candidate j, h_u embedding of current location, g graph/context summary (ordinary masked mean of unserved embeddings is enough), w/W remaining payload. For frontier token k use shared projection of t_k/H, q_k/B, slack and local slope. Derive deterministic features for hypothetical travel u→j: normalized time, energy, direct energy slack `(q_k-e_uj)/B`, direct arrival time slack `(H-t_k-tau_uj-s_j)/H`, remaining capacity after j, and cheap reachable-station information (e.g. whether a station can be reached from u at q_k, station detour/energy and time lower bounds). Include static candidate-to-station context from encoder. These are known input/derived facts, not predictions. A directly unreachable j may still be reached via stations; direct reachability is a soft feature, not a hard mask. Station-access features may use cached reachability/bounds and a deterministic small nearest-station list for observation only; exact engine still considers all allowable stations. Do not require full expensive candidate frontier evaluation just to construct logits.

One proposed implementation of the novel compatibility operator (write exact shapes and equations in `docs/policy_math.md`):

```math
c_j = W_c [h_j, h_u, g, w/W, d_j/W, static_arc_features(u,j)]
z_k = W_f [t_k/H, q_k/B, horizon_slack, segment_descriptor]
b_jk = w_b^T phi(known_candidate_resource_features(j,k))
alpha_jk = masked_softmax_k((W_q c_j)^T(W_k z_k)/sqrt(d_h) + b_jk)
m_j = sum_k alpha_jk * (W_v z_k)
logit_j = C * tanh(w_o^T phi([c_j,m_j]))
```

Here phi is a small shared nonlinear projection, `C` is a fixed logit clipping constant (default 10), and the attention may be multihead. CLOSE gets its own ordinary token/compatibility with the same frontier information and exact closure-duration feature if supplied to all variants. No distinct cost-regression or feasibility-prediction head. This is not generic pooling: each candidate attends differently to the attainable trade-offs. The intended scientific distinction is action-conditional frontier interaction, not token count alone. Document symmetry/permutation equivariance for customer relabeling and deterministic frontier ordering. Test variable n, station count and token count, all-masked prevention, padding, batch vs single equivalence, demand and SOC normalization, gradient flow and no future leakage.

**Important design constraint:** do not feed teacher future routes, selected action outcomes, exact candidate completion cost, future station stops, or optimum labels as policy features. An exact closed-prefix witness is allowed for historical scalar control; it contains hypothetical return consequences but not future unserved customer visits. All features must be computable at inference with the same budget and access. The proposed F policy sees exact frontier tokens; same-engine scalar controls may see current exact closure cost and strongest aggregate summaries. If F also receives new station features, give them to controls. A positive result must isolate the frontier-conditioned operator.

### 3.3 One training procedure — cost-sensitive imitation of routing decisions

Do not start another RL study. Use a single supervised **cost-sensitive policy imitation** procedure, learning customer/CLOSE decisions from good feasible completed routing solutions and bounded continuation labels. No network predicts energy, route cost or value; costs are supervision used to form target action probabilities. This avoids rewarding sampled improvements that fail to transfer to greedy inference. Train for the actual deployed policy.

1. Generate feasible teacher solutions with a strong adapted classical search (e.g. existing B4-based capacity-aware ILS with exact charging and fixed budget; evaluate teacher quality against exact tiny optima and published compatible references). Include independent starts to avoid teacher ordering artifacts. For uncapacitated Montoya preserve original objective; in primary capacitated data include c_vehicle and demand. Do not use test/confirmation instances for teaching. Do not call heuristic teacher optimal except for certified tiny cases.
2. Convert each teacher solution into customer/CLOSE action sequences. Canonically order routes or deterministically sample route-order and orientation symmetries only when objective/physics preserve them; reversal is not generally valid for asymmetric time/energy or nonlinear charging. Recompute frontier as each action occurs; every action must be feasible under the environment. Validate teacher solution and reconstructed routes. Preserve alternative high-quality completions and record how ties are handled. No leakage of the teacher's future charging choices into the input.
3. For sampled prefix states generate candidate-action outcomes using bounded continuation from the *same state*: a small predeclared candidate set including expert action, CLOSE if legal, and alternative feasible customers chosen by cheap heuristic and stratified random sampling. Use common completion policy/seeds and equal continuation budget. For tiny n solve exact remaining combinatorial completion using verified DP/enumeration if tractable. For larger n labels are teacher-rollout costs, not exact cost-to-go. Record status, per-action objective, reference best, budget and sample probability. Keep raw failed continuations; exclude UNKNOWN from soft-target normalization rather than label infeasible. Every label state has at least one witnessed completion; if not, log and exclude with count, investigate systematic selection. Use the *same* state/action target records for F and all scalar neural controls. A training dataset containing only teacher-success states is biased; include bounded off-teacher feasible prefixes generated by fixed classical randomized policy, not confirmation data.
4. Form targets over the labeled candidate set A_l:

```math
p*(a|s) = exp(-(J_hat(s,a)-min_b J_hat(s,b))/T_s) / sum_{b in A_l} exp(-(J_hat(s,b)-min_c J_hat(s,c))/T_s)
Loss = -sum_{a in A_l} p*(a|s) log pi_theta(a|s; A_l)
```

`J_hat` is complete solution objective under the frozen continuation procedure (including previously closed routes). Subtract common incumbent/reference terms for numerical stability. Normalize regret by a per-instance objective scale or choose a frozen temperature in hours after train-only pilot. Candidate-set-restricted softmax is explicit; unknown or unevaluated actions are not negatives. For ordinary expert-only states use standard cross entropy over full allowed candidate logits with the expert target; choose and freeze the mixture ratio (default 50% expert-only/50% cost-sensitive states by state count, equal total per-instance weighting). Report fraction of labeled alternatives and target entropy. Do not treat alternative labels as global optima. If using class weights or sample weights, freeze and report them. No RL reward, value critic or surrogate head.
5. Train on independent instances, split by parent geometry/physics. Seed model initialization, training data, shuffling, teacher construction and decoder separately. Initial optimizer AdamW, lr=1e-4, weight decay=1e-4, batch 64 states (adjust batch for memory using gradient accumulation with same effective batch), max 60 epochs, gradient clip 1.0, validate every epoch, early stopping patience 10 on returned greedy feasible objective/coverage across a fixed development subset, not training loss alone. Save optimizer state, RNG, data/config/hash and epoch journals. Default 5 independent model seeds; add more before confirmation if power analysis and compute permit. Use identical parameter count within ~5% and matched training examples/compute for F and scalar controls; report exact counts, GPU hours, memory, energy if measured, and all tuning time. If compute limited, first run tiny overfit sanity then one-seed pilot, then full paired development. No best-seed cherry-picking.
6. Checkpoint selection: predefine lexicographic priority coverage first, then mean paired complete objective on common feasible development cases, then lower compute. Separate calibration/architecture development from untouched confirmation. Freeze one architecture/config/training schedule once; use all seeds in reported inference, not an ensemble. The production solver uses one checkpoint per run. No online fine-tuning.

### 3.4 Baselines and ablations (not components of RF-NCO)

Use the smallest scientifically sufficient suite. Every comparator shares the problem definition, independent validator, objective and relevant budget. Do not hide weak or strong controls.

| ID | Definition | Question answered |
|---|---|---|
| C0 | Deterministic capacity/charging-aware greedy using same frontier engine | Can simple mathematical routing do the job? |
| C1 | Strong capacity-aware classical ILS using existing B2/B4 screening and exact fixed-order oracle; strengthen and tune only on development | Is complete proposed method competitive against a serious classical method? |
| C2 | Tiny exact global reference (certified n<=8 where tractable) | How far are all methods from optimum? |
| S1 | Same encoder/decoder size and action engine, one closure-optimal witness token | Primary causal control for frontier vs scalar state |
| S2 | Same policy with strongest scalar/aggregate summary (earliest arrival, max SOC, closure cost, payload), same inference access | Does full shape add value beyond extrema? |
| F0 | Same frontier tokens and features, candidate-independent masked pooling instead of candidate-conditioned attention | Is action-conditioned frontier compatibility useful? |
| RF-NCO | Full proposed policy, shared frontier engine, action-conditioned attention | Main method |

C1 must be credible: preserve capacity checks in all insertion/relocate/swap/2-opt*/split/merge operations, correct vehicle penalty on route elimination/addition, shared exact evaluator and independent validator, comparable initialization, meaningful perturbation/regret repair, run to budget. Check if an external strong compatible implementation is available, including Froger/Wang comparable special cases; use it when license, problem and hardware permit. Published reference objectives are not executable matched-runtime comparisons. H2 historical checkpoint may be reported on original Montoya under its own clearly named protocol, never as main capacitated baseline or as a substitute for C1. Adapt AEDRL/HAA or another established neural baseline only if executable, licensing and mathematical comparability are established; use exact same charging engine and action budget for an explicitly named adapted version. Do not claim to reproduce Wang's algorithm by relabeling S1. If no equivalent public neural code exists, document and justify the matched attention controls; no fake baselines. Limit optional comparator work to one relevant baseline.

### 3.5 Development evaluation and gate G3

Evaluate every training seed on all predeclared development instances. Primary inference is **one greedy decode** (not best of several, no postprocessing). Secondary inference may use a fixed 16 independent samples from the same policy with a matched wall-time/candidate-trial budget, choose best independently verified solution; do not claim greedy superiority from best-of-16. If sampling is much slower, report trade-off. Run C0/C1 under common time budgets, including initialization, all verification, loading and feature construction; use same CPU core policy for primary wall comparison, with optional GPU timings separately. Distinguish training time from per-instance inference and report amortization.

Primary population: high-charging capacitated development instances at n=40 and 80 (at least 30 independent n=80, predefine balanced primary subset); compare RF-NCO to S1 and S2 with paired full objective. Secondary: no-charge, low charge, tight capacity, all-size coverage, tiny exact gaps, time-to-quality and external feasibility. Ensure scalar controls' parameter counts and teacher data match. Analyze negative controls: K=1, candidate-independent pooling, frontier token shuffling (permute state associations intentionally on development only, not legitimate data augmentation; avoid masking/physics leakage), charge-free cases. If feature perturbation creates out-of-distribution inputs, describe it as sensitivity, not causal proof. Measure accuracy of top action versus teacher only as a diagnostic; never substitute for objective.

**G3 preliminary criteria (freeze exact test before training):**

- Every returned solution passes independent physical and payload validator. On witnessed core development data, >=99% complete feasible solutions and no loss of coverage vs the strongest matched scalar neural control; failures must remain in denominator. Predefine treatment of timeouts and unknown; do not average only favorable jointly feasible cases without coverage and sensitivity.
- At least 1% lower mean paired full objective for RF-NCO versus **both** S1 and S2 on high-charging primary population, with instance-clustered 95% CI supporting a positive difference against the strongest control. Point estimate target is not a guaranteed true effect. Also evaluate F0; claim action-conditioned novelty only if F versus F0 is positive with useful uncertainty, not just K>1. Report minutes, objective components and size/charging interactions.
- Same greedy decode count and matched wall budget comparison; measured benefit must not be explained solely by extra candidate verification or larger model. Target median runtime no more than 1.25× strongest scalar control at matched fidelity, with p95 and memory reported. If quality improves but time exceeds this target, show an actual quality–time Pareto benefit before deciding, using predeclared alternative endpoint rather than retroactively changing goal. Default: no pass if both quality and runtime criterion fail.
- Against strong C1, credible trade-off on primary cases: predeclare matched time endpoint and practical quality noninferiority margin (default <=2% worse mean objective at same budget with comparable coverage), or achieve same target quality materially faster (default >=20% lower restricted mean time with no coverage loss). If the learning mechanism succeeds but complete solver is not yet competitive, classify as mechanism-only positive; do not claim competitive solver or unlock broad superiority confirmation. A narrower research report would require a separately frozen protocol and owner approval.
- No-charge cases: <=1% mean objective deterioration and no coverage loss; improvement expected to be concentrated in actual charging regimes, but report results even if contrary. Demonstrate effect across independent instances, not just model seeds. Statistical inference groups all seeds/replicates by underlying instance; account for related layouts. Five seeds are not five independent datasets.

One bounded correction only after initial gate failure: investigate a specific falsifiable cause (e.g. erroneous token sampling, feature mask, teacher label imbalance, or cost-dominated latency). If technical correctness bug, repair and rerun all affected development methods. If scientific/architecture correction, preregister one narrow change to the single compatibility mechanism or tokenization, same data roles, fresh development subset, all matched controls and budget; preserve first failure. Do not switch to RL, GNN, evolutionary search, surrogate learning, additional heads or hybrid portfolio. If G3 remains negative, close this research branch and deliver negative report. Do not keep training until lucky.

### Stage 3 acceptance checklist

- [ ] Single production policy, equations, feature contracts, inference and reproducible training CLI; model only outputs actions.
- [ ] Same-engine S1/S2/F0 controls and strong C1 comparator implemented and tested, no hidden repairs or differing mask semantics.
- [ ] Teacher generation, labels, data manifests, training logs, checkpoints, seed-level objectives, timing and coverage saved and independently checked.
- [ ] G3 numerical results and uncertainty reproduced from raw data, exact model/config selection frozen; all failures retained.
- [ ] `docs/stage_03_report.md`, `docs/policy_math.md`, checkpoint hashes and gate decision committed. Proceed to Stage 4 only on a valid G3 pass.

---

## STAGE 4 — Locked comprehensive scientific evaluation

This is confirmation, not development. Record signed-off code/config/checkpoint/data hashes and Git commit. Copy the frozen analysis plan to the output manifest. Verify no overlap of parent geometry, data hashes or seed namespaces with development. Do not change settings after opening confirmation. If a genuine correctness defect invalidates the experiment, retain invalid output with reason, fix, and preregister a new independent confirmation population; do not tune on failed confirmation.

### 4.1 Experiment matrix

| Campaign | Cases | Main purpose |
|---|---|---|
| A — Primary independent capacitated confirmation | >=300 total, >=60 high-charging primary, n=20/40/80 | Causal frontier benefit and competitive quality–time |
| B — Original Montoya 120 | all sizes 10–320; exact original objective, W nonbinding, c_vehicle=0 | Comparison to verified historical references, not fresh holdout |
| C — Capacity-augmented Montoya | all 120 if practical, new IDs and demands | Transfer to controlled derived cases; no imported original BKS |
| D — Scalability and unseen physics | >=30 n=160, >=30 n=320, >=60 unseen profile cases | Test size extrapolation and nonlinear charging-shape transfer |
| E — External-derived / geographic projection | >=40, supported model only | Generalization beyond training geography, honest realism limits |
| F — Unfiltered stress and sensitivity | >=100 draws, c_vehicle sensitivity on predefined subset | Robustness, unknown/failure coverage, objective dependence |
| G — Tiny exact optimality | all preregistered solvable tiny cases | Valid optimality gaps and correctness |

Do not evaluate every ablation on every expensive campaign by default. Main A: C0, C1, S1, S2, F0, RF-NCO; B–F: C1, strongest scalar control and RF-NCO, plus C0 if needed. G: all relevant methods and exact reference. Freeze exact matrix and counts based on available compute before opening test results. If scope smaller, explicitly report it; no claiming full 120/large-scale/real-world evaluation without actual data. Use >=5 independent training seeds and matched search seeds in primary A. On deterministic greedy policies repeated identical inference isn't independent evidence; measure runtime replicates separately (e.g. 3 runs per checkpoint, fixed thread counts). Match seed-level and instance-level results without pretending shared classical runs repeated across model seeds are independent. Store individual runs, not just averages.

### 4.2 Fair budget and objective protocol

- Greedy one-shot quality, feasibility, actual wall-clock and number of frontier updates/closure probes are primary neural outcomes. Compare all neural methods with same number of decodes and budget. Compare best classical at equal wall-time budgets (suggest 0.5/1/5/15/60 s for n<=80 and 5/15/60/180 s for n>=160; choose exact time grid before confirmation from development profiles). Provide longer reference runs as separate quality references with disclosed budgets. Do not treat a deterministic greedy result as improving with extra wall time unless further independent sampling was predeclared. Separate anytime sampled decoding from the primary one-shot method. Include initialization, input processing, model load, encoding, tokenization, extension, exact fallback, reconstruction, verification and output. Cold and warm repeated solves reported separately with no cross-instance cache. Model training and teacher generation counted separately. Same machine/core count/software; no CPU-vs-GPU speed claims without explicit hardware conditions.
- Budget stop: monotonic clock, check around noninterruptible work, log overshoot and only accept incumbents validated before budget endpoint. Preserve best feasible complete incumbent if available. If greedy decoding has no complete solution by deadline, record miss; never use an after-deadline completion in fixed-budget metrics. No implicit external repair. Ensure C1 and RF-NCO have analogous validation costs. Track total calls and exact frontier operations; calls alone are not comparable work across engines. Report label/segment counts and actual duration.
- Official references: verify DIMACS input, current published values and objective convention, reconcile old Froger/Wang values, search newer comparable studies (including Nafstad results for original E-VRP-NL), keep source row/page and date. Record best-known published reference vs certified optimum separately; missing references stay NA. Original `gap=100*(travel+charge-reference)/reference`, no full-duration denominator for literature comparisons. Negative reference gaps are possible; independently verify and report as candidate improved reference, do not declare BKS without review. New penalized objective and derived instances need own exact tiny or best-found same-problem reference. Published scores from different charging policy, fleet or time windows are incomparable.
- Every final plan independently simulates depot, customer coverage exactly once, demand/capacity, all arcs, SOC trajectory, station technology and PWL charge time, service, route horizon and objective. Use official DIMACS exporter and unmodified checker on original suite if possible; distinguish checker run count. Sample and independently reconstruct frontier trajectories and compare to fixed-route reference. If a frontier result is exact, fixed-order objective should agree within tolerance. If approximate, report exact reoptimization gap separately (do not silently improve reported objective by postprocessing only one method).

### 4.3 Raw experiment and analysis contract

Each result row must contain, at minimum: experiment_id, instance_id, parent_geometry_id, split, profile_id, n, station_count, demand/capacity stats, B/W/H/c_vehicle, charging regime, input_hash, method, model_seed, search_seed, checkpoint_hash, config_hash, code_sha, objective definition, budget kind/value, feasibility status, coverage, vehicle_count, travel/service/charge/full/penalized hours, reference_value/source, elapsed/CPU/GPU time, initialization/encoding/tokenization/frontier/closure/validation times, actual extension attempts, proven infeasible rejections, UNKNOWN/timeouts/errors, fallback counts, emergency singleton count, peak frontier segments/memory, selected action trace URI, full route plan URI, validation report, host/environment ID. No invented zeros for unavailable instrumentation; use null with reason. Save append-only JSONL/Parquet plus checksummed per-run solutions, small CSV summary, immutable manifest and status journal. Atomic writes, resume by exact experiment_id, reject duplicate conflicting rows. Preserve failures and incomplete rows. Include training logs and data-generation timings in separate artifacts. Store large raw files via verified archive manifest when available.

Statistical plan:

1. Predefine primary contrast RF-NCO vs strongest scalar S2/S1 and F0 (architecture attribution); paired per-instance relative objective difference on common feasible solutions with coverage guard. Compute instance-level mean across predefined model/search seeds; resample parent-instance clusters including all seed observations, >=10,000 bootstrap draws, 95% CI. Report mean, median, absolute hours, wins/ties/losses, effect sizes and exact denominator. Stratify by n, charging regime and capacity utilization. If multiple physical scenarios share geometry, cluster by parent. Never bootstrap individual actions or labels as independent test instances. Report seed variability separately; optional hierarchical bootstrap sensitivity.
2. Coverage: report number/percentage complete and physically feasible, paired discordant outcomes, unresolved/errors/timeouts separately, confidence intervals where appropriate. Do not drop hard cases. For primary witnessed population use guard of no coverage deterioration and >=99% coverage. Compare performance on all cases using time-to-common-target with misses assigned full cap and explicit target attainment; for objective conditional means provide predeclared conservative failure sensitivity (e.g. feasible singleton witness objective when available as penalty baseline, without counting it as an actual returned solution). Do not penalize UNKNOWN as proven infeasible. If all methods fail, report it.
3. Runtime: median, p95, restricted mean time-to-target with all misses capped; target from independent classical reference run frozen without using RF-NCO outputs (e.g. 1.01× reference objective at long development-frozen budget). Call counts conditional on common successes with denominator, not sole primary evidence. Anytime curves and empirical quality–time Pareto plots, same hardware and stop semantics. Report training/label-generation cost, amortization only when observed positive savings exist. No division by near-zero benefits to imply practical break-even.
4. Multiple comparisons: use a small prespecified primary family (S1, S2, F0, C1) and Holm correction for inferential claims where applicable; effect estimates and confidence intervals for all contrasts. Secondary regime exploration labeled exploratory. Assess practical importance independent of statistical significance. Provide calibration/power analysis based on development paired variability, not final effects. If CIs broad, say inconclusive rather than assert equivalence. Avoid claiming a 1% effect from a tiny p-value alone.
5. Independent report generator must read raw rows, recompute feasibility/coverage and all tables, assert matrix cardinalities, exact units, comparator matching, objective recomposition, no dropped rows, and cross-check a sampled set of raw solutions. An independent analysis script/test should reproduce principal estimates without importing the primary report aggregation function. Generate manifest and checksum all canonical outputs. Run from clean checkout; no manually edited numeric tables.

### 4.4 Confirmation decision

A claim of successful RF-NCO requires G3 thresholds to be meaningfully supported in primary independent data, with coverage and correctness preserved, useful F0 contrast, and a credible C1 quality–time trade-off. If confirmation effect shrinks or CIs span no advantage, state the actual outcome. Original Montoya competitiveness should report all instance results and size strata, not just an aggregate favorable subgroup; aim for competitive gaps (e.g. 1–5% where budgets allow) but do not set invented journal acceptance numbers. A faster worse solver can be valuable only with a real Pareto advantage and clear use case. Generalization claim requires actual unseen profiles/sizes, not interpolation. Geography projection is not real fleet deployment. A paper may be methodologically useful without beating every baseline, but its claims must precisely match evidence.

### Stage 4 acceptance checklist

- [ ] Frozen manifest and all planned runs or explicit missing/blocker ledger; no post-hoc method tuning.
- [ ] All accepted routes independently validated; official objective convention checked; error/failure counts visible.
- [ ] Full primary matrix and original/derived/shift suites with comparable metrics; documented scope limitations.
- [ ] Independent statistical reconstruction, paired effects, uncertainty, quality–time and scaling plots, all seeds and negative controls.
- [ ] `docs/stage_04_report.md`, confirmed/falsified hypotheses and claim-evidence table; immutable artifacts and SHA records.

---

## STAGE 5 — Journal-ready artifact, final cleanup, adversarial review and release

Stage 5 is mandatory even if G2/G3 or confirmation fails; in the negative branch produce a development or negative-result technical report, not a fabricated successful manuscript. Do not run locked confirmation after a failed gate.

### 5.1 Manuscript structure (only results actually supported)

Write one clear paper around the contribution, not a collection of previous studies. Use a neutral title unless positive evidence warrants the proposed title. Suggested sections:

1. Introduction: operational coupling of customer routing, payload and nonlinear charging; limitations of single-realization neural state representations; research question and precisely bounded contributions.
2. Related work: EVRP-NL formulations and charging labels, capacitated routing, Chao Wang's domain-specific attention, DPDP, recent joint routing/charging methods; closest prior art and difference table. Do not present all charging/attention work as missing. State where existing studies already solve exact mathematical subproblems.
3. Problem definition: complete notation and objective, units, charging formula, constraints, static metrics, unlimited vehicles and independent payload, known physics; explain why no load-dependent energy/time windows/congestion in this paper. Include original Montoya mode and derived data variants separately.
4. Method: ONE resource-frontier-conditioned constructive policy, exact propagation/closure, proof of dominance and state sufficiency under assumptions, tokenization vs exact engine, candidate-conditioned attention equations, one training objective, inference pseudocode, complexity and approximation status. Present math as established or derived with attribution. Explain how a complete schedule is reconstructed and validated. Distinguish exact charging for fixed order from heuristic global routing.
5. Experimental design: provenance, independent splits, teacher, hardware, budgets, baselines and ablations, reference objective, prespecified gates and statistics. Report instance diversity and charging exposure.
6. Results: primary hypothesis first, F vs scalar and F0, classical quality–time, original Montoya sizes, unseen profiles/sizes, no-charge negative controls, stress and sensitivity; include actual failures and CIs. No claims based only on better cross-entropy or oracle-call counts.
7. Mechanism and limitations: actual validated example of frontier state/attention candidate difference and realized objective, when frontier helps or not, segment growth and overhead, limitations of PWL/metric/load assumptions and synthetic data, training cost and no deployed fleet evidence.
8. Conclusion: evidence-bounded contributions, negative findings and specific future extension only. No vague promises of superiority, real-time or scalability beyond tested conditions.

Prepare a concise abstract using actual measured numbers and scope, not desired targets. Create publication-quality vector figures (SVG/PDF if requested by venue) and reproducible tables; no decorative diagrams that confuse mathematical exactness and network approximations. Required figures: method schematic, real reconstructed frontier example with actual feasible witnesses, candidate-dependent attention analysis tied to action outcome (attention alone not causal explanation), paired objective effect by regime, quality–time and scaling, coverage/failures. Tables: dataset and assumptions, comparator identities, primary paired outcomes, ablations, original Montoya by size, transfer and runtime/training. Provide full per-instance data in supplement. Include pseudocode for resource propagation and greedy decode. Include proofs and independent fixture descriptions in supplement. Use actual DOI bibliographic metadata and journal instructions verified at submission; no fabricated references or citations.

### 5.2 Adversarial reviewer audit (mandatory)

Write `docs/final_review.md` answering each with links to exact evidence:

- Isn't this just Nafstad resource extension plus Kool DPDP or Wang heterogeneous attention? Which exact operation is new, and is it isolated by F0 and same-engine scalar controls? What prior work contradicts novelty?
- Is the full frontier exact or sampled? Can a sampled token be falsely feasible? How are charge amounts and station repeats reconstructed? Are there independent open-frontier checks, not just closed cost agreement?
- Does the existing closed-route oracle already allow all feasible extensions? Did you confuse a representational advantage with a feasibility restriction? Do scalar controls have the same mask and oracle access?
- Does capacity genuinely matter in primary cases? Does c_vehicle affect ranking? Are demands and van parameters coherent and transparently simulated? Are original Montoya comparisons unaltered?
- Is the effect due to more model parameters, more teacher labels, different budgets, postprocessing, or better mathematical engine alone? Is the nonlearned frontier policy competitive?
- Does one greedy decode improve? Are stochastic and best-of-K results labeled separately? Are failures retained and independent seed groups respected?
- Can strongest classical comparator reproduce competitive objective and anytime behavior? Is any published gap comparable? Is training cost justified?
- Did confirmation data leak via tuning, teacher generation, common geometry or seed overlap? Are thresholds frozen prospectively? Are all rows and corrections recoverable?
- Are claims about actual fleet realism, energy, exactness, state-of-art, generalization and speed supported, or overstated?
- Can a different researcher install, run tests, regenerate tiny cases, train a small model, decode a published instance and reproduce tables from raw artifacts without the original workstation?

Classify each claim as supported, limited, contradicted or untested. Cite raw path and SHA. Revise paper to remove claims not supported. If novelty or performance insufficient, recommend against journal submission rather than forcing publication. Journal tier is earned by contribution and evidence, not an instruction to manufacture good results.

### 5.3 Final cleanup and release audit

Perform a second active-tree audit after final implementation, not just the Stage 1 cleanup. Remove intermediate experiments, unused imports/modules, duplicated scripts, obsolete configs, dead docs and scratch artifacts only after verifying archived reproducibility. Keep necessary baseline implementation, math tests, original source data and minimal regression fixtures. Keep the failed v1/v2/v3 studies recoverable by commit/archive, not mixed into the active API. Check every README command, import, data path, config field and archive URI. Verify no absolute machine-specific paths, no secrets/private tokens, no tracked venv/cache, no huge unreferenced checkpoint. Write `.gitignore`, dependency locks, source/data license notices, CITATION.cff and archive manifest; license changes require owner authorization. Report tracked byte count and Git history size separately. Large archive publication or Git rewrite requires explicit owner approval; if external archive is unavailable, leave necessary evidence recoverable and document storage blocker. No destruction of research artifacts.

Clean checkout verification on Linux and Windows if available: install locked CPU dependencies, `pip check`, tests, tiny exact frontier reference, one training smoke, one greedy decode, independent validator, original Montoya sanity, report regeneration. Validate package entrypoints from project root and installed package. CI must actually pass on remote runner when permissions allow; otherwise say local-only. Publish reproducibility commands with CPU/GPU requirements and expected outputs, not only PowerShell paths. Provide SHA-pinned artifact index and a small quickstart; no claim to have independently run unexecuted external code.

### 5.4 Final owner handoff

Deliver:

- `README.md`: problem, single method, install/run, status, actual headline results or negative finding, artifact/reproduction links.
- `docs/PROGRESS.md`: exact status for all five stages (PASS/FAIL/BLOCKED/NOT_STARTED/DEVELOPMENT_CLOSEOUT), dates, SHA, deviations, next action. No cosmetic PASS for failed research.
- `docs/DECISIONS.md`: decisions and rationale, predeclared revisions, failed hypotheses and blockers.
- `docs/frontier_math.md`, `docs/policy_math.md`, `docs/literature_matrix.md`, `docs/data_provenance.md`, stage reports, `docs/final_review.md`.
- `paper/`: manuscript + figures + supplementary reproducibility/derivations if evidence supports submission; otherwise clearly marked development/negative report.
- `results/`: canonical tables, checksums, raw artifact manifests and independent audit report; scripts to regenerate.
- `archive_manifest.json`: recoverable historical evidence, source hashes, retrieval and verification instructions.
- Final status memo: what is genuinely new, what was proved, what worked, what failed, measured numerical effects and uncertainty, current CI, compute and dataset limitations, journal recommendation and exact commit. No unsupported claims.

### Stage 5 acceptance checklist

- [ ] Scientific conclusions match frozen evidence, prior-art distinctions verified, limitations explicit.
- [ ] Complete reproducibility package, independent report checks, source and archive recovery, no stale active code.
- [ ] Tests and clean install actual logs; remote CI verified or explicitly unresolved.
- [ ] Manuscript or negative-result closeout, final reviewer audit and owner handoff done; final SHA and status recorded.

---

## Global research ledger template (update after every substantive task)

```text
Stage / task ID:
Status: NOT_STARTED | RUNNING | PASS | FAIL | BLOCKED
Git SHA / config SHA / data manifest SHA:
Hypothesis or implementation contract:
Command(s) actually executed:
Input IDs, counts and seed namespace:
Output paths and checksums:
Measured results and uncertainty:
Failure/timeout/error counts:
Validation performed and independent check:
Wall/CPU/GPU time and hardware:
Deviations and why (before/after outcome):
Remaining issue / next action:
Gate decision and supporting evidence:
```

Default outputs should be unique, immutable run directories; maintain a small canonical index pointing to them. If a task is incomplete, say exactly which part remains and why. Never overwrite raw evidence. Keep negative runs and failed attempts discoverable but archived away from active code. Use commits after complete logical milestones, not one giant unreviewable change. Do not push without authorization.

## Final instructions to the agent

Begin Stage 1 now. Work through each implementation task thoroughly: read the literature, derive and verify mathematics, write clean code, execute actual tests, inspect outputs, fix identified defects, and only then move to the next task. Do not pause for routine permission on local non-destructive work. The owner wants a top-tier scientific contribution, not an inflated model or a list of fragmented methods. The only primary proposed method is **resource-frontier-conditioned neural customer routing with continuous nonlinear resource propagation**. Every other technique is a reference, control or historical archive. A rigorous negative finding is preferable to a false positive. The final decision to submit must be based on verified novelty, mathematical correctness, actual complete-solution quality, matched compute, independent data and reproducibility.
