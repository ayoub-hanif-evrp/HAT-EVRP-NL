# RF-NCO V4 — Research-first execution specification for the coding agent

**Date:** 7 December 2026  
**Starting repository:** https://github.com/ayoub-hanif-evrp/HAT-EVRP-NL  
**Verified starting revision:** `6f29f0f7f10d7e17474cebd4cf1115e41b5d78ae` (inspect current HEAD and working changes before acting).  
**Proposed paper:** *Deadline-Conditioned Resource-Frontier Attention for Electric Vehicle Routing with Nonlinear Charging and Limited Fleets* (working title, not a claim of novelty or success).  
**Primary target:** IEEE Transactions on Transportation Electrification or Transportation Research Part C, depending on the eventual contribution and evidence; Computers & Operations Research if the mathematical/computational contribution dominates.

## Your assignment

Act as a senior operations research and neural combinatorial optimization researcher, not as a software architect. Deliver an actual, scientifically defensible optimization method and credible experimental results. The owner wants one coherent method for a serious journal paper. Do not spend the project on repository refactoring, elaborate infrastructure, new architectures for their own sake, or repeatedly testing weak greedy rules instead of the intended method.

Execute the five stages below sequentially. In each stage, implement, run, analyze, correct implementation defects, rerun affected experiments, and finish the stated deliverables before proceeding. Maintain a short progress ledger and exact reproduction commands. Do not stop merely because a small greedy diagnostic is negative. **Once the new mathematical environment is correct and data and compute are adequate, actually train and evaluate the proposed neural policy.** This is a prospective new study, not a reopening of the failed V3 gate. Preserve that gate and both V3 attempts unchanged. The obligation is to finish the prescribed scientific experiment, not to manufacture positive results. A mathematical impossibility, irreducible correctness defect, unavailable required resources, or a genuinely duplicative contribution may require stopping with specific evidence; a routine implementation bug or a weak exploratory heuristic does not. If the completed, fair learning experiment fails, report it and do not claim success. Use the bounded improvement cycle described below, not infinite tuning. Ask the owner only for genuinely necessary resource/permission decisions; use available resources for the prescribed pilot first.

**Priority allocation:** approximately 10% data/problem setup and minimal cleanup, 20% mathematical environment, 35% neural method and training, 30% rigorous experiments, 5% final manuscript assembly. These are effort priorities, not artificial deadlines. Correctness takes precedence where necessary. Avoid turning any phase into a software-engineering project.

---

## 0. Why this new study is needed

Read these V3 artifacts before modifying code:

- `paper/development_report.md`, `docs/problem.md`, `docs/frontier_math.md`, `docs/policy_math.md`, `docs/stage_02_report.md`, `docs/final_review.md`.
- `configs/v3/stage2_diagnostic.json`, `experiments/stage2_diagnostic.py`, `rf_nco/frontier.py`, `rf_nco/_pwl.py`, `rf_nco/validate.py`, `rf_nco/charging.py`.
- `results/v3/stage2/diagnostic_final_gate/gate.json`, `results/v3/stage2/profile_corrected/summary.json`, `results/v3/stage2/commitment_corrected/summary.json`, `results/v3/stage5/independent_audit.json`, and the four `diagnostic_corrected_*/diagnostic.jsonl` journals.

### 0.1 Verified starting evidence

| Fact from V3 | Implication for V4 |
|---|---|
| Corrected frontier diagnostic saved 0.545% versus S, 95% interval −0.297% to 1.479%, on 32 high-exposure n=80 instances. | Does not meet the V3 gate; does not estimate a neural policy effect. |
| 12 wins, 13 ties, 7 losses; median paired gain zero. | Small and heterogeneous signal. Do not assert that frontier attention is proven. |
| F and S chose the same action in 188/192 sampled primary states. | Greedy incremental closed cost is not the intended candidate-conditioned frontier query. |
| Both scalar controls accessed the exact common feasibility mechanism, and sometimes exact closure-cost fallback. | Keep a fair shared environment for causal ablations; distinguish representation from evaluator effects. |
| F used exact incremental closure costs; no neural policy was trained. | Do not repeat the error of declaring neural learning disproved by an unrelated greedy rule. |
| S used 1.154 h charging in a 61.051 h mean objective (~1.89%); F used 1.167 h in 60.706 h (~1.92%). | Charging exposure must be measured, not inferred from a generator label. Detours and time-window feasibility matter as well as charging time. |
| The 1,576 matched n=80 appends + closes took 17.603 s versus 0.271 s for legacy closure-only calls. | These are different tasks, but the overhead is serious. Do not compute a complete extended frontier for every possible action in the neural decoder by default. |
| 240 open cases, 4,511 thresholds, 1,005 closed orders, and 36 tiny optimal routing checks. | Reuse the validated continuous engine; extend it carefully rather than rewriting it. |
| Active tree ~16.2 MB, CI green. | Software is already sufficiently organized. Preserve this improvement; do not prioritize another redesign. |

The V3 defect in the no-charge shortcut was fixed: an optimal direct closure does not imply that higher-SOC open alternatives are irrelevant. Never restore that invalid shortcut. The old full-route oracle is not automatically a correct oracle for time windows. Treat fixed-order exactness, global routing optimality, numerical tolerances and policy performance as separate concepts.

### 0.2 New scientific question and intended contribution

**Question:** Can a single attention-based construction policy exploit the attainable time–energy states of an unfinished route to select customers more effectively under hard delivery deadlines, payload constraints, and a limited vehicle fleet, while accounting for nonlinear heterogeneous partial charging?

**Hypothesis:** Customer-specific queries over the attainable frontier expose deadline–energy tradeoffs that are not captured by one or two scalar resource states. Such information can help a learned policy avoid decisions that consume scarce fleet capacity, leave incompatible customers to later routes, or create difficult charging schedules. This is a hypothesis, not a theorem about performance.

**One method:** Deadline-Conditioned Resource-Frontier Attention (working shorthand DC-RF). A static heterogeneous node encoder feeds a single decoder with candidate-conditioned attention over the current exact open frontier. The decoder chooses the next customer or CLOSE. An exact mathematical resource transition checks selected expansions and reconstructs charging schedules. A small bounded beam maintains alternative customer decisions under the same policy. The beam is a decoding procedure for the one model, not an additional metaheuristic. No neural predictions of energy, charging time, cost, feasibility or physical parameters are needed.

Do not add PINNs, surrogate regressors, DeepSets, ACO, GA, multiple evolutionary populations, a learned local-search ranker, an RL campaign, route pooling, or post-hoc hybridization. An independent classical solver and scalar neural policies are evaluation controls only; they are not components of DC-RF. No architecture zoo. The differentiating mechanism is **candidate/deadline-conditioned access to the mathematically attainable frontier**, not a new name for existing attention or labeling.

### 0.3 Closest prior art — read and verify before claiming novelty

These links are the initial research anchors, reviewed December 2026. Retrieve full text where legally accessible; record exact sections, objective, model assumptions and code/data availability. Do not copy code without license checks or paraphrase authors' claims as our results. No need for an exhaustive survey of all EVRP papers before implementing.

| Source | Why it matters / action |
|---|---|
| Nafstad, Desaulniers, Stålhane (2025), *Branch-Price-and-Cut for the Electric Vehicle Routing Problem with Heterogeneous Recharging Technologies and Nonlinear Recharging Functions*, Transportation Science 59(3), 628–646. https://doi.org/10.1287/trsc.2024.0725 | Direct mathematical antecedent. Uses continuous time–SOC resource functions and bidirectional pricing; reports solving some cases with 100 customers and 21 stations. Study Sections 4–5, electronic companion, objective conventions, allowed station arcs and instance definitions. It already observes that charging heterogeneity matters and wide time windows diminish the value of detailed charging models. Do not claim the frontier or EVRPTW-NL formulation is new. |
| Wang, Zhang, Wang (2026), *Heuristic-Augmented Attentions for the Electric Vehicle Routing Problem With Time Windows*, IEEE TVT. https://doi.org/10.1109/TVT.2026.3665950 | Closest neural comparison: adaptive time-window compatibility and heuristic-enhanced attention. Identify exact charging assumptions, action space and feasibility mechanism. Our proposed distinction is attention on an attainable continuous charging-state function, not generic temporal compatibility. |
| Wang et al. (2025), *Attention-Enhanced Deep Reinforcement Learning for Electric Vehicle Routing Optimization*, IEEE TTE. https://doi.org/10.1109/TTE.2025.3574546 | Heterogeneous customer/station encoding and dynamic routing context. Reuse the principle of typed interactions, not the entire architecture. |
| Wang et al., *Surrogate-Accelerated Evolutionary Algorithm for Solving Electric Vehicle Routing Problems*, IEEE TTE. https://doi.org/10.1109/TTE.2024.3443515 | Relevant alternative learning target, intentionally not our method. |
| Kool et al. (2022), *Deep Policy Dynamic Programming for Vehicle Routing Problems*. https://arxiv.org/abs/2102.11756 ; https://github.com/wouterkool/dpdp | Neural guidance of restricted DP is established. Our work must distinguish the nonlinear charging/deadline-conditioned information, not just neural beam search. |
| Bi et al. (2024), *Learning to Handle Complex Constraints for Vehicle Routing Problems*, NeurIPS. https://arxiv.org/abs/2410.21066 | Immediate feasibility masks do not prevent all future dead ends. Study lookahead and distinguish our fixed-fleet feasibility protocol; do not add their learned mask as a second network. |
| *Where to Split and When to Charge: Optimal Route Construction from Customer Permutations in Electric Vehicle Routing* (2026 preprint). https://arxiv.org/abs/2605.26816 | Joint splitting/charging DP for a given permutation is close prior art. Read assumptions and distinguish our policy and hard TW/fleet interaction. |
| *Heterogeneous attention-driven deep reinforcement learning for solving EVRPs with pickup-delivery and time windows* (2026), Applied Energy. https://doi.org/10.1016/j.apenergy.2026.127355 | Recent neural work with stronger operational constraints. Do not claim the first heterogeneous attention EVRP-TW solver. |
| *Efficient dynamic-aware deep reinforcement learning for solving capacitated electric vehicle routing problems with service time windows and time-of-use electricity prices* (2026), Applied Energy. https://www.sciencedirect.com/science/article/pii/S0306261926010159 | Recent dynamic context baseline/positioning. Compare problem definitions before citing performance. |
| Montoya et al. (2017) https://doi.org/10.1016/j.trb.2017.02.004 ; Froger et al. (2019) https://doi.org/10.1016/j.cor.2018.12.013 ; Kullman et al. (2021) https://doi.org/10.1287/ijoc.2020.1035 | Original nonlinear model and fixed-route charging. Retain for validation, not novelty. |
| Schneider, Stenger, Goeke (2014), https://doi.org/10.1287/trsc.2013.0490 ; instances https://data.mendeley.com/datasets/h3mrm5dhxw/1 | Established TW benchmark family. Original charging assumptions differ from our continuous nonlinear variant. |
| Accorsi, Lodi, Vigo (2022), https://doi.org/10.1016/j.orl.2022.01.018 ; recent NCO survey https://arxiv.org/abs/2406.00415 | Fair learning/classical comparisons, training cost, instance distribution and test discipline. |

Write one concise literature matrix with columns: paper, problem, representation, charging, decision policy, source availability, actual difference. Search for recent work using combinations of `EVRPTW nonlinear charging neural continuous frontier`, `resource extension neural attention time state of charge`, `fixed fleet electric vehicle routing neural combinatorial optimization`, and `candidate conditioned resource function`. If an identical mechanism exists, adjust the claim or specify one clearly justified distinction before finalizing; do not conceal it. If the distinction cannot be defended, document that blocker. Cite papers precisely in the eventual manuscript. This initial search does not establish priority or novelty.

---

# Stage 1 — Define the meaningful problem and prepare credible data

**Objective:** make charging and routing genuinely interdependent in a prospectively justified operating regime, while retaining easy and ordinary cases. Complete in a bounded setup effort. Do not choose an artificially difficult distribution just because it favors DC-RF.

## 1.1 Fixed problem contract (freeze before new performance runs)

Primary model: static capacitated EV routing with hard customer time windows, nonlinear heterogeneous partial charging, and an upper bound K on available vehicles (at most K nonempty routes, not exactly K). Interpret as planned delivery shifts of a limited fleet, including regional routes where en-route charging is necessary. Each vehicle departs from the same depot at a common fixed clock time 0, fully charged, can wait, and must return by H. All customer windows [a_i,b_i] constrain service **start**. Each customer is served exactly once. Demand is delivered in one visit. Total route payload ≤ W, battery ∈ [0,B]. Travel time and energy are static nonnegative directed metrics in primary experiments, distinct-node travel time strictly positive. No load-dependent energy, queues, dynamic traffic, pricing, heterogeneous vehicles, multiple depots, pickup/delivery, or station capacity for this paper. All chargers open for the whole shift in the primary model. Station visits may repeat, and station–station arcs are permitted unless an explicit benchmark mode forbids them. State why this scope is appropriate. Keep the old no-TW mode for validation.

Charging at station s from q to q' costs F_s(q')−F_s(q); F_s is continuous convex increasing PWL cumulative charging time. Use kWh, hours, kg, km consistently. Start at time 0 and do not add flexible depot departures to the primary model: the earliest absolute finish time then equals route duration including waiting. A flexible departure-time or distance objective needs additional resource information and is not automatically solved by the current frontier. This decision avoids an invalid mathematical extension.

Objective for complete feasible cover X:

`Z(X) = sum over nonempty routes r [C_r + c_v]`, with `C_r = T_travel + T_service + T_charge + T_wait` and `c_v = 0.5 h` (V3 convention; explicit equivalent-time scenario parameter, not empirical financial cost). K is exogenous. Report all components and number of routes. A sensitivity at c_v=0 and 1 h can be secondary; keep K fixed. Never count penalties for unserved customers as feasible objective. A solution is feasible only when every customer is covered, all windows/energy/payload/depot constraints hold, and ≤K vehicles are used. This is an offline planning problem: prior charge choices for an open route can be revised until the route is closed, and no real vehicle has yet been dispatched.

Published benchmarks may use distance, flexible starts, full charging, lexicographic fleet minimization, station–station arc restrictions or other semantics. Record exact compatibility. An exact frontier for minimum elapsed time is not a distance-optimal route oracle; do not compare our objective with a published distance BKS or call derived instance results original BKS gaps. If objective and other semantics differ, create a clearly named derived test suite, recompute reference solutions under our objective, and present native results only where supported. In particular Nafstad's distance-focused model and station–station restrictions differ from our main contract. Do not retrofit an additional multidimensional objective solely to claim comparability. Preserve Montoya's 120 original XMLs and objective conventions as regression checks; they are not the primary evaluation of the new problem.

## 1.2 Data — use two primary sources and a small external test

1. **Established TW benchmark family:** obtain Nafstad et al.'s exact instances/supplement if available, otherwise Schneider/Desaulniers TW instances with an explicitly documented nonlinear charging extension. Prefer actual published nonlinear input data, not a reconstruction from reported summary numbers. If unavailable, record that and use Schneider-derived cases with fixed PWL curves, K and fixed-start objective. Keep original and derived IDs separate. Include clustered, random and mixed geometries and narrow/wide TW types; include 25/50/100-customer sizes where available. Aim for at least 60 native/derived TW cases across families, all available suitable cases if fewer. Record published parameters, transformations and license. Do not cherry-pick cases by results. Published reference comparison only under identical semantics.
2. **Controlled synthetic family:** reuse V3 generator foundations but add hard TW and fleet caps with distinct seed namespaces. Use 20, 50 and 100 customers for learning; 150/200 for extrapolation if compute permits. Modern van profiles plus a plausible regional/long-route profile where charging is necessary, heterogeneous chargers, varying density, depot offset, realistic service times/demand, and no-charge/ordinary/constrained regimes. Avoid physically implausible tiny batteries or manipulated windows solely to magnify improvements. Document why K and windows reflect shift resource scarcity. Use a small factorial design: wide/tight windows, loose/tight fleet, crossed with ordinary/high charging exposure. The no-charge control can be smaller. Keep grid and weights fixed. Do not cross every physical parameter into dozens of cells.
3. **Geographic generalization:** optional secondary suite, 20–40 cases drawn prospectively from EVRP-TW-D https://zenodo.org/records/18529191 (semi-synthetic real-geography data) or the existing Census/AFDC projection if actual road matrices are unavailable. The 2026 Hanif et al. dataset https://www.mdpi.com/2306-5729/11/4/83 is useful for larger time-window and fleet-limit scenarios; verify source files and charging assumptions before conversion. If using a projection or synthetic customers, say so. Metric closure of road travel/energy must be justified jointly (do not combine unrelated independently shortest paths as one physical arc); if unable, use a clearly named metric scenario, not an unsupported real-world claim. Not a prerequisite for the first learned pilot.

### Feasible-by-construction generation without leakage

Unlike V3, singleton coverability is **not** sufficient for K-limited feasibility. Generate a checked complete reference cover with ≤K routes for core synthetic cases using a deterministic seed-based feasible route construction or a separate capped classical initializer. Use route schedule witnesses to define a subset of generated TWs with documented slack distributions, then independently validate all windows and the fleet cap. Mix route templates/ordering and sample different slack levels; avoid a single sweep pattern. The generating witness is not an optimal solution and must not be a model input, an action mask, a test-time warm start for only one algorithm, or a hidden continuation. Training teacher may improve independently; benchmark baselines see the same input only. Keep accepted and rejected draw counts/reasons; use a bounded number of attempts and preserve unfiltered stress instances with no known feasible cover. Unknown is not infeasible. Do not choose K separately for each method. Fix K prospectively as a scenario input, using resource/demand and workday considerations; if witness-based K is used, disclose that conditioning. Do not relax K/windows after observing methods on test data.

Recommended minimum data allocations (adapt to compute *before* confirmation):

| Split | Target | Use |
|---|---:|---|
| Tiny independent exact cases n=3–9 | 60 | Physics, fixed fleet and global routing correctness |
| Calibration/development | 120–240 | Measure difficulty; tune classical and model choices; no final claims |
| Training | initially 600, then 2,000–5,000 distinct instances if needed | Teacher supervision; on-policy states from training instances only |
| Validation | 180–240 | Choose one model configuration, decode width and checkpoint |
| Locked synthetic confirmation | ≥300 (≥100 in predeclared main constrained population) | One frozen primary study |
| Locked TW benchmark | all preselected compatible cases | External classical comparison |
| Locked scaling/physics | 60–100 | 150/200 and unseen curves/geometries |

Do not force 5,000 instances or expensive labels before profiling. Use a measured learning curve at 600 and 2,000; expand only if held-out learning curve improves and budget permits. Freeze exact sizes/seeds/weights and a practical compute budget before evaluation. Do not use the old V3 corrected cohort as unseen evaluation. Group split by base geometry, source instance/territory and all transformations; no sibling variants of one base geometry across train and test. Keep nominal distributions and data generator versions in manifests. Seed/geometry hashes ensure separation; do not open confirmation labels to tune.

### Difficulty audit — crucial scientific deliverable, not another algorithm gate

On the fresh calibration grid (not test), solve using a common capacity/TW-aware exact-evaluation classical initializer/short local search, record full objective components and feasibility; quantify:

- charging duration / fleet objective, charged routes, station visits, energy added / initial fleet energy, SOC at arrival, high-SOC charging/taper utilization;
- vehicle use / K, residual payload, working time, waiting, service-window slack, route lengths and payload utilization;
- when charging/energy constraints change customer assignment or make a previously feasible transition/route impossible; paired same-order comparisons of actual charging vs no-battery relaxation or linear model, rechecked under true nonlinear physics;
- fraction of sampled open prefixes with at least two materially different attained SOC–time alternatives; count candidate deadline/energy tradeoffs, including station-assisted approaches; not simply number of PWL pieces;
- full-cover feasibility and number of unresolved draws under a common budget.

Prospectively aim for a meaningful high-exposure regime (illustratively ≥50% charged routes, and ≥5% fleet objective charging or substantial charging-induced feasibility/route differences). These are **design diagnostics, not eligibility filters or performance success metrics**. Realistic regional logistics may yield smaller charging shares; disclose, do not keep shrinking battery or K until a neural advantage appears. Retain ordinary, no-charge and hard cases. If initial settings fail to produce operationally relevant exposure, one calibration-only revision based on physics/witness metrics, not model rankings, is permitted; preserve both designs and freeze final distributions before model runs. Treat infeasibility caused by time windows without charging as a control, not evidence of charging difficulty.

## 1.3 Minimal cleanup now (one short pass, not the focus)

Current active tree is already small. Do not rewrite or reorganize modules just for aesthetics. Preserve V3 gate/results, code and papers in an immutable Git revision (record exact SHA and verify detached recovery). Keep original XMLs, current frontier/PWL/validator/generator, applicable tests and the reference adapters needed for comparisons. Move completed historical reports and V3 diagnostic journals out of the active *research entrypoint* only if recoverable from Git or a verified archive. Remove stale prompts from active instructions, obsolete diagnostic runners/configs not needed for reproduction, generated caches/temp outputs and unused code after checking imports and reproduction commands; historical results can be represented by an index to the exact commit. Do not delete evidence, active user work, or source data. Do not rewrite history, force-push, or delete local-only backups. Keep an explicit one-page archive index. Avoid committing large training checkpoints/raw duplicate datasets; use checksummed compressed artifacts, deterministic regenerators or approved artifact storage. No license choice without owner authority. Do not spend days on external archiving, CI matrix expansion, packaging or new build systems. Existing green CI and applicable numerical tests must continue to pass.

### Stage 1 completion

- `docs/v4_problem_and_gap.md`: math contract, novelty comparison, prior work, objective semantics, dataset protocol.
- `configs/v4_protocol.json` and manifests with seed bands, K/TW rules, frozen primary population, budgets and analysis.
- `results/v4/stage1/exposure.csv` plus concise summary and plots: actual difficulty across regimes, witness coverage, rejection rates and source mapping.
- Minimal cleanup record and working regression suite.
- Proceed to Stage 2 once the problem, data and relevant opportunity are sufficiently defined; no requirement that a new greedy heuristic outperform another.

---

# Stage 2 — Extend the continuous engine to hard time windows and fixed fleet

**Objective:** an exact (within the stated model and numerical contract) fixed-order charging evaluator and reliable constructive environment. Reuse `rf_nco/frontier.py`, `_pwl.py`, `instance.py`, `validate.py`, `charging.py` and relevant V3 independent reference code. Do not rebuild an unrelated solver.

## 2.1 Mathematical changes

For a prefix p ending after service at i, retain the V3 at-least-SOC function:

`V_p(q) = earliest attainable service-completion time at i with actual energy >= q`, q in [0,B]. Unattainable thresholds have +infinity; actual witness SOC may exceed q. Initial frontier `V_0(q)=0` on [0,B]. Prefix order fixes used payload. For a direct arc i→j with energy e and travel τ, arrival function `A_j(q)=V_p(q+e)+τ` on the shifted reachable domain. At customer j with service window [a_j,b_j] and service s_j:

`V_{p+j}(q) = max(a_j, A_j(q)) + s_j` **only where A_j(q) ≤ b_j**; otherwise that alternative is infeasible. Apply to all candidate arrival envelopes from station paths before taking the lower envelope, or prove the equivalence of applying this monotone transform to their minimum. Window waiting may flatten a piece; split at window bounds, preserve isolated boundary points and exact predecessor witnesses. Do not interpolate across a discontinuity or unreachable interval. No energy is consumed during service/wait in this model. Close at depot with `V_closed(0)`, feasible when finish ≤H. Objective includes all waiting. With common fixed start, earliest closure is optimal for a fixed customer order under the time objective.

Charging transfer (retain proven V3 form):

`D_s(y)=F_s(y)+min_{0≤x≤y}(A_s(x)−F_s(x))`.

Justify at-least threshold witness reconstruction (arrive with actual a≥x, depart at max(a,y)). Keep station-loop reachability, horizon and direct lower-bound pruning only when mathematically valid. For a station on way to j, latest possible departure ≤ min(H, b_j)−τ_sj, with service/H bound handled consistently; derive exact implementation and do not prune a feasible route with a loose/tight clock mixup. Same-prefix earlier time/higher energy dominates later/lower because waiting is permitted, energy/travel/charging are static, charge can be skipped or reduced, and any original continuation can be mimicked at no later service start. This argument does not justify dominance across different served sets or payloads. State proof assumptions and finite termination via positive travel and horizon. Flexible departures, cost-minimizing distance, time-dependent charging, nonmetric arcs and load-dependent energy are outside the proof. No claim of global optimality from fixed-order optimization.

For V3's safe closure lemma, reprove for TW and metric arcs: delete later customers from a feasible continuation, retain charging visits and shortcut, arriving at each retained stop no later with at least energy; wait to meet earliest window, respect latest and horizon. Under the main contract an unclosable exact prefix cannot have a feasible longer continuation. If a benchmark forbids station–station arcs, deleting customers can create forbidden arcs; reprove for that graph or **disable closure-infeasible masking** in that mode (and use a correct transition engine). A no-charge control for all feasible routes may use the proven energy/horizon condition; it still requires window propagation. Do not infer global infeasibility from an incomplete search or timeout.

## 2.2 Environment state and actions

State `s=(U, R_closed, p, V_p, W_remaining, k_remaining)` where U is unserved, p current open order or empty, k_remaining counts available unused routes including the currently open route if not closed (define convention unambiguously). Every close consumes one vehicle; never start another if K exhausted. At most K−1 intermediate closes while U nonempty; a final close completes. No empty close; no interior depot reset. One action `ADD(j)` or `CLOSE`. Route closure stores a concrete validated schedule. An ADD updates the exact frontier and necessary payload; a CLOSE reconstructs and verifies. If the last route must cover all remaining customers, a close with U nonempty is forbidden. Add a safe fleet-capacity lower bound: remaining demand of U must not exceed unused route capacity plus spare payload of the open route, using the correct accounting convention. Also use visited, capacity, and direct-travel earliest TW lower bounds. Optional necessary checks must be proved; do not incorrectly reject based on a heuristic single state. A local feasible append may still cause a global dead end; report this rather than hide it with unlimited singleton fallback.

**Lazy exact transition:** do not propagate a full candidate frontier for every unserved customer merely to score it. Score all candidates passing cheap certified necessary masks, using current frontier tokens and static features. For the proposed beam expansions, invoke the exact transition and, when justified, closure feasibility. If a proposed expansion is proved infeasible, try the next ranked candidate within the same frozen budget. TIMEOUT/ERROR/UNKNOWN remain distinct, not infeasible and not accepted. A branch may be abandoned due to budget without claiming infeasibility. Keep shared exact transition cache and identical lazy mechanics for all neural controls. Training label generation can afford more expensive offline exact calls; account separately. At inference choose customer decisions first; charging-state frontier is updated exactly for each retained expansion. Do not compute exact full-action scores and accidentally give the neural policy the answers.

## 2.3 Correctness — tests that answer scientific questions

Extend `Instance` with customer earliest/latest service-start times and K; default values recover V3. `validate.py` independently simulates arrival, wait, service start/end, SOC, station charge, route return, demands, exactly-once cover and number of vehicles. Record waiting separately. Reconstruct all times from concrete stops, never trust decoder totals. Extend independent rational station-walk enumeration to TW via cumulative-charge PWL cells plus timing feasibility (waiting/max constraints); independently solve per-walk piecewise-linear optimization, e.g. exhaustive charging segment choices plus a linear program over charge/timing for tiny cases, with numerical crosschecks. Do not simply reuse production PWL overlay as the reference. Use an independent tiny global solver enumerating feasible orders and subset cover with at most K (DP over mask and number of routes, or exact set partitioning). Report global optimum only with complete enumeration/certificate.

Required new fixtures: exact service at a/b, waiting before service, arrival just after b, service completion after b allowed under start convention, partial charge before deadline, repeated station visits, crossing heterogeneous charging curves, a state where waiting makes extra charging useful, a state where charging makes a later customer infeasible, a limited-fleet dead end despite locally feasible append, oversized demand, unknown due to timeout, no interior depot, and equality at horizon. Test an example where earliest state and max-SOC state are both inferior to a middle frontier state for a deadline/continuation. Include both no-charge and high-charge controls, directed metrics, PWL discontinuity/isolated endpoints. Independently validate witnesses across thresholds. Use at least 100 small fresh open cases, ≥500 closed orders with varied windows, and ≥40 tiny globally solved feasible/infeasible fleet-constrained cases. Preserve V3 checks and regression on Montoya. For unresolved reference rows, report and resolve numerical ambiguity where possible; no silent deletion. A mismatch is a defect to investigate, not a negative learning result.

## 2.4 Computational efficiency — only fix real bottlenecks

Profile `extend`, `close`, `_gap`, `_pwl.overlay`, reconstruction and masks on 20/50/100, ordinary and high cases, cold/warm cache. Measure selected expansions per decision, cache hits, time, memory, pieces and timeout rate. Use the existing immutable prefix cache; optimize redundant calls, store needed witnesses once, and avoid repeatedly materializing static tensors. Only optimize exact-engine inner loops if they block the planned training/inference budget. Never approximate the physical state silently or prune valid states to achieve speed. Distinguish reduced token representation (observation only) from the exact mathematical frontier. If exact engine is slow, reduce pilot size or beam width prospectively, parallelize independent CPU label jobs under measured resources, and use bounded rollout calls; do not force a different architecture. Record actual end-to-end cost. A high overhead is a risk to investigate in Stage 3, not proof against learning.

## 2.5 Mechanism audit — learn from V3 but do not use a greedy no-go gate

On a manageable fresh calibration sample (e.g. 40 instances, 8 prefix states each, all cheap-mask-compatible customers up to 50 customers), generate exact candidate outcomes and stronger downstream completions with a common K-aware continuation procedure. Include prefixes from a strong teacher, randomized valid trajectories and difficult late states. Tiny cases use exact conditional optimal completions; larger cases use identical budgeted teacher completion with multiple deterministic seeds. Log unknown/incomplete outcomes. Evaluate whether scalar states omit attainable deadline/energy combinations, whether the full candidate set reveals opportunities hidden by V3's nearest-three shortlist, and whether one/two scalar observations are sufficient. Report absolute and relative complete-solution regret and differences in coverage, not only percent regret on near-zero denominators. Count how often a candidate's full frontier tradeoffs differ from scalar summaries; use this to inform token scale and attention features. Do not infer a universal upper bound from a greedy rule, a limited heuristic or a sampled action set. No new 1% greedy precondition. Proceed to the actual matched learning pilot unless the mathematical engine/data cannot be made correct or the novelty review shows exact duplication.

### Stage 2 completion

- Correct extended engine and independent simulator, math proof note including TW/wait, fixed fleet and mask premises.
- Raw independent checks, counterexamples/regressions, runtime measurements, explicit status accounting.
- At least one demonstrative attainable-frontier figure and one full route example with SOC, charging and window schedule.
- A concise mechanism analysis based on exact/strong continuation, not a requirement for a positive greedy result.
- Freeze the learned pilot plan and proceed to Stage 3. Do not use any V3/locked test outcomes as tuning targets.

---

# Stage 3 — Implement and train the actual DC-RF neural method

**Objective:** obtain a learned routing policy that uses frontier information to make better complete-solution decisions. This is the central research stage. Do not substitute a greedy proxy, one-step feasibility prediction, or a charging regression for it. The required deliverable is a trained model and independently validated returned solutions, not merely an architecture or a training-loss plot.

## 3.1 Architecture: one encoder, one frontier-conditioned decoder

Start with a deliberately modest attention model: embedding width 128, 3 encoder layers, 4 or 8 heads, feed-forward width 256, standard residual connections/normalization. Adjust only on development data. No separate historical Transformer, no learned physics, no extra reward network. Architecture and parameter counts must be reported.

### Static encoder

Embed depot, customers and charging stations with type-aware input embeddings. Customer inputs: coordinates or metric neighborhood descriptors, demand/W, service/H, earliest/H, latest/H, window width/H, depot travel/H and energy/B, and optional simple station accessibility descriptors. Station inputs: location, physical type, normalized PWL SOC breakpoints, **absolute charging times/power normalized by H or B/H** and masks for varying curve lengths. Do not normalize away real charging-speed differences. Include static instance tokens (B, W, H, K, consumption/speed where known); normalize using physical scales or training-only statistics. Retain directed travel/energy information where relevant. Use typed attention or typed feature embeddings within this one encoder; do not discard station–station connections unless the problem forbids them. Encode static nodes once per instance, shared across beam branches.

### Dynamic context

At each state include last customer/depot embedding, remaining payload, unused vehicle budget, served/unserved mask, exact current closure duration if already cached in **all** controls, total closed-route objective, remaining demand/K, and a shared attention summary of unserved customer embeddings and deadline urgency. A state does not require replaying the full route history. Keep the same dynamic features for all learned controls. No privileged teacher information at inference.

### The distinctive mechanism: candidate-conditioned frontier queries

Use a compact, deterministic set of `M=12` to `24` **attainable** threshold/witness tokens from the current exact frontier. Include earliest, maximum attainable SOC, uniformly spaced reachable SOC thresholds, and breakpoints (prefer those with large time slope change if there are more than M); define a fixed deterministic sampling rule, pad with mask. For each selected threshold retrieve an actual attainable witness (time, actual SOC); cache reusable observations for the current branch. Distinguish requested threshold from actual SOC. Do not treat interpolated points across gaps or padded values as physical states. A reduced token set is a neural observation, **not the frontier used for feasibility**. Profile sampling/backtracking; if expensive, extract time and attainable SOC from validated piece/trace metadata without unnecessary full schedule reconstruction, then verify equivalence.

For each candidate j and frontier token m with actual time t_m and energy q_m, form physically computed candidate compatibility descriptors such as:

- energy margin `(q_m - e_ij)/B` and direct travel/H;
- earliest direct service start `max(a_j, t_m + tau_ij)/H`, deadline slack `(b_j-max(a_j,t_m+tau_ij))/H`, waiting and post-service time;
- energy remaining after direct service and nearest reachable onward charger/depot requirement (with a flag if unavailable);
- **station-assisted descriptor** using up to three deterministic accessible station options before j, e.g. nearest by detour plus fastest feasible candidate with ties broken by ID. From actual token energy, calculate energy to reach station, arrival SOC, minimum charge needed to reach j and, optionally, a reachable exit/depot threshold, true PWL charge time, resulting service-start slack, and masks for the direct/one-station trial. These are cheap analytical features, not a replacement for the exact engine and not a proof that all station paths are infeasible. A reachable trial is only a candidate physical option; do not treat it as a complete-route proof.

Use the same candidate-independent static inputs and the same formulas for scalar observations. For any no-option case use finite capped features and explicit masks, not NaN/inf. If one-station feature computation dominates inference, profile and simplify the common descriptor computation, using the same simplification in all controls. No exact extended frontier for every j as a hidden input.

A possible precise attention form (implement as the principal model, with a short math note):

```
h_j = static candidate embedding
c = dynamic context
z_m = MLP([t_m/H, q_m/B, local frontier slope/scale, endpoint flags])
u_j = W_Q [h_j ; c]
k_m = W_K z_m ; v_m = W_V z_m
b_jm = MLP_compat(g(j,m))       # deterministic physical descriptors above
alpha_jm = softmax_m(u_j · k_m / sqrt(d_h) + b_jm)
r_j = sum_m alpha_jm * (v_m + W_g g(j,m))
logit_j = MLP_out([h_j ; c ; r_j])
```

Use multihead implementation of the same idea. `g(j,m)` contains deadline and energy compatibility; the bias may be head-specific. Train all learned weights together. Include CLOSE as a special learned action with the shared context and current-frontier summary, not as an arbitrary threshold on negative marginal costs. Apply only shared cheap certified masks before softmax. Exact feasibility is evaluated lazily in the common transition procedure. A mask must leave at least one legal action or terminate the branch with an explicit reason. The representation must distinguish two frontiers having the same earliest time and max SOC but materially different intermediate tradeoffs.

### Controls that isolate the mechanism (not a fragmented production method)

| ID | Purpose |
|---|---|
| N-S | Same encoder, context, compatibility computations, decoder, loss and search; only one actual scalar state, from the current optimal closure witness when available, otherwise earliest attainable state. Explicitly document fallback. |
| N-E | Same method but uses earliest and max-SOC attaining states. Stronger scalar summary. |
| DC-RF | Same model with M attainable frontier tokens and candidate-conditioned query. |
| DC-RF-global | Frontier tokens pooled by candidate-independent attention, otherwise same decoder and exact environment. A single optional ablation of candidate conditioning, run after the main pilot. |

Use one implementation with an observation-mode switch, not four duplicated architectures. Match capacity/parameter count as closely as feasible, and disclose any differences. The scalar controls must still access the same exact charging physics for accepted actions; otherwise improvements conflate observation and solver strength. For N-S/N-E, pad or mask the token axis appropriately; do not repeat one state M times just to create artificial overhead. Also report their native lower runtime. Do not allow a scalar model to consume the full-frontier descriptor through an accidental shared context. Compare feature tensors for the same prefix and confirm the only intentional observation difference.

## 3.2 One decoding algorithm: bounded policy-guided constructive search

Greedy decoding (beam width 1) is an essential diagnostic, but a limited fleet with hard TW can cause irreversible customer assignment mistakes. The production method uses a **small bounded beam**, for example width 4 or 8, selected prospectively on validation only. This is one policy, one mathematical environment, one search procedure. No ALNS/ILS postprocessing in the proposed method.

- Start with an empty route and K available vehicles. Maintain immutable partial states, cumulative policy log-probability, exact accumulated closed objective, and the current frontier. At a depth, batch policy scores across live beam states. Consider top ranked eligible actions until the fixed per-state expansion limit or wall/call budget. Validate exact transitions; reject proven infeasible actions, log unresolved actions, continue to lower-ranked candidates when allowed. Include CLOSE if legal; never fabricate a route when it is not.
- Rank partial states by cumulative log policy probability under a **single frozen rule**. Since CLOSE changes action count, synchronize pruning by total actions or by customers served; if using length normalization, define it exactly and test that it does not bias fleet usage. A straightforward pilot uses action-depth beam with a separate completed pool, canonical duplicate-state detection, and max depth n+K. Compare completed branches only by their independently checked true objective. Do not prune a complete incumbent for low policy likelihood. A direct mathematically valid lower bound may be used uniformly to discard branches that cannot beat the incumbent, but no additional learned score.
- For the same state reached multiple ways, deduplicate only genuinely equivalent states under the problem model (served set, closed-route cost/cover and open order with equivalent frontier, remaining vehicles, etc.). Do not merge different prefixes just because their endpoints agree. Optional symmetry pruning must be justified and shared.
- When the search budget ends, return the best complete independently validated solution found; if none, explicit `NO_SOLUTION_WITHIN_BUDGET` with partial coverage diagnostic. A feasible singleton for each remaining customer is not a valid fallback if fleet K is exhausted. Never quietly switch to unlimited fleet or run an untimed external classical rescue. If a common rescue is investigated in a separate ablation, charge its compute and report both pre-rescue and post-rescue; it is not the primary method.

Pseudocode:

```
encode static nodes once
beam = {initial state}; best = None
for depth in range(n + K):
    score all cheap-mask-eligible actions for live states
    for state in beam:
        for action in ranked actions within expansion and time budget:
            exact = transition(state, action)
            if exact is proven feasible:
                if complete: independently validate and update best by Z
                else: add successor with policy log score
            else: record exact status, continue within budget
    beam = best W distinct live successors by frozen policy rule
    if no live successors or deadline reached: break
return best or explicit failure
```

Record policy forwards, exact extensions, closes, masks, deferred/unknown actions, live beams, dead-end reason, peak memory and wall time. Record the first feasible solution time and improvement trace. This approach offers a single coherent alternative to the brittle greedy rule, without multiplying methods. Beam width, per-state trials, temperature (if applicable), model selection rule, and budgets must be identical or matched fairly across N-S/N-E/DC-RF. Width 1 and the main width both reported; wider width is not free improvement.

## 3.3 Training — learn actions from strong complete-solution supervision

Use **cost-sensitive imitation of routing decisions** as the single learning paradigm. No energy regression, no prediction of physical feasibility, no route-value network, and no mandatory REINFORCE. The policy predicts a distribution over next actions. Supervision should incorporate downstream complete-solution quality and the fleet limit, not just immediate closed-route marginal gain.

### Teacher generation

Implement one strong, capacity/TW/K-aware classical solver (Stage 4 also uses it as a baseline) using the validated exact fixed-order evaluator: multi-start or seed-diversified constructive insertion + one well-tuned local search/ILS with relocate, swap, 2-opt/2-opt*, route elimination/split only when K allows, and small ruin/reinsert perturbations if useful. Use safe analytical feasibility bounds and route caching. This is the teacher and external reference, not an algorithm embedded in DC-RF. Under TW, V2 charging lower bounds remain valid as optimistic duration bounds where assumptions hold, but V2 fixed-order solver is not sufficient; use the new validated evaluator. Spend effort making the teacher good, not inventing many baselines. On tiny cases compare to exact optima. Validate every teacher solution, record budget and failed cases. Do not use generating witness as teacher target without independent improvement. If teacher cannot find feasible covers on a core case, retain the failed row, do not silently filter the test. Training selection can use valid labels only with explicit coverage and bias report.

Represent teacher route sets as customer orders with CLOSE markers. Augment only route order (vehicles are interchangeable); reversing a route is NOT automatically feasible with TW. Vary order of nonempty routes deterministically with multiple valid canonicalization choices, or account for symmetric actions in targets. Do not learn arbitrary fixed customer IDs or teacher-specific route order. Route schedules must be reoptimized and validated if customer sequence changes.

### Supervision that addresses future consequences

Phase A warm start: imitate feasible strong teacher trajectories using cross entropy on customer/CLOSE decisions. Include multiple equivalent feasible teacher actions where known; train on both tight and ordinary cases, not only easy. Always feed the *inference-available* state and tokens; no future route sequence, teacher remaining assignment, optimal costs or extra charge info as input. Use current route prefix and its exact frontier only.

Phase B cost-sensitive continuation: collect training-only states from teacher and from the current policy/perturbed valid prefixes. For each, evaluate a small set of eligible actions (e.g. teacher action if compatible, top policy choices, best cheap analytical choices, random exploration, CLOSE if legal; all candidates for tiny states). **Each action is forced as the next action**. Use the same independently validated bounded K-aware completion routine for all candidates, preserving closed routes and the open customer prefix. It can insert/order only unserved customers and open at most the remaining allowed routes. Cannot move already committed customers or alter closed routes. May optimize previous *charging* choices on the still-open route. Freeze per-candidate compute cap and common restarts/seeds, separately record budget failure and proven infeasible. For tiny cases use exact conditional optimum. On larger cases treat completed costs as upper-bound teacher estimates, not true Bellman values. Retain action-dependent label coverage, and compare a subsample with a larger completion budget to quantify ranking noise. Use one common completion algorithm (derived from the teacher), not separate heuristics selected for favored actions.

Let A_label be actions with valid comparable completed outcomes. For successful candidates use `regret_j=(Z_j-min_{k in A_label}Z_k)/scale_s` where scale_s is a predeclared positive remaining-objective scale (e.g. common teacher completion objective minus closed cost with lower floor). Form a soft target `p*_j ∝ exp(-regret_j/T)` on labeled successful actions. For exactly proven globally impossible actions, target zero. An unresolved/censored teacher attempt is **unknown**, not a proved impossible action; exclude it from cost comparisons and log its count. States with fewer than two comparable labeled actions are usable for single-teacher imitation only when a valid witness exists. Use masked listwise cross entropy `-sum p*_j log pi_theta(j|s)` normalized over labeled actions for this phase; keep full-action teacher CE and optional proven-infeasible-action masking as separate terms only if their weights are specified before fitting. The target is a probability of a routing action based on complete solution comparisons, not a neural estimate of cost. No regression heads. Include CLOSE targets, avoid action-class imbalance, and report the number of successful alternatives and label uncertainty. Do not infer that the highest target action is globally optimal on nonexact cases.

Use one bounded dataset-aggregation round after warm start: generate fresh states from each model or a fixed mixture of the matched policies, label with the same completion procedure, and train **all controls on the same union of states and labels**. This addresses exposure bias while preserving experimental fairness. Avoid accidentally granting DC-RF more training data or a more favorable teacher. The teacher may use full mathematical information; all students see only their designated observation. On-policy experience belongs only to training instances. No holdout label generation that is later reused in training.

### Training recipe and compute discipline

Initial pilot: 600 distinct training instances, 180 validation cases, 3 independent seeds per main model, width 128 (reduce jointly to 64 on CPU if needed), AdamW, learning rate around 1e-4 to 3e-4, batch by states/instances according to memory, gradient clipping 1.0, ~30–60 epochs or equal frozen update budget, early stopping by **returned full-cover rate and objective** on validation, not CE alone. Record device, seeds, actual wall and CPU/GPU hours, optimizer/scheduler, data sizes, teacher label hours and training curves. Freeze a modest hyperparameter grid (at most 2 learning rates, 2 temperatures, 2 beam widths; sequential rather than exhaustive Cartesian search). Use matched tuning budgets. If CPU only, begin with a smaller 20/50-customer pilot, measure cost, then scale under an explicit approved budget. Do not run several days of training blindly. Save best validation checkpoint and training metadata; checkpoint by complete solution performance, with coverage prioritized.

Use 600→2,000 learning-curve expansion only if validation coverage or objective still improves and labels/compute permit; the final training budget is chosen on validation before confirmation. A serious final study should use at least 5 training seeds (more if feasible), paired evaluation on the same instance IDs. No cherry-picking seed/checkpoint after seeing test results. Report both a predefined deployment checkpoint selection on validation and the across-seed results. All models get the same seed count and budgets. No claim of a specific neural improvement before the data exist.

## 3.4 Pilot and bounded improvement cycle — mandatory actual learning test

Run all main matched learned models on independent development validation with greedy and selected beam widths, and compare one exact-evaluation classical solver. Record complete cover rate, solution quality conditional on common feasibility, complete-solution regret against strong teacher/known optima, end-to-end time, time to feasible solution, and compute. Measure the difference in selected actions **and subsequent full solutions**, not just attention pictures. Evaluate ordinary/high exposure and hard-window/tight-fleet strata separately with the same trained models. Do not use a few high-performing instances as the sole success population.

If the first pilot is weak, diagnose root cause before making a single change:

| Observed failure | Required diagnostic and permitted response |
|---|---|
| Poor teacher solutions | Compare teacher to exact tiny optima and stronger budgets; fix evaluator or teacher quality for ALL models; regenerate matched labels. |
| High train/validation action error | Check input normalization, label quality, gradient/mask correctness; improve teacher targets or train budget within frozen search grid. |
| Good imitation but poor returned solutions | Inspect late-route dead ends, CLOSE decisions, distribution shift; perform the one planned shared dataset-aggregation round or tune the common beam expansion rule. |
| DC-RF equals scalar despite good training | Check actual token diversity, candidate-dependent attention, frontier information leakage to scalar, label counterfactuals; improve the candidate-dependent token sampling or compatibility descriptor once, then retest ALL matched controls. |
| DC-RF improves objective but too slow | Profile token extraction, cache, encoder batching and exact calls; remove redundant work or tune common beam width under equal time, not hide costs. |
| All methods fail tight-fleet cases | Analyze input feasibility certificates and dead ends; do not relax test instances. Improve the common decoder/teacher within the same method, or report limits. |

Allow **one prospectively bounded correction cycle** after the planned training and diagnostic. Record the initial runs, rationale, modified hypothesis/design and rerun matching controls on a fresh development subset if required. No architecture switching or multiple new metaheuristics. Do not iterate until a p-value or result is favorable. Separate bug corrections (must fix and rerun affected rows) from scientific changes (must freeze a revised development protocol). If the actual neural comparison remains negative, finish a transparent Stage 3 report; do not claim the intended method works or open a locked confirmation simply to hunt a better subgroup.

### Stage 3 decision and deliverables

The gate concerns the **trained policy**, unlike V3. Prospectively freeze the following default practical criteria, or a more appropriate justified margin before first learned outcomes, using only Stage 1–2 calibration difficulty and application needs:

- Primary population: fixed in Stage 1 (limited fleet with hard windows and material charging exposure). Compare DC-RF to BOTH N-S and N-E, with matched budgets and no worse final validation. Complete feasibility rate should be at least as good within a predeclared tolerance (default 2 percentage points). A feasibility advantage is meaningful only on actually feasible instances or with explicitly classified unknown ground truth.
- Scientific signal: ≥1% mean paired complete-solution objective saving on common feasible cases **or** ≥5 percentage points better coverage at no more than 1% common-feasible deterioration. Include instance-level uncertainty and coverage denominators. These are useful design targets, not universal journal thresholds; do not reject a clear practically relevant effect solely on an arbitrary small pilot p-value. A positive signal with uncertain interval warrants appropriately powered confirmation, not a claim of success. Report all strata and seed variation. No-charge should not suffer material degradation (>1% target), and all accepted outputs must pass independent validation.
- Efficiency: show a plausible time-quality tradeoff at matched wall budget against scalar models and classical solver, not a free beam advantage. A quality gain with higher cost can be valuable only if the cost is transparently justified and there is a practically relevant region of the anytime curve.

Freeze checkpoint/selection rule, beam/compute budgets, all outcomes and decision before Stage 4. If both coverage and quality signals are absent after the bounded correction, do not conduct a fishing expedition on locked test data. Deliver actual model code, trained checkpoints or reproducible retrieval, comparative raw rows and a candid decision. If only the classical method performs well, preserve it as a baseline; do not relabel it as DC-RF.

Minimum files: `rf_nco/policy.py`, `rf_nco/environment.py`, `rf_nco/decode.py`, `rf_nco/train.py` (or similarly compact interfaces), a single shared teacher/baseline implementation, `configs/v4_learning.json`, `results/v4/stage3/` raw labels/manifest, training curves, model fits, complete decoded solutions and paired pilot results; `docs/v4_stage3_report.md` with math, data/compute budgets, negative results and the actual learning decision. Keep small canonical records in Git, store large raw artifacts with verified references rather than duplicating them.

---

# Stage 4 — Run the paper-quality comparative study

**Objective:** establish whether DC-RF is a credible optimization method, not merely an interesting attention module. Stage 4 is the independent confirmation of the frozen Stage 3 method. If Stage 3 produced no defensible signal, close out as a negative actual-learning study instead; do not erase that result or change thresholds. If it produced a legitimate signal, execute Stage 4 even if validation confidence intervals are wide, with appropriate sample size planned without using locked outcomes.

## 4.1 Baselines and comparison fairness

Keep the central comparison compact:

| Comparator | Purpose |
|---|---|
| Strong classical TW/K-aware solver from Stage 3, with independently tuned configuration | Main practical competitor under same physics and wall time. Include longer-run references and exact tiny solutions. |
| N-S and N-E | Matched causal tests: does the continuous frontier observation help? |
| DC-RF-global (optional, if main signal survives) | Is candidate conditioning, rather than extra tokens, the source of benefit? |
| Relevant published neural method (Wang HAA/AEDRL or DPDP-derived control) | External comparison where code/data/physics are genuinely compatible. If not executable or different model, clearly label as conceptual comparison; implement a faithful compatible typed-attention scalar control rather than inventing authors' results. |

Use the strongest compatible classical results, not only weak sweep or greedy. Audit source and objective semantics before quoting gaps. If exact BPC solver/data is available, compare in the genuinely matched model or use it to certify small cases under our own objective if adapted correctly. When original benchmark BKS differs (distance vs elapsed time, station restrictions, flexible start), use recomputed compatible strong references and label them as reference upper bounds, not global optima. Do not claim state of the art simply by comparing to a weak reimplementation. Retain literature numbers with source/date, hardware and time limits separately from same-hardware tests. If no strong matched external solver is available, disclose this as a material limitation and strengthen the single classical reference with independent budget/quality audit.

**Do not insert competing algorithms into the production DC-RF method.** These are experimental baselines and ablations. The paper needs one method and a small set of meaningful controls, not a long list of unrelated mechanisms.

## 4.2 Frozen evaluation matrix

Primary evaluation: ≥300 fresh synthetic cases, with ≥100 independently generated cases in the predeclared main hard-window/limited-fleet/charging-constrained population. Increase if necessary based on development effect variability and power calculation; record the target effect and uncertainty. Use all preselected compatible benchmark cases and explicitly documented derived instances; no dropping difficult ones. Include no-charge and wide-window controls, tight/loose fleet, charging intensity, unseen curves and larger size. Report original Montoya regression separately; a full new Montoya campaign is secondary and not a substitute for the new problem. Avoid spending a large budget reproducing unrelated legacy studies. Run exact small-instance comparisons to establish objective quality and feasibility.

For each method and paired instance use fixed short, medium and longer wall budgets, e.g. 1/5/20/60 s selected prospectively by size and available hardware, and record anytime traces at common checkpoints. One primary budget per size chosen on validation (e.g. 5 s at n20, 10 s n50, 30 s n100); present full curves rather than choose whichever wins. Compare greedy width=1 and the selected main beam separately; ensure all methods start with comparable information, no hidden teacher/witness warm start, no precomputed optimized solutions for only one method. If model initialization/caching is amortized, also report cold-start and per-instance timing. Match CPU cores, GPU allocation, thread counts, and include feature, encoder, exact checks, reconstruction, fallback, validation, transfer and initialization. Report CPU/GPU hardware and wall-clock separately; do not equate exact call count with time. A secondary equal-exact-call budget can diagnose efficiency. Training/label preparation costs and amortization across deployment instances must be disclosed; calculate break-even only when there is a positive measured saving.

Use five independent model fits where feasible and several paired search seeds/repetitions where stochastic. Repeated seeds on the same instance are not independent cases. Interleave methods, avoid machine contention, and record timeouts/overshoots. Keep solutions discovered within the budget; do not add untimed search after cutoff. All runs, including failures, get a row. Independent final validator must check all accepted routes (coverage, K, payload, TW, SOC, charging, time, objective decomposition); invalid outputs are failures, not large but feasible objective values.

## 4.3 Primary outcomes and statistics

Predeclare a joint primary outcome: **feasible complete-cover rate** and **solution objective on paired common feasible cases**. Report both, since conditioning on success can bias apparent objective improvement. Include denominators, per-instance wins/ties/losses, failures by reason, coverage difference and paired confidence intervals. Use exact known-feasible/witness classification for synthetic core, distinguish unknown for stress/external. An accepted feasible solution may exist even if teacher fails; do not equate failure with problem infeasibility.

- Pair objective relative difference `(Z_control-Z_RF)/Z_control` and absolute hours; median, mean, IQR and full distribution. If published compatible optimum/reference available, gap `(Z-Z_ref)/Z_ref`, explicitly distinguish optimality gap from best-known reference gap. Compare all objective components, vehicle count, waiting and charging. Report all sizes/regimes, not just favorable high exposure. A charging gain can arise through assignment changes; charging duration alone not total benefit.
- Instance-cluster bootstrap (≥10,000 replicates, stratified by frozen strata where applicable) with each instance's seeds kept together. Paired coverage difference CI and exact/binomial intervals for rare or zero incidences (avoid V3's misleading zero-to-zero bootstrap). Consider paired permutation/Wilcoxon test if appropriate, with correction for multiple primary comparisons; predeclare tests and effect sizes. Distinguish practical margin from statistical significance. For objective, perform coverage sensitivity such as paired all-case rank or predefined failure-penalized reporting as separate metric with explicit penalty and sensitivity; never present penalized failures as actual costs. Report target-attainment/time curves with failures censored or fixed-horizon restricted time and coverage; no exclusion of misses from runtime comparisons.
- Show uncertainty across training seeds, not only best checkpoint or favorable seeds. Analyze paired high-exposure interactions as predeclared; subgroup results not primary if discovered after the fact. A causal attribution of frontier attention requires better performance against both scalar models under the common environment, and ideally candidate-independent pooling ablation. A fair external result requires a meaningful quality/compute or coverage tradeoff against the strong classical method. If both claims are not supported, narrow the paper accordingly.

Suggested **aspirational research outcomes**: 100% validity of accepted solutions; ≥95% complete cover on witness-feasible primary population at a practical budget (aim for near-full coverage); ≥1–3% objective improvement over matched scalar policy or materially higher coverage; competitive strong-classical gap (ideally ≤3–5% for a fast neural solver, preferably better; not a guaranteed acceptance bar); better time-to-quality or a demonstrable high-constraint advantage; robust performance on unseen physics/geometries. Report actual numbers, no promises. Do not make publication readiness depend on arbitrary target percentages alone: consider novelty, practical effect, uncertainty and strong baseline evidence together. A small effect with clear speed benefit can be interesting; a large advantage over an inadequate baseline is not.

## 4.4 Essential ablations and explanatory experiments

Do not build a separate architecture for each idea. Use the same model/environment and run these focused comparisons:

1. **Resource information:** N-S vs N-E vs DC-RF, same physics, exact transitions, teacher data, training and budget. Confirm that the frontier is more than just a larger embedding. Record how many real tokens differ, action differences, dead-end rates and resulting objective.
2. **Candidate conditioning:** DC-RF vs candidate-independent frontier pooling, where feasible within budget; test whether each customer's deadline/energy query matters. Optional if main result is negative; no endless ablation matrix.
3. **Problem mechanism:** predeclared tight/wide windows, tight/loose K, ordinary/high exposure and no-charge control. Same learned model unless explicitly testing retraining. Show if effect grows when charging flexibility is valuable. Include linear/secant charging as physical sensitivity only with actual nonlinear revalidation, never assume linear feasible schedules are valid. This is an explanatory experiment, not a different main method.
4. **Compute and robustness:** greedy vs selected beam under same budgets; 12 vs 24 tokens on validation only if necessary, exact-engine overhead, unseen curve shapes/charger speeds and scaling. Show feasibility and matched time. Do not evaluate hundreds of token/beam variants on test.

Case studies: pick illustrative examples using a deterministic selection rule (e.g. first ID from each win/tie/loss category, not best cherry-picked). Visualize attainable frontier with candidate deadlines, charging station selection and final SOC route profile; show at least one failure. Attention weight is not proof of causal reasoning; pair it with controlled observations and outcome differences. Include a real schedule with route, waiting/service times, charging intervals and capacity. Analyze whether better results are due to fleet allocation, deadline slack, reduced detours or charging use.

## 4.5 Required paper tables and plots

Produce canonical CSVs and publication-quality vector/PNG figures from raw results (one script, no manual editing of numbers):

- Table 1: model/problem and data source comparison; TW and K statistics, actual charging exposure, instance sizes and feasible ground-truth status.
- Table 2: independent mathematical correctness, tiny optimum comparison, time/energy tolerances and status coverage.
- Table 3: primary complete-cover rate and paired objective/time versus strong classical and matched neural controls, with CIs and seed counts.
- Table 4: external/native/derived benchmark results (keep objective conventions separate, include per-instance references in supplement).
- Table 5: focused frontier/conditioning ablations and constraint-regime interactions.
- Table 6: scaling, unseen physics, compute and training cost.
- Figures: single method schematic; actual attainable frontier/deadline mechanism; anytime quality and feasibility; paired instance effect plot with CIs; runtime breakdown; one success and one failure route case. No decorative plots or unsupported aggregate rankings.

Raw result schema should include `instance_id, base_geometry_id, split, size, regime, K, method, training_seed, search_seed, budget_s, status, feasible, objective_h, travel_h, service_h, charge_h, wait_h, vehicles, gap_reference, wall_s, first_feasible_s, exact_extends, closes, cache_hits, dead_end_reason, model_hash, protocol_hash, solution_ref`. Include exact configuration, data hashes and commands; no duplicate enormous CSV trees. Archive full solutions or compressed journal, not only summary numbers. Publish complete paired results even where DC-RF loses.

### Stage 4 completion

Freeze and run all planned confirmation rows, independently validate all outputs, reconstruct metrics from raw rows, conduct a skeptical analysis of alternatives and limitations. Never change algorithm or thresholds after viewing confirmation; if a correctness bug invalidates outputs, preserve the original, fix and rerun the entire affected comparison with a documented correction. Any additional scientific experiment after viewing confirmation is exploratory and needs a fresh holdout for confirmation. Produce `docs/v4_stage4_report.md`, canonical tables and plots, and a concise claim/evidence matrix.

---

# Stage 5 — Write a strong paper from the results, and final lightweight cleanup

**Objective:** deliver a scientific manuscript and an easy-to-use research artifact, not a giant new software project. Do not begin with a fabricated abstract or exaggerated contribution. The paper title, abstract and conclusions follow the actual Stage 3/4 evidence. A top-tier submission needs a defensible new mechanism, rigorous comparative results and a meaningful application model; the manuscript is not automatically ready just because this plan finishes.

## 5.1 Manuscript outline

1. Introduction: motivate regional/limited-fleet delivery shifts with hard deadlines and nonlinear charge choices; show why a single scalar state may hide useful options. Avoid universal claims that every urban EV needs en-route charging. State the precise research question and contributions supported by experiments.
2. Related work: nonlinear charging resource extension, exact E-VRPTW-NL, typed EV attention, learned DP, constrained neural routing. Explicitly compare Nafstad and Wang. No claim to invent PWL frontiers or EVRPTW, no superficial architecture stacking.
3. Mathematical formulation: K, TW semantics, capacity, energy, PWL charge, fixed starts and objective. Explain limits. Give exact resource transition and dominance proof, closure-mask premises and independent validation.
4. Method: one DC-RF architecture with candidate/deadline-conditioned resource attention, policy training and bounded constructive decoding; distinguish exact environment from sampled token observation. Include pseudocode, equations, parameter counts and computational complexity. All other methods are comparators.
5. Experiments: data, feasibility/difficulty, exact references, hardware, budgets, training, frozen splits; full comparative tables, statistics, scalability, generalization and ablations. No mixing original and derived reference objectives.
6. Discussion: what charging flexibility actually changes, when it helps/does not, cost tradeoffs, failure analysis, limits of modeled physics and practical relevance. No deployment savings extrapolation without evidence.
7. Conclusion: specific results and justified research claims; acknowledge negative or inconclusive findings.

Primary claim if supported: candidate-conditioned attention over attainable nonlinear charging states improves complete routing decisions under interacting deadline and fleet constraints relative to matched point-state policies. Secondary claim if supported: a competitive quality–time/coverage tradeoff against strong classical optimization. Mathematical engine correctness is an enabling result, not novelty by itself. A paper without learned benefit should not be sold as a successful neural method. If method is useful only in a carefully defined constrained regime, describe that limitation and compare ordinary cases transparently. If findings are negative, preserve a complete actual-learning technical report; request a new research decision from the owner rather than silently invent a V5 project.

## 5.2 Final review and cleanup — keep only useful active files

Keep the active `rf_nco/` implementation focused: instance, charging/PWL/frontier, independent validation, data generation/loading, environment, policy, train, decode, one baseline/teacher, CLI as needed. Keep minimal configs, original benchmark inputs, necessary derived manifests, reproduction commands, current manuscript, tests, canonical figures/tables and archive manifest. Avoid another mass refactor if current files already work. Remove stale unused architecture code, duplicate experiment runners, old prompts presented as active, obsolete configs, duplicate result tables, scratch data, cache directories, redundant checkpoints and unrelated utilities after confirming no current import/reproduction dependency. Preserve all V1–V3 and new negative evidence through immutable commit IDs and verified local/external archives; do not delete the user's backups, raw provenance, benchmark licenses or required model checkpoint. No force-push/history rewrite. If old V3 scripts are removed, their exact commit remains the reproducibility entrypoint. Large training artifacts should be compressed/deduplicated and referenced by checksum, with archive location/retrieval instructions; never claim a local-only archive is independently accessible. Keep active source and canonical records compact; avoid rigid MB targets that would delete valid evidence.

One cleanup table is enough: removed/moved path, reason, recovery pointer, dependency check. Verify applicable tests, one clean install/smoke, one reproducible result table and existing CI. Do not allocate more time to formatting, badges, packaging, or documentation than to improving the method/results. Preserve `CITATION.cff`; any license decision requires owner's permission. Do not push or publish externally beyond permissions/explicit authorization; prepare commits and report what changed. Do not misrepresent a local run as a remote CI run.

## 5.3 Required final report to the owner

Provide a concise but quantitative research assessment, answering:

- What is the exact scientific novelty relative to Nafstad, Wang and DPDP? Which closest work remains unverified, and why?
- Does the neural policy actually exist and run? What did training learn? How did it change complete routing decisions?
- What are the primary coverage, objective, runtime and confidence intervals versus BOTH scalar controls and the strongest classical comparator? How many independent cases/seeds, and what are failures?
- What did the limited fleet and time windows change, and is charging materially relevant? Are the datasets representative or modeled scenarios?
- Which performance targets were met and not met, and what is the best evidence for/against a top-tier paper?
- Is the final method one coherent mechanism? Which files were removed as obsolete, where are old results recoverable, and what reproduction command creates the main table?
- What journal and manuscript claims are justified by the actual evidence? What is not proven?

Final deliverables: implementation, trained weights or verified retrieval if actually trained, protocols, datasets/manifests, raw validated solutions, reproducible statistical outputs, current manuscript/development report, and a brief archive/cleanup note. Commit each completed stage with its evidence. The ledger must clearly distinguish `COMPLETE`, `BLOCKED`, `NEGATIVE_RESULT` and `NOT_RUN`; do not claim a stage passed if required work did not happen.

---

## Non-negotiable research rules (apply throughout)

- One proposed method. No energy prediction, PINN, regression surrogate, architectural zoo or collection of metaheuristics.
- Actual neural training and end-to-end returned-solution evaluation once mathematical correctness and resource availability are established. **Do not substitute another greedy headroom test for the neural experiment.**
- Persist through implementation bugs and routine experimental difficulties; investigate, correct and rerun. Do not stop at the first weak number. Use the one bounded correction cycle, not unlimited outcome-driven tuning.
- No fake data, fake experiment results, hidden baselines, unsupported novelty, inflated significance, or claims of global optimality from fixed-order charging.
- No test leakage or post hoc favorable dataset selection. Preserve V3 negative result as a separate study. Use new instance IDs and prospectively frozen thresholds.
- Same model physics and fair compute for comparisons. Every accepted solution must independently satisfy all constraints including K and hard windows. A timeout is not infeasibility; a partial cover is not a feasible solution.
- If compute is insufficient, execute a smaller honest matched pilot and quantify resource needs. Do not report unrun experiments as complete. If external data are inaccessible, state what is missing and use the specified transparent alternative rather than inventing data.
- A strong positive result is the goal, not a required outcome. A rigorous negative result is preferable to a fabricated positive one. Do not repeatedly change the problem merely to make DC-RF win.
- Keep research work central. Cleanup is necessary but secondary; no gratuitous framework rewrites.

## Begin now

Read the entire specification, inspect the current repository and existing negative record, freeze the new scope and data plan, perform the minimal cleanup, then execute Stage 1. Complete each stage's actual deliverables before moving on. Continue through the trained-policy experiment when the validated foundation permits. Do not just return a plan. Report any substantive blocker and the strongest completed evidence. The owner wants a rigorous, coherent method and credible results suitable for a strong paper, not another project consisting mainly of documentation, refactoring, or untested hypotheses.
