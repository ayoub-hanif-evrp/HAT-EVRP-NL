# HAT-RL V3 fragment reconstruction

## Question and endpoint

Can a policy construct better complete partitions than analytical search from the same incumbent and within the same wall budget? The development threshold was 0.5% mean saving against compatible continuation, a positive lower paired 95% interval, and a positive lower interval against analytical ranking. The original V2 locked population was excluded throughout. The declared ceiling was 14,400 aggregate worker-seconds. [Registration](../configs/hat_rl_v3_fragments.json)

## Audit of V2

On re-reading the five original native transfer records, greedy PPO chose the chain and maximum effort on all 16 decisions. Thirteen returned no promising closure and three returned unresolved or infeasible. All 16 failed to improve the incumbent directly. The published +0.324% development estimate uses a restored, strict-cache, shared-environment continuation control. A standalone uninterrupted pinned executable is a distinct comparison. [Original raw returns](../results/hat_rl_v2/closure-transfer/trials.jsonl)

We refit the normalized fixture policy and compared sampled restarts with systematic analytical root-and-effort exploration under a common 0.15-second budget on 48 fresh fixtures. For 6, 12 and 9 customers respectively, PPO minus analytical averaged +0.206, −1.351 and −5.197 percentage points of saving. The six-customer comparison had 14 ties in 16 cases. The nine-customer paired interval was [−10.334, −0.006]. These outcomes implicate comparator strength and the difficulty of uneven groups. They leave the specific effect of fragment representation unresolved. [Fixture audit and per-case returns](../results/hat_rl_v3/fixture-diagnosis.json)

## Reconstruction and learning

A state contains an incumbent, working solution, feasible route pool, pricing caches, previous incumbents, RNG and search cursor. In the first generator, three routes are cut into prefix and tail fragments. The policy can attach each tail to any of four bins. Empty bins disappear, enabling merges, and a fourth occupied bin creates a split. Up to 64 destination triples are enumerated. The initial measured table includes six high-bound-ranked completions and six sampled alternatives per state. A separate strategic head chooses continuation or reconstruction. Three masked destination choices specify a complete partition on the available support. Intra-bin ordering, the three source routes and cut positions use heuristics. This is a constrained structural policy.

Customer coverage holds because every cut partitions one original order and assigns every resulting fragment exactly once. Before pricing, the executor checks the changed customer multiset. Summing the admissible lower bounds of the proposed orders gives a safe rejection rule for an immediate strict incumbent improvement. This rule applies to those exact orders. Reordering requires a new bound. The physical engine prices the surviving orders, and the independent cover validator checks accepted changes. The neural cost-residual estimate affects priority only.

On 42 training instances, the residual network used feasible route-pool prices as targets for realized cost above the bound. Its held-out mean absolute error was 0.04394 h, compared with 0.04959 h using the bound alone. The comparison uses 18 disjoint development instances and the observed attainable route cost. It does not measure optimal fixed-order pricing error. Mining physically validated incumbent histories yielded 973 localized pairs with matching customer coverage. Hindsight ranking, counterfactual value regression including unsuccessful actions, and supervised path initialization preceded PPO. These ingredients were trained together, so the aggregate objective result cannot isolate their individual contributions.

Full-return PPO samples actual decisions on a finite table of measured physical outcomes, then separately fine-tunes through new calls to the optimizer. Myopic PPO uses immediate credit at the terminal decision. The contextual-bandit control chooses the largest fitted action value. The strategic and reconstruction heads are separate and share an encoder. Training uses three fit seeds. Bootstrap intervals resample whole instances and average repeated starts and fits within instance. The clock given to new V2 training and deployment matches the remaining decision budget while preserving the classical scheduler. Legacy checkpoints retain their recorded clock behavior.

## Mature-state experience and attribution

The library contains 60 generated 80–320-customer instances, 300 optimizer snapshots at nominal ages 3, 7, 12, 20 and 35 seconds, 3,600 structural interventions and 300 continuation controls. The 42/18 split is by instance. The 300 full serialized states are stored in the local archive documented by its checksum receipt. The portable per-case files include raw schedules, features, alternative returns, witness histories and instance fingerprints. [Archive receipt](../results/hat_rl_v3/archive.json) · [Collection and branch logic](../experiments/rl_v3_experience.py)

Of 3,600 tail proposals, 3,590 failed the mathematical bound, nine priced as nonimproving and one was unresolved. None immediately improved the incumbent. Against continuation, 166 final returns won, 177 lost and 3,257 tied. Those wins arose downstream of the structural attempt. In 191 of 210 training states continuation was best or tied for best, and the supervised argmax resolves ties in its favor. All three greedy full-return policies subsequently tied continuation on all 18 held-out instances. This identifies both a support problem and a concrete mechanism favoring strategic abstention. In the 0.35-second replay, 537 of 3,900 calls returned late, with maximum elapsed time 1.442 s. Physical acceptance still used the absolute cutoff. Branch construction and repeated use of a measured table differ from a timed deployment decision.

## Physical refinements and controls

The first repair builds a new partition around a feasible pool route, reconnecting its complementary fragments. The second removes short boundary fragments near customers on other routes and inserts them into different bins at their best geographic gaps. The insertion fit uses paired continuation, random, analytical and on-policy branches. Nonzero signed counterfactual targets supervise the macro choice and ranking. PPO retains the verified terminal saving. Both generators train on the original training split. The physical development comparisons cover five snapshots for each of 18 separate instances and three trained policies. They include menu construction, inference, pricing and ordinary continuation within the arm deadline. [Online protocol](../configs/hat_rl_v3_online.json) · [Insertion refinement](../configs/hat_rl_v3_insertion.json)

| Physical policy | Saving vs compatible continuation | Saving vs matched analytical selection | Paired 95% interval vs analytical |
| --- | ---: | ---: | ---: |
| Tail reconnection PPO | +0.0005% | −0.0032% | [−0.0162%, +0.0062%] |
| Pool-anchored PPO | −0.0009% | −0.0120% | [−0.0468%, +0.0163%] |
| Gap-insertion PPO | −0.0071% | −0.0289% | [−0.0609%, −0.0050%] |

Analytical insertion directly improved incumbents 156 times across all proposals. PPO achieved nine direct improvements on the same support. Analytical and learned pool anchoring produced 69 and zero, respectively. These counts include repeated states, fit seeds and multiple proposals per window. Paired final objectives are the comparison endpoint. [Physical comparisons](../results/hat_rl_v3/analysis.json)

## Ranking refinement and native regression

### Learned correction to analytical rankings

After the insertion experiment, a final refinement gave the neural policy an analytical starting score. It subtracts half the predicted route-cost residual from the available bound margin, includes an explicit continuation option with zero predicted gain, and trains a neural correction and value head with physical PPO. Only the certified bound eliminates orders. Each fit attempted 512 training decisions on the training instances, allowing up to eight draws to find a promising menu. Across the three fits there were 1,189 on-policy decisions and 347 empty menus. Physical pricing and validation recorded 170 immediate incumbent improvements. These training counts come from deliberately enriched menus.

The independent development check used another 18 generated instances, a 25-second source and a 1.2-second residual window. PPO directly improved three incumbents, its initialization improved five, and analytical ranking improved 27. PPO averaged +0.00036% against compatible continuation with interval [−0.02131%, +0.01941%]. Against its initialization it averaged +0.01078% [−0.00284%, +0.03257%]. Against analytical ranking it averaged −0.00949% [−0.03013%, +0.00935%]. Both the original and refinement development gates failed. The 90-instance independent confirmation population stays locked. [Refinement registration](../configs/hat_rl_v3_rank_prior.json) · [Paired effects](../results/hat_rl_v3/physical-effects.pdf)

### Public 38-second comparisons

Two published cases, one at each of 160 and 320 customers, were run with three matched routing/fit-seed pairs. Each block includes a cold, 38-second pinned B0 run at `e2d969d`, a compatible 35-second source with three seconds of uninterrupted continuation, and a shared-environment continuation. Native checks also compare analytical, supervised, contextual-bandit, myopic, PPO, and full-support insertion decoders. The full-support variant enables every distinct destination triple of the chosen three fragments. The classical source horizon, setup and caching differ from the cold executable. Within-snapshot controls isolate intervention opportunity cost.

Full-support insertion PPO averaged −0.400% versus pinned B0 on the 160-customer case and −1.260% on the 320-customer case. Against compatible continuation the corresponding effects were 0.000% and −0.142%. The same full-support analytical control gave 0.000% and −0.044% against compatible continuation. These two cases cannot establish a benchmark-wide or 300-second result. [Per-arm native objectives and reviewed upper gaps](../results/hat_rl_v3/native-comparison.csv)

### Full 300-second native development results

The final policy was evaluated at 300 seconds on two further public cases with the first prespecified fit seed. Pinned B0 ran from cold start. The remaining arms shared one 25-second source per case, including its feasible incumbent, caches and search state. On the 160-customer case PPO saved 0.0073% against pinned B0. On the 320-customer case it lost 1.4611%. On both cases PPO finished ahead of the analytical arm sharing the same source. The 320-customer PPO arm recorded zero direct reconstruction improvements. Its 0.732% advantage over the matched analytical arm cannot be attributed to a successful PPO partition there. The two PPO gaps to the reviewed rounded upper references were 2.280% and 2.800%. [300-second registration](../configs/hat_rl_v3_native300.json) · [Objective, gap and time-to-best table](../results/hat_rl_v3/native-300.csv)

| Instance | Pinned B0 (h) | Compatible continuation (h) | Analytical (h) | Initialization (h) | PPO (h) |
| --- | ---: | ---: | ---: | ---: | ---: |
| tc0c160s16cf4 | 78.58754 | 78.65485 | 78.77485 | 79.03532 | 78.58180 |
| tc2c320s38ct4 | 110.99611 | 113.57996 | 113.44812 | 113.79818 | 112.61783 |

All ten 300-second returns passed independent physical replay. The 320-customer PPO call returned at 300.164 seconds and had saved its credited incumbent at 238.906 seconds. The pinned calls exceeded their cut by up to 0.002 seconds. The ten jobs ran concurrently. The native result represents one routing seed per case and campaign-specific hardware contention.

## Relation to previous work

Learned subproblem delegation, neural reconstruction of routing segments, and nonlinear charging optimization for a fixed route have established precedents. The narrower hypothesis here is that a policy can allocate exact nonlinear pricing among complete, coverage-preserving reconnections using physically measured counterfactual returns. The experiments evaluate that hypothesis against the same reconstruction and pricing engine. [Li, Yan and Wu](https://papers.nips.cc/paper_files/paper/2021/hash/dc9fa5f217a1e57b8a6adeb065560b38-Abstract.html) · [Destroy and Repair Using Hyper Graphs for Routing](https://arxiv.org/abs/2502.16170) · [Froger et al.](https://researchportal.bath.ac.uk/en/publications/improved-formulations-and-algorithmic-components-for-the-electric/)

## Interpretation and verification

Increasing physical experience exposed an error in attributing incidental gains to reconstruction. A branch can finish ahead of continuation even after its proposed orders fail the bound. On the original held-out table the three greedy policies chose continuation on 267 of 270 decisions. In the later insertion study the structural mechanism genuinely created better incumbents, yet analytical selection located more of them under the same budget. The residual-cost regression improvement and the verified PPO training improvements therefore provide different evidence from an end-to-end optimization advantage. The advantage required for a competitive AI claim remains unestablished.

The first-stage library shares precomputed action support across treatments. Its aggregate PPO exposure comprises 69,120 sampled episodes across the full-return and myopic fits, drawing repeatedly from 210 training states. Physical fine-tuning with fresh menu, price and continuation calls yielded 2,736 additional on-policy episodes across the tail, pool and insertion variants, followed by 1,189 physical decisions for the ranking-prior refinement. Empty-menu attempts are excluded from that latter count. Structural policies preserve incumbent monotonicity. The fitted return differences can reflect timing, cache effects, or classical continuation. The fresh and native comparisons charge inference and menu construction in the solver window. Offline fitting, schedule replay and one-time loading have separate accounting.

The SciPy-free local environment exposed a second dependency issue in a native PPO test when Torch was present. Both tests now guard the dependency they use. The optimization CI step explicitly runs the guarded dual-generation test, and the RL job discovers it as before. The local full suite passed 56 tests; the SciPy-free suite completed with four dependency skips. Each final model family has three independently seeded checkpoints. [Greedy decision audit](../results/hat_rl_v3/greedy-decision-audit.json) · [Independent physical replay](../results/hat_rl_v3/physical-replay.json) · [Run manifests and checksums](../results/hat_rl_v3/manifest.json)

## Reproduction

The recorded research jobs consumed 13,824.2 of 14,400 aggregate worker-seconds, including the fixture refit, experience collection, fitted models, physical refinements and native comparisons. This accounting excludes software tests, archive packaging, the short train-only insertion probe and offline re-verification. The portable record includes schedules, results, weights and checksum manifests. The local 1.79 GB complete snapshot archive is stored separately from Git.

Install the project research extra. Run these modules from the repository root with the pinned B0 worktree configured through the existing benchmarking environment. The full snapshot bundle can be unpacked to `.rf-nco-scratch/v3-snapshots` to reuse the actual measured states. Exact wall-clock results can vary across runs. The raw research record retains the measured outcomes.

```powershell
python -m experiments.rl_v3_experience
python -m experiments.rl_v3_fixture_diagnosis
python -m experiments.rl_v3_fit
python -m experiments.rl_v3_online online
python -m experiments.rl_v3_online development
python -m experiments.rl_v3_insertion
python -m experiments.rl_v3_online native
python -m experiments.rl_v3_prior
python -m experiments.rl_v3_native300
python -m experiments.rl_v3_analysis
python -m experiments.rl_v3_verify
python -m experiments.rl_v3_figure
```
