# Construction diagnosis for BRF-NI

## Design

The stage began from the frozen V4 revision. We generated 120 fresh instances using the existing V4 generator, physics and objective. The new seed band fixes 48 high-energy, tight-window, tight-fleet registrations and 72 factorial controls. The generating witness certified 118 cases, including 46 primary instances. The two unresolved primary registrations remain in the raw dataset and are excluded from the witnessed-feasible rate. Their latent feasibility is unknown.

Strict append places a customer at the end of the last route or opens a vehicle. The route-tail control may extend any existing route. Unrestricted insertion can inspect every position in every route. All run with the identical exact forward evaluator, fleet cap, three starts and 1.25 or 2.75 seconds for 20 or 50 customers. Cheapest insertion uses the same V4 deadline-oriented customer orders in the three spaces. Regret-2 uses the cost difference between the best placements on two distinct routes, giving priority to customers with only one feasible route. This explicitly tests the effect of reopening a route separately from insertion between customers. A randomized method order per instance reduces systematic timing effects. The unchanged V4 exact insertion-plus-local-search baseline receives the same wall budgets.

## Results

| Construction | All witnessed cases | Primary cases | Primary median exact calls | Primary median seconds |
|---|---:|---:|---:|---:|
| Strict append, cheapest | 1/118 | 0/46 | 17.5 | 0.001 |
| Any route tail, cheapest | 81/118 | 26/46 | 58.5 | 0.008 |
| Full insertion, cheapest | 100/118 | 36/46 | 107.5 | 0.039 |
| Strict append, regret | 0/118 | 0/46 | 282.5 | 0.062 |
| Any route tail, regret | 31/118 | 6/46 | 363.5 | 0.146 |
| Full insertion, regret | 84/118 | 25/46 | 453 | 0.217 |
| V4 classical search | 105/118 | 38/46 | 185.5 | 0.076 |

Cheapest unrestricted insertion gained **21.7 percentage points** over the stronger matched route-tail control on the primary population (95% paired bootstrap interval 8.7 to 34.8 points). Its cost was **7.41% lower** on their 25 common complete cases (interval 5.31% to 9.81% lower). Strict append produced no complete primary solutions under these analytical rules, so the paired objective contrast against it is unidentified. Regret insertion improved primary coverage by 41.3 points over matched route tails, with only five common solutions. It was slower and completed fewer cases than the cheapest rule. The exact forward results should remain part of any subsequent baseline comparison.

The incumbent V4 classical search still completed two more primary cases than cheapest insertion. On 35 shared primary cases the construction-only objective was 2.81% higher (1.78% to 4.01%). Its run-wide aggregate charging share was 1.86% on its primary covers, with 67 charged routes. All 402 complete plans from the seven comparator variants were repriced and independently validated. These results satisfy the structural design threshold against the matched route-tail control and justify investigating the mathematical insertion mechanism. The experiment provides no basis yet for authorizing an expensive training campaign or weakening the classical comparator. [Protocol](../configs/brf_ni_stage1.json) · [Raw comparison and verification](../../../results/brf_ni/stage1/analysis/summary.json)

## Historical V4 replay

We selected nine logged failed rows per size, prioritizing primary cases and keeping at most one seed per instance. The forced strong-teacher route sequences completed on all 18 under the V4 environment. The frozen neural weights failed again on 14 cases, of which one stopped at the wall limit. At 13 of those 14 terminal representative leaves the exhaustive one-step V4 action census found no successor surviving its bound. Four replays found a complete route this time, consistent with a wall-timed historical diagnostic.

Among 83 residual customers in the 14 failed representative leaves, 75 were rejected by the V4 action rules or exact transitions at the observed state. Of those, 74 had an exact placement with modifiable routes. Only one residual customer required an interior position after all tails were reopened. Reusing cheapest feasible insertion positions with the regret decision policy completed four of the 14 failed leaves. This identifies closing routes too early as a distinct and frequent single-customer obstruction. Full rescue remains a coupled assignment problem. Individual placements can compete for the same vehicle or deadline. The fresh matched experiment supplies the separate evidence for the value of interior positions. [Historical replay journals](../../../results/brf_ni/stage1)

## Literature boundary

Luo et al.'s L2C-Insert trains constructive insertion on TSP and CVRP. This project tests whether continuous charging compatibility at an insertion gap improves routing under hard EV service windows. Nafstad et al. already derive nonlinear forward and backward resources and combine them in exact pricing. Their native distance-based benchmark objectives and station-arc conventions require a compatibility audit before comparison. Wang et al. use point resources and overlap heuristics in attention and report a different treatment of time-window penalties. The remaining research question is the incremental value of backward resource information over matched scalar and forward-only insertion policies. [L2C-Insert](https://proceedings.neurips.cc/paper_files/paper/2025/hash/7e3192a54b4ce5855a90dc182eac2036-Abstract-Conference.html) · [Nafstad et al.](https://doi.org/10.1287/trsc.2024.0725) · [Wang et al.](https://doi.org/10.1109/TVT.2026.3665950)
