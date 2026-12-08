# Coordinated reassignment after BRF-NI

All 36 historical failures now have a certified minimum number of vehicle reassignments. Exact resource-based repair improved six of 29 primary classical incumbents and averaged a 0.088% improvement. None of the nine frozen learned checkpoints beat exact analytical repair with the same removals. The prespecified neural gate failed. The evidence supports retiring frontier-aware attention as the main contribution. The continuous charging engine remains useful for exact evaluation and physical verification.

## Progress and decisions

| Requested task | Outcome | Evidence |
|---|---|---|
| Diagnose the saved failed allocations | Certified unrestricted minima for all 36 cases and order-preserving minima for 30 | [Audit journals](../results/coordinated_repair) |
| Quantify gains beyond relocate and swap | Exact coordinated repair beat the entire one-move neighborhood on 15 of 64 common incumbents | [Summary and instance IDs](../results/coordinated_repair/analysis/summary.json) |
| Test frozen learned reconstruction | Evaluated three scalar, three forward and three bidirectional checkpoints from identical incumbents | [Matched trial journals](../results/coordinated_repair) |
| Compare identical removals and budgets | The analytical solver exhausted the shared repair neighborhood on 64 of 64 cases. The frozen gate failed | [Paired results](../results/coordinated_repair/analysis/paired.csv) |
| Benchmark the strongest existing classical solver | Ran 60 native instances at each of two budgets | [Published comparison records](../results/coordinated_repair) |

The matched study was registered from `b155665` in `8fc0214`. The primary gate required a mean bidirectional advantage of at least 0.5% over exact analytical resource repair and a positive lower endpoint of the paired 95% bootstrap interval. That gate and the 36 primary registrations remained fixed. No model was retrained. The earlier V4 and BRF-NI locked results were kept closed. The decisions to extend the historical audit only affected its search limits and certification method. [Main protocol](../configs/coordinated_repair.json) · [Order-preserving audit extension](../configs/coordinated_repair_extended_audit.json) · [Unrestricted certification protocol](../configs/coordinated_repair_assignment_audit.json) · [Resumed audit protocol](../configs/coordinated_repair_final_audit.json)

## Minimum reassignments in the failed allocations

The original diagnoses found every available vehicle in use and no feasible insertion at any remaining position in all 36 selected trajectories. A reassignment now counts a previously served customer only when its final vehicle slot differs from its saved slot. Inserting a previously unserved customer is free for this measure. Vehicles are interchangeable, so the cost is measured over assignments to the saved labels. Fleet size, capacity, service windows and charging feasibility remain binding. [Original diagnoses](../results/brf_ni/stage3/dead_ends.jsonl)

| Minimum vehicle changes | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | Unresolved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Free route order | 1 | 4 | 5 | 9 | 4 | 9 | 1 | 0 | 3 | 0 |
| Fixed relative order for customers retaining their vehicles | 0 | 4 | 6 | 3 | 9 | 4 | 1 | 0 | 3 | 6 |

Under free route order, 31 of 36 records needed at least two already served customers to change vehicles. In one record, reordering existing customers was sufficient with zero vehicle changes. Each exact count has a complete physically validated witness and a matching lower bound. The restricted analysis proved that the three records for instance `850330007` need at least six reassignments with their saved orders retained, versus exactly five when reordering is allowed. The restricted bound is 6–21 for those records. The three `850330009` records have a restricted lower bound of eight and no certified restricted upper bound. Repeated trajectories sometimes saved identical states. The table counts historical trajectories, including those repeats, and makes no population-level inference. [Initial, extended, assignment and resumed audits](../results/coordinated_repair)

The order-preserving audit exhausts increasing move counts. It explores placements and ejects customers from the prospective recipient route as needed, holding the relative order of customers that stay on their original vehicles. For a feasible target, inserting a pending customer into its target route and releasing anchors assigned elsewhere leads to subsequences of the target routes. This gives an exact search up to the completed layer. Directed metric travel and energy, nonnegative service, and monotone partial charging permit shortcuts through deleted customers. Exact route duration cannot increase when customers are removed, and an infeasible subsequence cannot be extended to a feasible route in the same order. A layer cut off by the deadline contributes its established lower bound and any previously known feasible upper bound.

The unrestricted audit minimizes the number of changed vehicle labels in a binary assignment model. Capacity and incompatible pairs give initial bounds. The search then prices all potentially feasible orders for a proposed route, pruning with the direct clock lower bound. If every order fails, the entire customer set is incompatible on any vehicle. A valid cut excludes packing that set or a superset on one vehicle. Every emitted conflict came from an exhausted enumeration. Saved registration certificates and analytical repairs supplied feasible upper bounds. After the first pass, three unresolved records shared one identical partial allocation. A single resumed proof seeded with 94 previously established route conflicts certified a minimum of five in 6.07 seconds. The report rechecks customer labels, retained order where applicable, and physical feasibility for every claimed upper bound. [Certification code](../experiments/coordinated_repair_assignment.py) · [Resumed proof](../results/coordinated_repair/final_audit/final.jsonl)

## Matched repair experiments

The development registry contains 72 fresh V4 instances with 20 or 50 customers. The common multistart insertion and local-search solver supplied 64 independently validated incumbents, including 29 of the 36 registered primary cases. Seven registrations had a feasibility witness but no classical incumbent within the prescribed generation budget. One failed the witness-generation limit. All eight remain in the raw evaluation ledger. The paired objective analysis is conditional on obtaining the specified common starting solution. [Registry and incumbent records](../results/coordinated_repair)

The resource selector searches for exchanges that become possible after releasing competing customers. It uses residual payload, the direct service clock, and a proxy for charging requirement to rank groups, then uses exact nonlinear charging to price completed routes. In ten of the 64 cases it fell back to customers with low time slack on different routes. Repair removed four customers at size 20 and five at size 50. The geographical control used the same cardinality. Each frozen model used the same removals and retained order as the analytical resource solver. The two classical controls were the complete single relocate/swap neighborhood and the existing multi-step local search using all its moves. Each arm had 1.25 or 2.75 seconds, with its applicable selection cost charged to its budget. Each improvement was independently checked before it could replace the incumbent.

An initial version of the one-move control omitted relocations into an unused vehicle. The corrected control included them and exhausted the expanded neighborhood on all 64 incumbents. All 64 resulting objectives matched the original control. Both runs are preserved. The table uses the corrected run's timings, which were measured in a standalone replay. [Corrected one-move control](../results/coordinated_repair/relocate_review/relocate.jsonl)

| Method | Primary mean saving from incumbent | All-case mean saving from incumbent | Primary median seconds |
|---|---:|---:|---:|
| Complete relocate/swap | 0.000% | 0.004% | 0.015 |
| Existing multi-step classical search | 0.000% | 0.053% | 0.083 |
| Exact geographical repair | 0.000% | 0.057% | 0.012 |
| **Exact resource repair** | **0.088%** | **0.182%** | **0.036** |
| Frozen scalar reconstruction | 0.080% | 0.124% | 0.108 |
| Frozen forward reconstruction | 0.059% | 0.107% | 0.128 |
| Frozen bidirectional reconstruction | 0.079% | 0.110% | 0.163 |

Exact resource repair beat every possible single relocate or swap on 15 of 64 cases, including six primary cases, with paired mean savings of 0.177% overall (95% interval 0.073% to 0.302%). It beat the multi-step classical search in 15 cases and lost in one, with an overall paired mean advantage of 0.127% (−0.042% to 0.281%). Its effect against geographical selection was 0.124% (−0.022% to 0.262%) overall, and 0.088% (0.012% to 0.214%) on the primary subset. These are modest changes to strong starting solutions. The all-case intervals leave the advantage over the stronger local-search control and geographical selection uncertain. [Paired bootstrap contrasts](../results/coordinated_repair/analysis/paired.csv)

| Frozen policy vs exact resource repair | Primary paired mean saving | Instance-bootstrap 95% interval | Wins / ties / losses |
|---|---:|---:|---:|
| Scalar | −0.008% | −0.018% to 0.000% | 0 / 26 / 3 |
| Forward | −0.029% | −0.071% to −0.004% | 0 / 24 / 5 |
| Bidirectional | −0.009% | −0.025% to 0.000% | 0 / 27 / 2 |

The pairing averages the three saved models within each instance and resamples instances in 10,000 bootstrap draws. Positive savings favor the named method. Analytical resource repair exhausted the matched four- or five-removal neighborhood in all 64 cases, so learned ranking could only match its best objective on this neighborhood. Even reaching ties took longer in median wall time. These data give no reason to modify fleet-state inputs or retrain the attention models for this repair mechanism. All 832 final plans were independently checked and the repair comparisons stayed within their nominal wall budgets. [Complete trial analysis](../results/coordinated_repair/analysis/summary.json)

## Published nonlinear-charging headroom

The published benchmark uses 60 original Montoya cases and the 2025 Nafstad, Desaulniers and Stålhane supplement, Tables 14 and 15. Both use fleet travel plus charging in hours, keep service times in route feasibility, and allow station-to-station travel. The original cases have no customer time windows, payload load or vehicle cap. This benchmarks the classical solver under the native charging problem. The matched fleet-assignment study uses the separate synthetic V4 setting. [Original Montoya dataset](https://www.vrp-rep.org/datasets/item/2016-0020.html) · [Published article](https://doi.org/10.1287/trsc.2024.0725) · [Official supplement](https://publications.polymtl.ca/64567/2/2025_Nafstad_Branchpriceandcut_electric_vehicle_routing_problem_supp.pdf)

| Customers | Budget | Feasible | Mean gap to best pinned published upper | Exact matches at published precision | Observed median wall time |
|---|---:|---:|---:|---:|---:|
| 10 | 1.25 s | 20/20 | 0.90% | 17/20 | 0.21 s |
| 20 | 1.25 s | 20/20 | 6.58% | 2/19 | 1.25 s |
| 40 | 1.25 s | 2/20 | 8.17% | 0/0 | 0.90 s |
| 10 | 6.00 s | 20/20 | 0.90% | 17/20 | 0.24 s |
| 20 | 6.00 s | 20/20 | 4.59% | 3/19 | 3.18 s |
| 40 | 6.00 s | 20/20 | 22.69% | 0/10 | 5.72 s |

Gaps to published uppers use only covered cases and the smaller pinned upper when the archived publisher supplement supplies an additional value. The match denominator counts covered cases with equal published primal and dual values and zero reported gap. At six seconds the mean gap on those closed cases is 0.90%, 4.73% and 29.12% at sizes 10, 20 and 40. On open cases at size 20 and 40 the respective means above the published dual are 4.83% and 19.36%. The 8.17% at size 40 in the short-budget run covers just two instances. Timing here is the local Windows CPU time and supports no cross-machine speed claim. Three of 120 benchmark runs returned more than 1 ms past the cooperative wall limit, with a maximum overrun of 1.22 ms. Every accepted schedule was validated before the deadline. The headroom at size 40 remains large even with all inputs covered at six seconds. [Transcribed primal and dual bounds](../data/source/montoya_nafstad_2025.csv) · [Other pinned published uppers](../data/source/montoya_reference_snapshot.csv) · [Raw schedules and benchmark summaries](../results/coordinated_repair)

## Reproduction

The experiment manifest records input fingerprints, the software environment, and command order. The existing V4, BRF-NI, and archived research remain available. Replaying the tables and physical validation uses the saved raw schedules. To rerun the original experiments, use the repository's pinned CPU learning environment and install `scipy==1.18.1` for the assignment audit. The original budgeted runs depend on machine timing.

```powershell
py -3.12 -m unittest discover -s tests -q
py -3.12 -m experiments.coordinated_repair_report --root results/coordinated_repair --output reproduced-coordinated-repair
```

[Experiment manifest](../results/coordinated_repair/manifest.json) · [Replayed summary](../results/coordinated_repair/analysis/summary.json)
