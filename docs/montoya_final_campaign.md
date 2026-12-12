# Final Montoya optimization campaign

This campaign extends `eb4f088` through the frozen solver `00a1a4f`. It retains the same native Montoya objective, nonlinear fixed-order labeling and route-based search. Development used the existing 24 development instances. The other 96 were reserved for confirmation. No published objective or route is provided to the optimizer. [Frozen protocol](../configs/montoya_final.json) · [Large-instance ablation](../configs/montoya_final_ablation.json)

## Five-seed benchmark

The final solver completed 600 trajectories covering every original instance with five seeds. It returned feasible schedules at 2,399 of 2,400 checkpoints. The sole missing checkpoint was at one second on `tc2c320s38cf0` with seed `86028121`. All five seeds covered every instance at 10, 60 and 300 seconds. No confirmed solution improved a reviewed published upper bound beyond rounding tolerance. [Trial and reference tables](../results/montoya_final/analysis) · [Convergence curves](../results/montoya_final/analysis/convergence.pdf)

| Customers | Mean at 1 s | Mean at 10 s | Mean at 60 s | Mean at 300 s | Best of five at 300 s |
|---:|---:|---:|---:|---:|---:|
| 10 | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| 20 | 1.43% | 0.20% | 0.07% | 0.00% | 0.00% |
| 40 | 15.91% | 0.84% | 0.17% | 0.07% | 0.03% |
| 80 | 26.87% | 5.08% | 1.86% | 1.06% | 0.33% |
| 160 | 30.85% | 8.52% | 4.26% | 3.18% | 2.42% |
| 320 | 48.77% | 10.13% | 4.28% | 2.83% | 2.20% |

Gaps use the expanded literature set and average the feasible seeds within each instance before averaging instances. The 320-customer one-second cell has 99 of 100 feasible records. Best-of-five uses five times the per-run allocation before any portfolio work. At 300 seconds, the full benchmark matched 20 of 20 closed published values at size 10, 19 of 19 at size 20 and nine of 10 at size 40. The registered mean targets were reached at sizes 10 and 20. The 80-customer target was reached when selecting the best of five. The 160- and 320-customer targets remain open even after that selection. [Detailed summary](../results/montoya_final/analysis/summary.csv) · [Validated schedules](../results/montoya_final/analysis/best_schedules.jsonl)

On the 96 reserved instances, the mean 300-second objective was 0.198% lower than the previous solver, with a 95% instance-bootstrap interval of 0.106% to 0.296%. The savings were 0.625% at size 160 and 0.255% at size 320. At one second, the mean objective for the reserved 40-customer cases was 3.79% higher, with a 95% interval of 1.78% to 5.81%. These historical comparisons match instances and budgets and average the independent feasible seeds of each version. The contemporaneous ablation below isolates component changes. [Version comparison](../results/montoya_final/analysis/version_comparison.csv)

The 600 confirmation trajectories used 50.0013 aggregate worker-hours. Median terminal return lag was 1.0 ms, 14 runs exceeded 100 ms and the maximum was 258 ms. No trajectory had a one-second overrun. The preceding 432-trajectory campaign recorded 53 overruns above one second and a maximum of almost 16 seconds. The isolated process materially reduced the measured tail. Operating-system scheduling and process cleanup still contribute measurable lag. [Raw timing records](../results/montoya_final/confirmation_raw.jsonl) · [Previous timing report](montoya_search.md)

## Optimizer changes

The fixed-order backend prepares the station graph once per instance. It caches minimum energy at customer departure, station entry and exit feasibility, station-to-station energy feasibility, and gap detour thresholds. A bounded cache reuses thresholds for repeated customer endpoint pairs. Each proposed fixed order still receives its own route-specific horizon and suffix resource bounds. The graph retains the original adjacency order and uses Froger's existing labeling algorithm through `frvcpy==0.1.1`. Independent physical simulation remains required. [Prepared graph code](../rf_nco/_legacy/prepared_frvc.py) · [Froger et al.](https://doi.org/10.1016/j.cor.2018.12.013) · [frvcpy](https://github.com/e-VRO/frvcpy)

The charging-gap relaxation now maintains its shortest path in a deque ordered by the cost of reaching each preceding gap. It also restricts the first charging station to stations reachable from the depot along the direct customer prefix. The last charging station must permit a feasible direct suffix. The endpoint detour queries use stations sorted by access time and prefix minima cached for the endpoint pair. The recurrence strengthens the original relaxation while preserving admissibility. [Bound implementation](../rf_nco/montoya_pricing.py) · [Derivation and related work](../paper/charging_access_optimization.md)

For larger cases, local search prioritizes pairs containing routes affected by the preceding edit and includes two-customer segment exchanges. Every third assembly call keeps the full route pool available. The other calls can reopen a geographically related block of complete incumbent routes and hold the outside routes fixed. Only existing columns wholly contained in the block enter its set-partitioning problem. The strategy remains a single iterated route search with global recombination. [Route search implementation](../rf_nco/montoya_search.py)

Fixed-order labeling checks the clock during label extension. The set-partitioning process has a bounded wait and can be terminated when HiGHS misses its local deadline. Each published checkpoint still requires a validated incumbent before its time cutoff. Process shutdown and cooperative return lag are measured separately from time to best. [Assembly worker](../rf_nco/montoya_assembly.py)

## Mathematical and physical verification

The frozen 405-order audit compares stock and prepared prices, the exhaustive quadratic gap recurrence, the deque recurrence, and the strengthened bound. The two pricing implementations match in all recorded statuses and feasible objectives. The deque produces the same relaxed path values as the quadratic implementation. The additional endpoint restriction strengthens 30 bounds and respects all available independently certified route costs. The rate gain depends on the problem size. On this workload the prepared kernel is slower at 10 and 20 customers, and its summed pricing time is lower by factors of 1.90 and 2.56 at 160 and 320 customers. The deque saves about 9% of the bound scan time overall. The median order has eight customers, and the endpoint restriction increases the total bound cost for this sample. [Held-order audit](../results/montoya_final/kernel_audit.jsonl)

The initial development pilot used four instances and two seeds at short time cutoffs. A second controlled experiment used one search worker, one representative development instance per size and each of four nested solver configurations. These experiments informed the freeze. The prior 432-trajectory version, including its unsuccessful variants and termination outliers, remains unchanged. [Development pilot](../results/montoya_final/development_pilot.jsonl) · [Single-worker trials](../results/montoya_final/single_worker.jsonl) · [Previous campaign](montoya_search.md)

The large-instance ablation completed 96 trajectories across 12 reserved instances with 80, 160 or 320 customers. Each comparison uses the same two seeds and a 60-second terminal budget. The prepared evaluator processed 28.1% more exact pricing calls than stock. Its mean objective saving was 0.199%, with an instance-bootstrap 95% interval of −0.291% to 0.756%. Endpoint strengthening then reduced the number of exact calls by 4.84%. Its mean saving was −0.193% with a 95% interval of −0.663% to 0.287%. Prioritizing edited routes and using regional recombination produced a mean saving of 0.230% over the preceding configuration, with a 95% interval of −0.101% to 0.576%. The mechanism evidence supports higher pricing throughput and a tighter bound. It leaves individual objective contributions unresolved at this sample size. [Ablation protocol](../configs/montoya_final_ablation.json) · [Raw trajectories](../results/montoya_final/large_ablation.jsonl)

## Literature references

The original Froger, Wang and Nafstad reference rows remain available. Kancharla and Ramadurai's Appendix C contributes best and mean ALNS values for all 120 native instances. Taverna's Appendix A.1 contributes native heuristic and MILP bounds for the 80 cases through size 80. The two additional sources agree on three stronger published uppers. This changes the 80-customer denominator on `tc1c80s12ct2` from 28.66 to 28.47 hours, on `tc1c80s8cf2` from 29.03 to 28.98 hours and on `tc1c80s8ct2` from 30.11 to 29.88 hours. The reviewed value for `tc1c80s12cf2` stays 28.58 hours. Both original and expanded reference gaps are reported. Better values are described as improvements over the reviewed published uppers. [Kancharla and Ramadurai](https://doi.org/10.1016/j.eswa.2020.113714) · [Native ALNS appendix](https://surendrark.github.io/assets/files/ESWA_surendra.pdf) · [Taverna thesis](https://tesidottorato.depositolegale.it/bitstream/20.500.14242/300931/1/Tesi_Francesco_Taverna_finale.pdf#page=103)

Each source's native objective is travel plus charging in hours. Only Nafstad's directly pinned closed records are used to count matches to published optima. This keeps the numerical convention of the first campaign. Costs are compared with each published solver separately. Published runtime budgets, machines and proof goals differ, so the result tables make no cross-machine speed claim. [Native ALNS rows](../data/source/montoya_kancharla_appendix.csv) · [Taverna appendix rows](../data/source/montoya_taverna_appendix.csv) · [Nafstad et al.](https://doi.org/10.1287/trsc.2024.0725)

## Discovery and the unmatched 40-customer case

The six prespecified longer runs reported validated solutions at 300 and 600 seconds. The two 160-customer and two 320-customer runs improved over their own 300-second checkpoints, and the two smaller runs plateaued. The extra time left `tc0c40s8cf4` at 28.246872 hours and the discovery seed for `tc1c80s12cf2` at 30.083575 hours. The previous 28.562305-hour witness for the 80-customer case remains in the portfolio of verified historical solutions. [Longer-run evidence](../results/montoya_final/discovery.jsonl) · [Previous independent validations](../results/montoya_search/analysis/reference_checks.csv)

For `tc0c40s8cf4`, a separate audit enumerated customer orders within each of the five best historical customer groups. It pruned a prefix only when a Held–Karp direct completion and linear charging lower bound excluded an improvement, then used the independent continuous engine on surviving complete orders. All five groups completed their proofs at the numerical tolerance. The best sum remains 28.246872 hours against the published 28.11. This certifies that the gap for that incumbent cannot be closed by reordering or repricing its existing groups. [Fixed-group audit](../results/montoya_final/fixed_partition_40.json)

A supplemental 150-second test reused exact coordinated reconstruction on that same case and kept the incumbent's order among retained customers. It examined 567 distinct removal sets of up to five customers and exhausted 553 of them without a better complete reconstruction. The result is limited to the tested groups and retained-order condition. [Coordinated reconstruction records](../results/montoya_final/coordinated_40.json)

## Recombination across independent runs

The registered portfolio pooled validated routes from all four checkpoints of the five confirmation seeds. It started from the best complete schedule and used a further 30 seconds per instance. It improved 34 of 61 starting solutions, including one of 20 instances at size 80, 17 of 20 at size 160 and 16 of 20 at size 320. The mean gaps after recombination were 0.32%, 2.31% and 2.06%, respectively. The 40-customer case retained the same incumbent. The stronger portfolio still missed the large-instance development targets. [Registered portfolio](../configs/montoya_portfolio.json) · [Instance-level results](../results/montoya_final/analysis/portfolio.csv)

No new run, including the portfolio and 600-second discovery runs, improved a reviewed published upper bound beyond its rounding interval. The historical schedule for `tc1c80s12cf2` was replayed through both physical simulators and remains at 28.562305 hours against the reviewed 28.58 hours. [Published-upper checks](../results/montoya_final/analysis/published_upper_checks.csv)

## Reproduction

The strict report validated 2,699 of 2,700 registered checkpoints across confirmation, ablation and discovery, with one missing one-second incumbent. It also validated all 61 portfolio schedules. Independent replay reproduced all 12 derived artifacts byte for byte. All 34 repository tests passed. The manifest pins the frozen solver, experiment inputs and SHA-256 hashes for the released artifacts. [Experiment manifest](../results/montoya_final/manifest.json) · [Validation counts](../results/montoya_final/analysis/validation.json)

Use Python 3.12 with the `optimization` extra. Install `matplotlib==3.9.2` for the figures. Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to `1`. Independent workers write separate validated trajectories. Timed experiments can produce different search trajectories on other machines.

```powershell
py -3.12 -m experiments.montoya_kernel_final --source results/montoya_search/pricing_audit.jsonl --output replay/kernel.jsonl
py -3.12 -m experiments.montoya_final confirmation --output replay/confirmation.jsonl --workers 20
py -3.12 -m experiments.montoya_final ablation --output replay/ablation.jsonl --workers 3
py -3.12 -m experiments.montoya_final discovery --output replay/discovery.jsonl --workers 3
py -3.12 -m experiments.montoya_portfolio --confirmation replay/confirmation.jsonl --output replay/portfolio.jsonl --workers 16
py -3.12 -m experiments.montoya_final_report --confirmation replay/confirmation.jsonl --ablation replay/ablation.jsonl --discovery replay/discovery.jsonl --portfolio replay/portfolio.jsonl --output replay/analysis
```
