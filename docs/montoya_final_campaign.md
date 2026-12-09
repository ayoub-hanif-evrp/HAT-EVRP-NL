# Final Montoya optimization campaign

This campaign extends `eb4f088` through the frozen solver `00a1a4f`. It retains the same native Montoya objective, nonlinear fixed-order labeling and route-based search. Development used the existing 24 development instances. The other 96 were reserved for confirmation. No published objective or route is provided to the optimizer. [Frozen protocol](../configs/montoya_final.json) · [Large-instance ablation](../configs/montoya_final_ablation.json)

## Optimizer changes

The fixed-order backend prepares the station graph once per instance. It caches minimum energy at customer departure, station entry and exit feasibility, station-to-station energy feasibility, and gap detour thresholds. A bounded cache reuses thresholds for repeated customer endpoint pairs. Each proposed fixed order still receives its own route-specific horizon and suffix resource bounds. The graph retains the original adjacency order and uses Froger's existing labeling algorithm through `frvcpy==0.1.1`. Independent physical simulation remains required. [Prepared graph code](../rf_nco/_legacy/prepared_frvc.py) · [Froger et al.](https://doi.org/10.1016/j.cor.2018.12.013) · [frvcpy](https://github.com/e-VRO/frvcpy)

The charging-gap relaxation now maintains its shortest path in a deque ordered by the cost of reaching each preceding gap. It also restricts the first charging station to stations reachable from the depot along the direct customer prefix. The last charging station must permit a feasible direct suffix. The endpoint detour queries use stations sorted by access time and prefix minima cached for the endpoint pair. The recurrence strengthens the original relaxation while preserving admissibility. [Bound implementation](../rf_nco/montoya_pricing.py) · [Derivation and related work](../paper/charging_access_optimization.md)

For larger cases, local search prioritizes pairs containing routes affected by the preceding edit and includes two-customer segment exchanges. Every third assembly call keeps the full route pool available. The other calls can reopen a geographically related block of complete incumbent routes and hold the outside routes fixed. Only existing columns wholly contained in the block enter its set-partitioning problem. The strategy remains a single iterated route search with global recombination. [Route search implementation](../rf_nco/montoya_search.py)

Fixed-order labeling checks the clock during label extension. The set-partitioning process has a bounded wait and can be terminated when HiGHS misses its local deadline. Each published checkpoint still requires a validated incumbent before its time cutoff. Process shutdown and cooperative return lag are measured separately from time to best. [Assembly worker](../rf_nco/montoya_assembly.py)

## Mathematical and physical verification

The frozen 405-order audit compares stock and prepared prices, the exhaustive quadratic gap recurrence, the deque recurrence, and the strengthened bound. The two pricing implementations match in all recorded statuses and feasible objectives. The deque produces the same relaxed path values as the quadratic implementation. The additional endpoint restriction strengthens 30 bounds and respects all available independently certified route costs. The rate gain depends on the problem size. On this workload the prepared kernel is slower at 10 and 20 customers, and its summed pricing time is lower by factors of 1.90 and 2.56 at 160 and 320 customers. The deque saves about 9% of the bound scan time overall. The median order has eight customers, and the endpoint restriction increases the total bound cost for this sample. [Held-order audit](../results/montoya_final/kernel_audit.jsonl)

The initial development pilot used four instances and two seeds at short time cutoffs. A second controlled experiment used one search worker, one representative development instance per size and each of four nested solver configurations. These experiments informed the freeze. The prior 432-trajectory version, including its unsuccessful variants and termination outliers, remains unchanged. [Development pilot](../results/montoya_final/development_pilot.jsonl) · [Single-worker trials](../results/montoya_final/single_worker.jsonl) · [Previous campaign](montoya_search.md)

## Literature references

The original Froger, Wang and Nafstad reference rows remain available. Kancharla and Ramadurai's Appendix C contributes best and mean ALNS values for all 120 native instances. Taverna's Appendix A.1 contributes native heuristic and MILP bounds for the 80 cases through size 80. The two additional sources agree on three stronger published uppers. This changes the 80-customer denominator on `tc1c80s12ct2` from 28.66 to 28.47 hours, on `tc1c80s8cf2` from 29.03 to 28.98 hours and on `tc1c80s8ct2` from 30.11 to 29.88 hours. The reviewed value for `tc1c80s12cf2` stays 28.58 hours. Both original and expanded reference gaps are reported. Better values are described as improvements over the reviewed published uppers. [Kancharla and Ramadurai](https://doi.org/10.1016/j.eswa.2020.113714) · [Native ALNS appendix](https://surendrark.github.io/assets/files/ESWA_surendra.pdf) · [Taverna thesis](https://tesidottorato.depositolegale.it/bitstream/20.500.14242/300931/1/Tesi_Francesco_Taverna_finale.pdf#page=103)

Each source's native objective is travel plus charging in hours. Only Nafstad's directly pinned closed records are used to count matches to published optima. This keeps the numerical convention of the first campaign. Costs are compared with each published solver separately. Published runtime budgets, machines and proof goals differ, so the result tables make no cross-machine speed claim. [Native ALNS rows](../data/source/montoya_kancharla_appendix.csv) · [Taverna appendix rows](../data/source/montoya_taverna_appendix.csv) · [Nafstad et al.](https://doi.org/10.1287/trsc.2024.0725)

## Reproduction

Use Python 3.12 with the `optimization` extra. Install `matplotlib==3.9.2` for the figures. Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to `1`. Independent workers write separate validated trajectories. Timed experiments can produce different search trajectories on other machines.

```powershell
py -3.12 -m experiments.montoya_kernel_final --source results/montoya_search/pricing_audit.jsonl --output replay/kernel.jsonl
py -3.12 -m experiments.montoya_final confirmation --output replay/confirmation.jsonl --workers 20
py -3.12 -m experiments.montoya_final ablation --output replay/ablation.jsonl --workers 3
py -3.12 -m experiments.montoya_final discovery --output replay/discovery.jsonl --workers 3
py -3.12 -m experiments.montoya_final_report --confirmation replay/confirmation.jsonl --ablation replay/ablation.jsonl --discovery replay/discovery.jsonl --output replay/analysis
```
