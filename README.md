# Nonlinear electric vehicle routing with learned route-group selection

This project optimizes the original 120 Montoya E-VRP-NL instances with continuous partial charging. The solver combines multistart route construction, iterated local search, cached fixed-order charging evaluation and set-partitioning recombination. It reports travel plus charging hours and includes service in the route horizon. Every returned schedule passes the independent simulator.

The HAT-RL study tests a PPO policy that selects complete route groups for reconstruction with that same native physics. The published classical campaign and the matched RL experiment record are identified in the research reports below.

## Run the solver

Use Python 3.12. The optimization extra includes the set-partitioning solver.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install '.[optimization]'
.\.venv\Scripts\rf-nco.exe solve-montoya dataset/montoya-et-al-2017/tc0c40s5cf0.xml --seconds 60 --seed 271828
.\.venv\Scripts\python.exe -m unittest discover -s tests -q
```

## Research evidence

- [HAT-RL V3 fragment reconstruction, mature-state PPO training and physical development comparisons](docs/hat_rl_v3_fragments.md)
- [HAT-RL V2 bridge, ejection chains and controlled fixture learning](docs/hat_rl_v2_report.md)
- [Final five-seed campaign](docs/montoya_final_campaign.md), [benchmark tables and schedules](results/montoya_final/analysis), [experiment manifest](results/montoya_final/manifest.json) and [methods manuscript](paper/charging_access_optimization.md)
- [Method, benchmark protocol and reproduction](docs/montoya_search.md)
- [Frozen 120-instance registry and published references](results/montoya_search/registry.jsonl)
- [Benchmark tables](results/montoya_search/analysis/by_size.csv), [convergence curves](results/montoya_search/analysis/convergence.pdf), [validated schedules](results/montoya_search/analysis/best_solutions.jsonl) and [experiment manifest](results/montoya_search/manifest.json)
- [Independent simulator](rf_nco/validate.py) and [continuous charging engine](rf_nco/frontier.py)
- [HAT-RL campaign and reproduction](docs/hat_rl_report.md), [final confirmation results](docs/hat_rl_results.md), [manuscript draft](paper/hat_rl_research.md) and [verified historical recovery receipt](results/hat_rl/cleanup_receipt.json)
