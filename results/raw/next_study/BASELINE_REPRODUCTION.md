# Baseline reproduction

The historical figures were not recomputed. They are copied from the existing tables and listed with their protocols in `docs/NEXT_RESEARCH_BASELINE.md`.

| Protocol | Figure | Source |
| --- | ---: | --- |
| Cycle-3 n=10 fair local search, H2 | 19.813 h | `results/raw/cycle3/FINAL_n10_fairls.csv` |
| Cycle-3 n=10 fair local search, H4 | 19.886 h | same file |
| Recovered n=40 hybrid, H2 | 56.806 h | `results/README.md` |
| Recovered n=40 hybrid, H4 | 56.370 h | `results/README.md` |
| Official n=10 greedy construction, H2 behavior cloning, five seeds | 22.379 h | `results/tables/final/official_greedy_summary.csv` |

The new bake-off uses one of those H2 behavior-cloning checkpoints on a different synthetic set. Its coverable greedy mean is 22.000 h. That is not a reproduction of the official 22.379 h, and it is not a discrepancy to explain: the instances are different.
