# Next research baseline

Commit `e3e130fd9c4faa2aef214c302e91a4bc131a8656` is the parent of the correctness edits in this working tree. Those edits do not change the historical numbers below.

Environment used to inspect the repository: Python 3.12.10, torch 2.14.0+cpu, numpy 2.5.3, scipy 1.18.1, pandas 3.0.6, matplotlib 3.11.2, frvcpy 0.1.1, Windows 11. The locked sample file `results/raw/bc_rl_full_v1/eval_stochastic/official_samples.csv` has SHA-256 `05389d2aa990f8621c23439985babce9be96b220c16d6efad193d35f0f4827e9`. The H2 seed-42 behavior-cloning checkpoint `results/raw/bc_rl_full_v1/runs/H2_seed42/bc_best.pt` has SHA-256 prefix `b87dadfe54aac914`.

These protocols are different experiments. They are not one ranking.

## Cycle-3 n=10, fair local search

Source: `results/raw/cycle3/FINAL_n10_fairls.csv` and `results/tables/table03_main_models.md`. Sixty instance rows, construction plus one fair local-search budget. Full duration.

| Model | Mean full duration | Feasible | Mean oracle executions |
| --- | ---: | ---: | ---: |
| H2 History Transformer | 19.813 h | 60/60 | 747 |
| H4 History Transformer + DeepSets | 19.886 h | 60/60 | 753 |

## Recovered n=40 hybrid

Source: `results/README.md`. Single-seed recovered hybrid insertion, not the five-seed construction study.

| Model | Mean full duration |
| --- | ---: |
| H2 | 56.806 h |
| H4 | 56.370 h |

## Five-seed official construction, greedy

Source: `results/tables/final/official_greedy_summary.csv`, aggregated from the locked sample file. One greedy decode, no local search. Means are over seeds 42–46. Feasibility is 1.0. H2 n=10 behavior-cloning greedy is 22.379 h and REINFORCE greedy is 22.288 h. That 0.091 h difference is the returned-route comparison, not the sampled-mean comparison.

## Guided decoder on synthetic development instances

Source: `docs/FINAL_ALGORITHMIC_SUPERIORITY_STUDY.md` and `results/tables/final/guided_decoder_paired.csv`. Seeds 41100000–41100039, 29 of 40 physically coverable. Wide limited discrepancy on the H2 behavior-cloning checkpoint is 1.161 h below behavior-cloning greedy on that coverable subset, about 5.08%, using about 179 charging-solver executions against about 55 for greedy. REINFORCE under the same decoder is not shorter than behavior cloning. This is not an official Montoya result.

## What was not regenerated

The full official evaluation and the guided-decoder development set were not rerun for this note. The files above are the record. A one-checkpoint load of `H2_seed42/bc_best.pt` succeeds with weight-only unpickling. A new claim would require a fresh run whose greedy duration on the same official rows matches 22.379 h before any new decoder is compared with it.
