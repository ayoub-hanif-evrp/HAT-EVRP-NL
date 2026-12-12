# Equal-budget competitive development study

## Design and search

The study registered 90 fresh development cases. The generator certified 88, including 40 from the primary tight-window, tight-fleet, high-energy stratum. All matched solvers had 1.25 seconds for 20 customers or 2.75 seconds for 50 customers. Each case used a deterministic shuffled method order. The six families were the frozen V4 DC-RF decoder, exact classical regret construction, the stronger exact insertion-plus-local-search baseline, and the three learned insertion views. The two classical solvers ran once per instance. Neural runs used three fixed fits. Each experiment stored a row for every witnessed case, method and fitted seed.

All insertion models ran a single greedy decode and the same bounded policy-guided search. Search begins with that decode, then explores re-rankings of the same network's top placements using a fixed perturbation. After a complete cover, it can remove a geographically localized fraction of customers and reconstruct with the same insertion policy. Each accepted completion is independently checked. The solver retains the best validated objective across starts and reconstructions. The classical comparator ran up to nine starts and 320 exact-evaluation local moves within the common wall limit.

In the initial experiment, 53 of 54 primary BRF-NI failures reached the eight-start cap. The median failure used 36.7% of the available wall time. A single budget sensitivity raised the cap to 32 for all learned insertion arms, repeated the entire matched matrix, and held wall limits, placements, checkpoints, reconstruction and confirmation thresholds fixed. [Initial protocol](../configs/brf_ni_stage4.json) · [Cap audit protocol](../configs/brf_ni_stage4_cap_audit.json)

## Primary results

| Method | Eight-start study | Higher-cap study | Median seconds, higher-cap study |
|---|---:|---:|---:|
| V4 append-only DC-RF | 43/120 | 39/120 | 0.844 |
| BRF-NI greedy | 33/120 | 33/120 | 0.153 |
| Scalar insertion with search | 61/120 | 81/120 | 2.055 |
| Forward-only insertion with search | 57/120 | 84/120 | 2.750 |
| BRF-NI with search | 66/120 | 80/120 | 2.750 |
| Classical regret insertion | 24/40 | 24/40 | 0.169 |
| Classical insertion plus local search | 36/40 | 36/40 | 0.210 |

The higher-cap bidirectional search improved on frozen V4 by 34.17 percentage points (95% instance-cluster interval 22.50 to 46.67). Its common-cover objective was 5.14% lower (3.14% to 7.13% lower, 18 common instances). The objective was 6.57% higher than classical search (4.64% to 8.50% higher, 31 common instances), with 23.33 points lower coverage (10.83 to 35.83 points lower). Across the full 88-case set, the corresponding gap to the classical objective was 9.39%. The classical solver also reached a much lower median solve time. The gain over V4 is a solver comparison spanning different construction and training, so it does not identify the effect of backward resources.

Against scalar and forward-only insertion at the higher cap, the bidirectional objective was 0.28% and 0.65% higher on common primary covers. The confidence intervals include zero (−0.55% to 1.03%, and −0.36% to 1.71%). Coverage dropped by 0.83 and 3.33 points. Reconstruction found 82 improving BRF-NI updates in 316 primary attempts, including potentially multiple improvements per case–seed trial. This helps explain the overall improvement from rerunning the policy, while the paired controls show that the improvement does not require backward resource observations.

The 4,048 rows include 2,624 independently validated complete solutions across the two matrices. The instance-cluster bootstrap used 10,000 draws and kept the repeated fits together. The gate failed on coverage, classical objective and both matched resource comparisons. The experiment supports a development result about insertion and bounded search. Locked V4 and later confirmation, external benchmarks, unseen curves and larger cases remain unevaluated. [Initial results](../../../results/brf_ni/stage4/analysis/summary.json) · [Higher-cap results](../../../results/brf_ni/stage4_cap_audit/analysis/summary.json) · [Primary figure](../../../results/brf_ni/stage4_cap_audit/primary_comparison.pdf)

## Separate corridor exposure calibration

We retained the V4 datasets and varied layout in a separate matched calibration. The corridor layouts lengthen the customer geography and concentrate half of the charging sites along the main axis. Battery capacities, speed, consumption, station technologies, payload limits, shift horizons and the distribution of window slack were held fixed. Windows were constructed around feasible capped certificates in each paired geography. These are modeled corridors. None were used to select a trained solver or score locked instances.

Among 36 paired registrations, 28 base layouts and 23 corridor layouts had generating witnesses. The same teacher completed 25 base and 20 corridor layouts, with 20 common covers. Within those cover pairs, mean route travel increased from 22.49 to 25.04 hours across the fleet. The objective share paid for charging rose from 1.33% to 1.90%. Charging-required direct-order conflicts rose from 23 to 40, and charged routes rose from 23 to 40. Cases without callable witnesses remain recorded. The variant strengthens the charging mechanism but still spends a modest share of elapsed cost on charging. [Exposure protocol](../configs/brf_ni_exposure.json) · [Raw paired calibration](../../../results/brf_ni/stage4/corridor_exposure/pairs.jsonl)

The Nafstad et al. electronic companion contains benchmark results and case names. We could not verify a raw release of the nonlinear instances. Their native distance objective and station-arc conventions differ from this project's elapsed-time, limited-fleet model. No published numbers were used as matched objective references. The reproducible V4 Goeke projections stay locked. [Nafstad et al.](https://doi.org/10.1287/trsc.2024.0725) · [Electronic companion](https://publications.polymtl.ca/64567/)

## Reproduction and preservation

The following command independently checks the higher-cap raw plans and rebuilds its paired statistics. Use a writeable destination that does not already exist.

```powershell
py -3.12 -m experiments.brf_ni_competition_report --root results/brf_ni/stage4_cap_audit --registry results/brf_ni/stage4/registry/instances.jsonl --output reproduced-brf-ni
```

The experiment bundles nine selected, checksum-verified inference checkpoints. The optimizer checkpoints and complete prepared feature matrices are available in separate local archives listed in the recovery receipt. Duplicated working copies and feature caches were removed after byte verification. The frozen V4 revision, raw journals, inference bundle and comparator code remain available. This preserves both negative studies and supports paired re-execution without using confirmation data. [Archive receipt](../../../results/brf_ni/archive_receipt.json) · [Inference manifest](../../../results/brf_ni/stage3/weights_manifest.json)
