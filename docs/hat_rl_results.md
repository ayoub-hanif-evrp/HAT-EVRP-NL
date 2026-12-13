# HAT-RL final research results

Frozen classical control `e2d969d`. Shared analytical control `B2`.

## Training

| Arm | Fit seed | Episodes | Decisions | Environment hours | Development hours |
|---|---:|---:|---:|---:|---:|
| R | 1837 | 1509 | 6582 | 6.81 | 0.30 |
| R | 6173 | 1467 | 6476 | 6.80 | 0.30 |
| R | 11497 | 1475 | 6484 | 6.81 | 0.30 |
| G | 1837 | 1508 | 6563 | 6.80 | 0.30 |
| G | 6173 | 1468 | 6500 | 6.81 | 0.30 |
| G | 11497 | 1475 | 6481 | 6.81 | 0.30 |
| M | 1837 | 1508 | 6544 | 6.80 | 0.30 |
| M | 6173 | 1468 | 6485 | 6.81 | 0.30 |
| M | 11497 | 1475 | 6487 | 6.81 | 0.30 |

## Native results

1260 trajectories. 4750 of 4752 checkpoints returned independently validated covers. The raw journal contains 0 execution errors.

Primary cutoff is 300 seconds. Native contrasts use the reserved large cases.

| R compared with | Paired covers | Instances | Mean saving (%) | 95% interval (%) | Holm p |
|---|---:|---:|---:|---:|---:|
| B0 | 144/144 | 48 | -0.277 | -0.439 to -0.105 | 1.0000 |
| B2 | 144/144 | 48 | -0.040 | -0.156 to 0.078 | 1.0000 |
| G | 144/144 | 48 | 0.046 | -0.094 to 0.192 | 1.0000 |
| M | 144/144 | 48 | 0.032 | -0.144 to 0.236 | 1.0000 |

| Customers | Arm | Feasible | Mean published gap (%) | Best-of-seeds gap (%) |
|---:|---|---:|---:|---:|
| 10 | B0 | 12/12 | -0.019 | -0.019 |
| 20 | B0 | 12/12 | -0.007 | -0.007 |
| 40 | B0 | 12/12 | -0.004 | -0.004 |
| 80 | B0 | 60/60 | 0.970 | 0.574 |
| 160 | B0 | 60/60 | 2.754 | 2.256 |
| 320 | B0 | 60/60 | 2.659 | 2.222 |
| 80 | B2 | 60/60 | 1.019 | 0.506 |
| 160 | B2 | 60/60 | 3.148 | 2.697 |
| 320 | B2 | 60/60 | 3.053 | 2.569 |
| 80 | G | 60/60 | 1.333 | 0.800 |
| 160 | G | 60/60 | 3.069 | 2.650 |
| 320 | G | 60/60 | 3.015 | 2.569 |
| 80 | M | 60/60 | 1.292 | 0.418 |
| 160 | M | 60/60 | 3.023 | 2.544 |
| 320 | M | 60/60 | 3.139 | 2.628 |
| 10 | R | 12/12 | -0.019 | -0.019 |
| 20 | R | 12/12 | -0.007 | -0.007 |
| 40 | R | 12/12 | 0.120 | -0.004 |
| 80 | R | 60/60 | 0.989 | 0.393 |
| 160 | R | 60/60 | 3.165 | 2.703 |
| 320 | R | 60/60 | 3.263 | 2.738 |

The best-of-seeds column uses the combined budgets of the independent trajectories. The 300-second small rows cover the registered subset.

## Fresh results

2160 trajectories. 4320 of 4320 checkpoints returned independently validated covers. The raw journal contains 0 execution errors.

Primary cutoff is 60 seconds. Fresh contrasts use all 180 independent generated cases.

| R compared with | Paired covers | Instances | Mean saving (%) | 95% interval (%) | Holm p |
|---|---:|---:|---:|---:|---:|
| B2 | 540/540 | 180 | -0.029 | -0.132 to 0.075 | 0.7022 |
| G | 540/540 | 180 | 0.074 | -0.036 to 0.185 | 0.3354 |
| M | 540/540 | 180 | 0.023 | -0.073 to 0.122 | 0.6499 |

## Serial timing sensitivity

Twelve reserved large cases were replayed with one worker, one seed and a 60-second cutoff. The paired parallel observations are the 60-second checkpoints on the same instances and seeds.

| Arm | Common cases | Serial objective saving (%) | Serial median exact requests | Parallel median exact requests |
|---|---:|---:|---:|---:|
| B0 | 12 | 0.273 | 14771.0 | 8597.0 |
| B2 | 12 | -0.107 | 24074.5 | 11873.0 |
| G | 12 | 1.288 | 20178.0 | 11575.0 |
| M | 12 | 1.045 | 24043.0 | 11685.0 |
| R | 12 | 0.427 | 19116.0 | 12437.5 |

## Interpretation

The reserved Montoya evidence leaves a practical improvement over the shared and frozen classical controls unestablished.
Resource-descriptor superiority has adjusted statistical support on 0 of the two primary populations.
Full-return superiority over myopic PPO has adjusted statistical support on 0 of the two primary populations.
The exact size of these effects and coverage on common pairs are reported above. The physical simulation certifies returned schedules, and the literature-gap denominator is a reviewed upper bound.

## Reproduction material

[Raw native trajectories](../results/hat_rl/native.jsonl) · [Raw fresh trajectories](../results/hat_rl/fresh.jsonl) · [Serial timing](../results/hat_rl/serial-timing.jsonl) · [Frozen model manifest](../results/hat_rl/frozen.json) · [Archive recovery](../results/hat_rl/cleanup_receipt.json)
