# Stage 2 report

The exact open resource engine and its independent checks are implemented. The diagnostic protocol and executable were frozen at `5bda7cef018b18a21bbbf5802295d52438fc7a1e`, before reserved runs. No policy training or locked confirmation outcomes were accessed in this stage. [Frozen diagnostic settings](../configs/v3/stage2_diagnostic.json)

## Correctness and reproducibility

The at-least-SOC representation retains exact piecewise-linear time functions and reconstructs actual station visits and charge amounts. The proofs cover travel, min-plus charging, dominance, safe metric closure, horizon pruning, station-loop termination and independent continuous reference optimization. Closed-route feasibility, strong point controls and the frontier rule all use the same open charging evaluator in the diagnostic. The committed-witness check is a separate mechanism measurement. [Proofs and numerical scope](frontier_math.md)

| Check | Measured result |
|---|---|
| Independent exact rational open checks | 240 cases and 4,511 queried thresholds. There were 4,510 direct agreements and one explained SOC-boundary roundoff, within the prespecified energy tolerance. All queried attainable states were validated. [First audit](../results/v3/stage2/open_attempt_01/summary.json) · [Recheck](../results/v3/stage2/open_attempt_02/summary.json) |
| Independent closed comparisons | 1,005 orders. 824 finite route durations matched the legacy reference within `1.78e-15 h`. Independent lower bounds certified 126 infeasibilities and independent charging enumeration certified 55. Initial results retained 118 unresolved rows, including timeouts and cases without an independent certificate. [Initial results](../results/v3/stage2/closed_attempt_01/summary.json) · [Full recheck](../results/v3/stage2/closed_attempt_02/summary.json) |
| Tiny global optimality | 36 complete subset-DP optima across n=3–8, six per size. Ten optimal solutions required charging and 22 used a single vehicle. All objective components were independently checked after reconstruction. [Optima](../results/v3/stage2/tiny/optima.jsonl) |
| Adversarial fixtures | One nonconvex cumulative time-envelope union with a gap and isolated point, a legal charge-dependent continuation, a separate case with a direct closure-optimal state that misses prior charging needed by the best continuation, and a complete no-charge control. [Tests](../tests/test_frontier.py) |
| Windows verification | The installed wheel, package import outside the source tree, complete unit suite and the installed continuous-engine smoke passed. [Test log](../results/v3/stage2/windows_verification.log) |

## Engineering

The independent development profiler evaluated 2,740 matched customer trials on 18 development instances. Across sizes, median and p95 open-plus-close trial times were 0.550 ms and 14.690 ms. At n=80 the three-candidate complete construction took 1.496 s median and 3.283 s p95, excluding the separately timed legacy calls. A high-exposure n=80 memory trace peaked at 444,737 bytes of Python allocations and the trial study observed at most 22 pieces. These memory figures apply to the observed construction, and do not certify a worst-case segment bound. Across the 1,576 n=80 candidate trials, the engine took 9.067 s total for validated append and close, and the old closure-only calls took 0.161 s. Both arrays refer to the same proposals. This overhead is the cost of preserving alternative open states and checking their witnesses. The theoretical worst case remains exponential. [Profile and raw candidate trials](../results/v3/stage2/profile/summary.json)
