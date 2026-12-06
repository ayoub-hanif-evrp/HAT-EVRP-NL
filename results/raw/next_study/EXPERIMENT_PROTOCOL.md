# Decoder bake-off protocol

Status: executed on 25 October 2026 for one saved checkpoint. This is not a five-seed training study.

- Parent commit of the correctness edits: `e3e130fd9c4faa2aef214c302e91a4bc131a8656`.
- Checkpoint: `results/raw/bc_rl_full_v1/runs/H2_seed42/bc_best.pt`. No training.
- Instances: synthetic generator v2, n=10, seeds 50100000–50100019. These seeds were named before the run. They are not the earlier guided-decoder band 41100000 and not the official Montoya files.
- Budget: 400 charging-solver executions per neural or classical method. Route-pool rows add no solver calls; their generation cost is the sum of the methods whose routes they consume.
- Primary endpoint: penalized full duration, 100 h for an infeasible n=10 route. Feasibility is reported separately.
- Every feasible route was checked with `check_solution`.
- Stopping rule: this one development set, one checkpoint. No second configuration was launched after seeing the table.
