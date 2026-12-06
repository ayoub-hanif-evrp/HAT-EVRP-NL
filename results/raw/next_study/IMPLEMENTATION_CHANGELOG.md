# Implementation changelog for the decoder study

- `train.py`: `decode` copies caller route state. Each call reports `decode_solver_executions`, `decode_runtime_s`, `search_runtime_s`, and `total_runtime_s` in addition to the oracle lifetime counters. Checkpoints load with `weights_only=True` and `TorchVersion` allowlisted.
- `bc_rl.py` uses that loader.
- `.github/workflows/ci-fast.yml` uses Python 3.12 and pinned packages. Remote GitHub Actions has not been rerun.
- `solver.py`: `randomized_greedy` accepts `max_oracle_calls`. The default remains uncapped. Local search receives only the calls left under that cap.
- `search/neural_guided.py`: limited discrepancy over rank-2 route and customer actions, with the greedy route kept as incumbent.
- `search/beam_decoder.py`: width-limited beam of decision prefixes, completed by greedy decoding, stopped at the solver budget.
- `search/route_pool.py`: SciPy MILP set partitioning of verified routes. An incumbent cover is kept when the solver does not improve it.
- `tests/test_decoder_accounting.py`: ownership, shared-oracle deltas, checker cases, and a six-customer pool cover.

No historical result file was overwritten. The new rows are `results/raw/next_study/bakeoff.csv`.
