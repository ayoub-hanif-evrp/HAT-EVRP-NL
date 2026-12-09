# Retired neural research

This archive holds the V4 and BRF-NI neural policies, training scripts, frozen inference weights, learning-specific configurations and superseded agent specifications. The original training, validation and failure records remain in `results/v4`, `results/brf_ni` and `results/coordinated_repair`. Archived scripts retain original imports and are runnable together in the complete original repository tree.

```powershell
git worktree add --detach historical-rf-nco 19f428c009a21abae44ac1882c20d1ba6ec6a3c9
```

Use that checkout for the documented historical commands and the original pinned Python dependencies. The files were moved with their bytes preserved. The in-repository inference archives contain nine selected V4 checkpoints and nine selected BRF-NI checkpoints. Training-state archives already retained locally in `.rf-nco-scratch/v4-training-checkpoints.zip` and `.rf-nco-scratch/brf-ni-training-checkpoints.zip` were left in place.

The checkpoint catalog groups 81 archived members into 56 distinct byte payloads. The duplicate members preserve the historical names for warm-start and continuation runs. The catalog records their exact locations and archive fingerprints. [Checkpoint catalog](checkpoint_catalog.json)

The final frozen reconstruction campaign gives the basis for retiring frontier-aware attention. The mathematical charging engine, bidirectional evaluator and independent simulator continue in the active solver. [Frozen reconstruction report](../../docs/coordinated_repair_report.md) · [Original reproducible revision](https://github.com/ayoub-hanif-evrp/HAT-EVRP-NL/tree/19f428c009a21abae44ac1882c20d1ba6ec6a3c9)
