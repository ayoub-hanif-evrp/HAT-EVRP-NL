# Retired neural research

This archive holds retired V3, V4 and BRF-NI scripts, configurations, research reports, neural policies, frozen inference weights and agent specifications. The original training, validation and failure records remain in `results/v3`, `results/v4`, `results/brf_ni` and `results/coordinated_repair`. Archived scripts retain their original imports. The V4 and BRF-NI helpers imported by the coordinated-reassignment audits remain under `experiments/` with their runtime configurations.

- V3 progress, decision records and closeout. [Progress ledger](docs/PROGRESS.md) · [Decision log](docs/DECISIONS.md) · [Reproduction](paper/reproducibility.md)
- V4 development and research recovery. [Progress ledger](docs/v4_progress.md) · [Manuscript](paper/v4_development_report.md) · [Recovery index](docs/v4_archive.md)
- BRF-NI development and the frozen confirmation decision. [Progress ledger](docs/brf_ni_progress.md) · [Manuscript](paper/brf_ni_development_report.md)

For the V4 and BRF-NI runners, check out the complete historical tree before using the commands in the archived reports.

```powershell
git worktree add --detach historical-rf-nco 19f428c009a21abae44ac1882c20d1ba6ec6a3c9
```

The in-repository inference archives contain nine selected V4 checkpoints and nine selected BRF-NI checkpoints. Training-state archives are local to the research workspace at `.rf-nco-scratch/v4-training-checkpoints.zip` and `.rf-nco-scratch/brf-ni-training-checkpoints.zip`.

The historical Windows checker downloads and pinned wheel cache are stored locally in `.rf-nco-scratch/stage1-reproduction-dependencies/`.

The checkpoint catalog groups 81 archived members into 56 distinct byte payloads. The duplicate members preserve the historical names for warm-start and continuation runs. The catalog records their exact locations and archive fingerprints. [Checkpoint catalog](checkpoint_catalog.json)

The final frozen reconstruction campaign gives the basis for retiring frontier-aware attention. The mathematical charging engine, bidirectional evaluator and independent simulator continue in the active solver. [Frozen reconstruction report](../../docs/coordinated_repair_report.md) · [Original reproducible revision](https://github.com/ayoub-hanif-evrp/HAT-EVRP-NL/tree/19f428c009a21abae44ac1882c20d1ba6ec6a3c9)
