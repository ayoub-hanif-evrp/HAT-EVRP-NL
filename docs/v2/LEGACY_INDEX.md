# V1 evidence and recovery

The local tag `hat-evrp-nl-v1-frozen-e3e130f` resolves to `e3e130fd9c4faa2aef214c302e91a4bc131a8656`. The tag, `main`, and `bc-rl-v1` were bundled before v2 edits. Git verified the bundle and a fresh checkout from the bundle recovered that revision.

| Evidence | Paths under the v1 tag |
|---|---|
| Official Montoya data | `dataset/montoya-et-al-2017/`. Stage 1 verified every XML byte against the recovered checkout. |
| Locked BC/RL evidence | `results/raw/bc_rl_full_v1/`, including the evaluation corpus in `eval_stochastic/official_samples.csv`, frozen protocol, experiment manifest, logs and run checkpoints. The 12,000 data rows hash to `05389d2aa990f8621c23439985babce9be96b220c16d6efad193d35f0f4827e9`. |
| Original checkpoints and training records | `checkpoints/`, `results/raw/training_logs/`, `results/raw/reward_learning/`, and checkpoint-bearing `results/raw/bc_rl_*/runs/`. |
| Nonlinear charging sensitivity | `results/raw/nonlinear_charging/`, `results/raw/nonlinear_charging_reanalysis/`, `results/dimacs_xml/`, `docs/NONLINEAR_FEATURE_ABLATION.md`, and `scripts/experiments/run_nonlinear_charging_study.py`. |
| Prior exact search and reference objectives | `results/raw/cycle3/`, `results/raw/classical_matched_v1/`, `results/raw/regression_recovery/`, `results/raw/cost_aware/`, `results/raw/insertion_repair/`, `results/raw/neural_repair/`, and `results/literature_bks_froger2021.csv`. The legacy report identifies the latter as Froger et al. (2022), Table 13. |
| Later negative studies and split lineage | `results/raw/algorithmic_superiority_v1/`, `results/raw/reinforce_diagnosis_v1/`, `results/raw/inference_audit_v1/`, and `results/raw/shift_holdout_v1/`. See `docs/REINFORCE_ROOT_CAUSE_AND_FIX.md`, `docs/FINAL_ALGORITHMIC_SUPERIORITY_STUDY.md`, `docs/FINAL_STATISTICAL_ROBUSTNESS.md`, `docs/REMAINING_LIMITATIONS.md`, and `results/SCIENTIFIC_RESULTS_AUDIT.md`. |
| Frozen KL v1 pilot | `results/raw/bc_rl_kl_v1/`, including all checkpoints, logs and protocols. The current driver explicitly targets `bc_rl_kl_v2`. |
| Original manuscript and figures | `paper_draft.md`, `docs/FIGURE_CATALOG.md`, `results/figures/`, `results/final/`, `results/tables/final/`, and `scripts/reporting/`. |

The active draft at the repository root now records v2 development. The archived v1 draft remains at its original path under the frozen v1 tag. An exact text fixture for the historical manuscript checks is in [the tests](../../tests/fixtures/v1_paper.md). Historical results and figure builders stay available for the legacy smoke and reproducibility tests.

The persistent external archive is under `$env:LOCALAPPDATA/HAT-EVRP-NL/research-archives/e3e130f` on the execution host. Both destination files matched the previously verified archive hashes. The full per-file hashes and recovery paths are in [CLEANUP_MANIFEST.csv](CLEANUP_MANIFEST.csv).

| File | SHA-256 |
|---|---|
| `hat-evrp-nl-v1.bundle` | `a5351a68a2005534a0d8b572dc4f6d895a6031fc6b152a2b11aa32cf10ff169f` |
| `preexisting-work-verified.zip` | `46f842e43575a9b657048269b8e3db3bd064643985808fa3b875be5b2c860386` |

The Git tag and current working copies provide independent local recovery. The ZIP contains the working copies of the existing decoder study, source edits, unchanged prompt and ignored checker, alongside the working and index diffs and a per-file hash manifest. Extract the ZIP into a separate directory when examining original working copies.

```powershell
$archivePath = Join-Path $env:LOCALAPPDATA 'HAT-EVRP-NL/research-archives/e3e130f'
git bundle verify (Join-Path $archivePath 'hat-evrp-nl-v1.bundle')
git clone --branch hat-evrp-nl-v1-frozen-e3e130f (Join-Path $archivePath 'hat-evrp-nl-v1.bundle') hat-evrp-v1-recovery
```

Run historical scripts from the recovered checkout to preserve their assumptions and file layout. The tagged records include workstation-specific paths in command logs and environment metadata. Review them before redistribution. The source tree has no declared code license at the baseline. Montoya benchmark attribution follows the original paper and DIMACS distribution, and the licensing status for redistribution requires owner review. [Original benchmark paper](https://doi.org/10.1016/j.trb.2017.02.004) · [DIMACS benchmark and checker](https://dimacs.rutgers.edu/programs/implementation-challenges/vehicle-routing/implementation-challenge-vehicle-routing/electric-vehicle-routing-problem)
