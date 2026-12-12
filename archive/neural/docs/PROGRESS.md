# RF-NCO v3 progress ledger

The controlling file is [the RF-NCO v3 specification](../prompts/RF_NCO_V3_CODING_AGENT_MASTER_PROMPT.md), read completely before repository edits. Its incoming SHA-256 is `746747a91d0bb54a80b01f9ffffc87e93ec296972fbcac9b47cced36c90e0ef7`.

| Stage | Status | Revision or evidence | Next gate |
|---|---|---|---|
| 1 | PASSED | Local tag `rf-nco-v3-stage-01` and [Stage 1 report](stage_01_report.md) | Local gate passed, remote CI verification remains open |
| 2 | FAIL | Local decision tag `rf-nco-v3-stage-02-no-go` and [Stage 2 report](stage_02_report.md) | Correctness and engineering verified. G2 headroom criteria missed after one correction on a fresh cohort |
| 3 | NOT_STARTED | Training skipped under the G2 decision | Would require G2 to pass |
| 4 | NOT_STARTED | Confirmation remains locked | Would require a valid Stage 3 pass |
| 5 | DEVELOPMENT_CLOSEOUT | Local tag `rf-nco-v3-development-closeout` and [Stage 5 report](stage_05_report.md) | Negative-result closeout complete on 7 December 2026 |

## Stage 1

| Task | Command or evidence | Observation |
|---|---|---|
| Inspect starting checkout | `git status --short --branch`, `git rev-parse HEAD`, `git count-objects -v` | Main matched the reviewed commit. The only untracked item was the owner-supplied v3 specification. Git listed 1,771 tracked paths |
| Preserve the baseline and specification | Local tag `hat-evrp-nl-v2-frozen-e4f0688`, branch `research/rf-nco-v3` and verified archive under local application data | The source specification was copied byte-for-byte before migration. The v3 refs are local |
| Inspect prior CI | GitHub Actions run `47707096158`, job `146264027414` | GitHub records checkout success, setup-python failure and skipped dependency setup. The intended replacement workflow requires new remote verification |
| Freeze the data protocol | Commit `3cf9c7c8bd853846fd82839a13178bda4e67104b` | Counts, seed bands, economic cost and data roles were committed before generation |
| First manifest build | `python -m experiments.build_data_v3 --output data/manifests` | Wrote all 120 original and derived records, then stopped because the archived `readme.txt` was mistakenly included in the expected XML set. Archive manifest filtering now counts XML only. The seeds and data protocol stayed fixed |
| Freeze all data | [Descriptor provenance](../../../data/manifests/provenance.json) and [audit](../../../results/v3/stage1/seed_audit.json) | The successful rerun took 21.527 s and reproduced all six descriptor hashes. No known seed collisions occurred. The initially unreadable UTF-16 historical transcript was included successfully on rerun |
| Verify the ignored research archive | [Ignored file manifest](../../../results/v3/stage1/archive/ignored_evidence.json) | All 96 files matched their archive copies |
| Measure charging exposure | [Development sample](../../../results/v3/stage1/exposure/summary.json) | All 27 covers passed independent validation. The no-charge, low and high exposure cells charged on 0, 6 and 8 of 9 instances, respectively |
| Clean the active branch | [Removal manifest](../../../results/v3/stage1/removals.csv) | Removed 1,648 byte-indexed, committed baseline paths after recovery and scope checks |
| Verify installation and regressions | [Experiment records](../../../results/v3/stage1/run_manifest.json) | Windows clean install, dependencies, 13 test methods, wheel and CPU smoke passed. Mounted temporary-directory ACL issue resolved for the test. Linux dependency resolution passed, GitHub run remains open |
| Review mathematical and neural antecedents | [Methods matrix](literature_matrix.md), [research gap](research_gap.md) | Closest methods support a precise empirical contrast. The open-frontier effect and computational tractability remain to be tested |

## Stage 2

| Task | Evidence | Observation |
|---|---|---|
| Analytic examples and initial verification | `tests/test_frontier.py`, `results/v3/stage2/open_attempt_01` | The earlier closure-optimal witness lacks direct SOC for the valuable next customer. Two initial unit assertions over-specified tied witnesses. The 240-case rational audit identified one finite/infinite boundary roundoff at the clipped horizon |
| Corrected open verification | `results/v3/stage2/open_attempt_02` | 4,510 threshold comparisons agree and one lies in the declared energy boundary band. All queried attainable states are independently simulated |
| Closed-order comparison | `results/v3/stage2/closed_attempt_01` and `closed_attempt_02` | 1,005 candidate orders. Initial implementation had 118 unresolved classifications. After a two-envelope sweep and independent geometric/charging bounds, 824 objectives agree within `1.8e-15 h`, 126 infeasibilities have an analytical bound, and 55 have independent continuous enumeration certificates |
| Tiny optimum reference | `results/v3/stage2/tiny` | All 36 held-out-from-training tiny controls were solved to optimality and their reconstructed objectives matched independent subset-DP values |
| Bounded correction | No-charge exact-open regression and `experiments.stage2_correction_data` | The first diagnostic used an invalid open-state shortcut. The proof that charging cannot improve a closed no-charge route does not eliminate attainable higher-SOC states in the open envelope. Keep the original diagnostic and use one matched independently seeded cohort for the correction |
| Final G2 decision | [Corrected 160-instance result](../../../results/v3/stage2/diagnostic_final_gate/gate.json) | A 0.545% average saving versus the strongest scalar on 32 primary cases and zero material regret-reduction cases missed both predeclared alternatives. All 160 cases covered and timing targets passed. No more correction was authorized |

## Stage 5

| Task | Evidence | Observation |
|---|---|---|
| Independently reproduce G2 | [Audit](../../../results/v3/stage5/independent_audit.json) and [table](../../../results/v3/stage5/diagnostic_table.csv) | Recomputed paired estimates, material regret and common action membership across all 160 corrected inputs |
| Verify a clean installation | [Fresh dependencies](../../../results/v3/stage5/fresh_cpu_install.log) and [clean Git snapshot](../../../results/v3/stage5/clean_checkout.log) | Windows CPU wheel, 18 tests, installed exact-frontier CLI, 120 original inputs and byte-identical input and reporting artifacts |
| Complete the negative report and final review | [Development result](../paper/development_report.md), [reviewer audit](final_review.md) and [reproduction](../paper/reproducibility.md) | Retained all first-run and corrected evidence. Training and confirmation stayed gated. No journal submission was recommended for the learned method |
| Final recovery and active audit | [Stage 5 inventory](../../../results/v3/stage5/final_inventory.json) and [artifact index](../../../results/v3/stage5/artifact_index.json) | Local history and archive preserved, current science files indexed by SHA-256, remote CI verification open |
