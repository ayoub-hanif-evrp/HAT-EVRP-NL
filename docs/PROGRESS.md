# RF-NCO v3 progress ledger

The controlling file is [the RF-NCO v3 specification](../prompts/RF_NCO_V3_CODING_AGENT_MASTER_PROMPT.md), read completely before repository edits. Its incoming SHA-256 is `746747a91d0bb54a80b01f9ffffc87e93ec296972fbcac9b47cced36c90e0ef7`.

| Stage | Status | Revision or evidence | Next gate |
|---|---|---|---|
| 1 | PASSED | Local tag `rf-nco-v3-stage-01` and [Stage 1 report](stage_01_report.md) | Local gate passed, remote CI verification remains open |
| 2 | NOT_STARTED | — | Stage 1 acceptance |
| 3 | NOT_STARTED | — | Stage 2 correctness and headroom |
| 4 | NOT_STARTED | — | Stage 3 preregistered development decision |
| 5 | NOT_STARTED | — | Confirmation or documented no-go |

## Stage 1

| Task | Command or evidence | Observation |
|---|---|---|
| Inspect starting checkout | `git status --short --branch`, `git rev-parse HEAD`, `git count-objects -v` | Main matched the reviewed commit. The only untracked item was the owner-supplied v3 specification. Git listed 1,771 tracked paths |
| Preserve the baseline and specification | Local tag `hat-evrp-nl-v2-frozen-e4f0688` and branch `research/rf-nco-v3`; archive under the execution host's local application data | The source specification was copied byte-for-byte before migration. No v3 refs were pushed |
| Inspect prior CI | GitHub Actions run `47707096158`, job `146264027414` | GitHub records checkout success, setup-python failure and skipped dependency setup. The intended replacement workflow requires new remote verification |
| Freeze the data protocol | Commit `3cf9c7c8bd853846fd82839a13178bda4e67104b` | Counts, seed bands, economic cost and data roles were committed before generation |
| First manifest build | `python -m experiments.build_data_v3 --output data/manifests` | Wrote all 120 original and derived records, then stopped because the archived `readme.txt` was mistakenly included in the expected XML set. Archive manifest filtering now counts XML only. The seeds and data protocol stayed fixed |
| Freeze all data | [Descriptor provenance](../data/manifests/provenance.json) and [audit](../results/v3/stage1/seed_audit.json) | The successful rerun took 21.527 s and reproduced all six descriptor hashes. No known seed collisions occurred. The initially unreadable UTF-16 historical transcript was included successfully on rerun |
| Verify the ignored research archive | [Ignored file manifest](../results/v3/stage1/archive/ignored_evidence.json) | All 96 files matched their archive copies |
| Measure charging exposure | [Development sample](../results/v3/stage1/exposure/summary.json) | All 27 covers passed independent validation. The no-charge, low and high exposure cells charged on 0, 6 and 8 of 9 instances, respectively |
| Clean the active branch | [Removal manifest](../results/v3/stage1/removals.csv) | Removed 1,648 byte-indexed, committed baseline paths after recovery and scope checks |
| Verify installation and regressions | [Experiment records](../results/v3/stage1/run_manifest.json) | Windows clean install, dependencies, 13 test methods, wheel and CPU smoke passed. Mounted temporary-directory ACL issue resolved for the test. Linux dependency resolution passed, GitHub run remains open |
| Review mathematical and neural antecedents | [Methods matrix](literature_matrix.md), [research gap](research_gap.md) | Closest methods support a precise empirical contrast. The open-frontier effect and computational tractability remain to be tested |
