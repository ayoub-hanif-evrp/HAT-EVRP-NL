# Stage 5 development-only closeout

The master plan permits a development-only report after the negative Stage 3 stop. This delivery completes that branch. It preserves the Stage 3 gate outcome and retains Stage 4 as unopened.

| Area | Deliverable |
|---|---|
| Active manuscript and entrypoint | [Development report](../../paper_draft.md) and [README](../../README.md) |
| Canonical evidence | [Summary and hashes](../../results/v2/development/summary.json), [paired results](../../results/v2/development/paired_effects.csv), [checked B4 example](../../results/v2/development/example_b4.json) |
| Recovery | [Historical replay](../../results/v2/development/historical_replay.json), [original archive](LEGACY_INDEX.md) and the local tag `hat-evrp-nl-v2-stage-03-archive` |
| Audit | [Claim and evidence review](FINAL_RESEARCH_AUDIT.md), [cleanup manifest](FINAL_CLEANUP_MANIFEST.csv), [isolated Windows verification](../../results/v2/development/clean_checkout.log) |

The primary comparison and the screening replay can be regenerated without training or downloading models. The clean Windows snapshot passed 140 tests and produced exact matches for the four tables, figure, summary and checked synthetic B4 example. The verification took 26.413 seconds. The archived v1 solution reproduced 24.7532504646 h full and 19.7532504646 h travel plus charging. Thirteen Stage 3 artifact digests matched the byte-preserving archive. The historical manuscript is retained in the original tag and as a test fixture. The active draft now refers only to the development study.

Cleanup removed 8,980 regenerable bytecode files totaling 205,443,570 bytes from three ignored directories. The measured footprint is an inventory of the checkout and its local environments. Git history retains the previous revisions. [Disk inventory](../../results/v2/development/final_inventory.json)

## Audited revision

The local tag `hat-evrp-nl-v2-development-report-audit1` corrects the scope of the one-step screening result and reconstructs the two frozen decisions independently. The reports now include an anytime target-attainment curve and a descriptive table for each size, charging regime and budget type. Both gate outputs retained the same checksums. The clean snapshot passed 144 tests, reproduced ten report and example files byte-for-byte, and replayed 2,292 solutions and 600 sampled labels. [Audit transcript](../../results/v2/development/audit1_clean_checkout.log) · [Budget strata](../../results/v2/development/budget_strata.csv)

## Owner handoff

Keep B2 and B4 as the classical development references. The report records a negative learned result against matched strong comparators, including charging-aware adaptive search. It is suitable as a development technical report. Journal submission would require a distinct methodological contribution and a fresh confirmatory protocol.
