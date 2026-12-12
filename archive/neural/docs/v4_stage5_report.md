# V4 closeout and reproduction

The actual learned pilot ended with a negative result under the frozen primary gate. The correct interpretation is a validated charging-and-deadline mechanism, a working candidate-conditioned neural policy and modest paired objective gains on the broader development cohort. All three neural arms covered six of 24 trials in the hard-window, tight-fleet, high-energy primary cases. DC-RF's paired savings were 0.19% against N-S and 1.09% against N-E, based on two common distinct cases. The strong classical baseline covered seven of eight primary cases at the same budget and all eight at the longer budget. The evidence does not support presenting the method as a competitive journal-ready solver. [Technical manuscript](../paper/v4_development_report.md) · [Full pilot evidence](v4_stage3_report.md)

Stage 4 confirmation did not run because the Stage 3 gate missed. The predeclared locked synthetic, Goeke-derived, scaling and stress descriptors remain available. The recorded CPU fallback trained nine matched fits with 240 training instances and evaluated 90 development cases and a separate reserve of 30. The RTX A2000 CUDA installation was still unverified when those fits ran. The results are from local CPU execution on synthetic development instances. The original V3 conclusion remains separate. [Ledger](v4_progress.md) · [Decision log](v4_decision_log.md)

## Reproduce the main table

From the repository root with the pinned Python 3.12 CPU learning environment, use a destination that does not already exist.

```powershell
python -m experiments.v4_pilot_report --scope cpu --root results/v4/stage3 --prefix corrected_ --output reproduced-v4
```

The command revalidates the saved physical plans from the registered case descriptors and regenerates the paired bootstrap, coverage and timing tables. It uses the 90-case corrected evaluation and preserves the original common-feasible denominators. The input journals, code fingerprints and training commands are indexed in the experiment manifest. A rerun of time-bounded search can produce a different number of completed branches under a different machine load. Regenerating the statistics from published schedules is deterministic. [Manifest](../../../results/v4/stage3/run_manifest.json) · [Canonical table](../../../results/v4/stage3/corrected_analysis/paired.csv)

The verification pass exposed one reporting bug. The original shard glob also matched the existing analysis directory, so a rerun with the canonical analysis present stopped before reading the full input. It now selects only numeric shard names. The saved schedules, gate, checkpoint selection and canonical statistics are unchanged.

The archived deployment checkpoints can be loaded directly by the pilot runner. This command repeats the first corrected shard on the CPU and checks the hashes for all nine loaded weights.

```powershell
python -m experiments.v4_pilot compare --scope cpu --root results/v4/stage3 --output replay-corrected-0 --shards 6 --shard 0 --correction
```

For the development figure, the original environment used NumPy `2.5.3`, SciPy `1.18.1`, Matplotlib `3.9.2` and Torch `2.14.0+cpu`. [Checkpoint manifest](../../../results/v4/stage3/checkpoint_manifest.json) · [Figure](../../../results/v4/stage3/pilot_curves.pdf)

## Cleanup and recovery

| Retired paths | Reason and recovery |
|---|---|
| Twelve V3-only experiment runners | V4 has its own data, oracle comparisons and trained-policy evaluation. The exact V3 scripts remain recoverable from `6f29f0f7f10d7e17474cebd4cf1115e41b5d78ae` or the local checksum-verified ZIP. The continuous independent reference remains active for the legacy regression tests. |
| `rf_nco/_legacy/bounds.py` and `rf_nco/_legacy/classical.py` | The active V4 classical solver uses the validated time-window frontier. The old classical stack had no active import. Its charging, XML, route-export and shared move dependencies are retained. |
| Duplicate checkpoint working copies and regenerable V4 scratch caches | Exact copies of all retained training snapshots are in the locally verified optimizer archive. The nine deployment weights are in the committed, separately verified inference bundle. The data, fit journals, base checkpoints and failed outcomes remain recoverable. |

The 14 archived tracked sources matched their Git blobs byte for byte. The recovery receipt includes per-file SHA-256 and the local bundle checksum. To rerun the complete historical V3 study, use a detached checkout of its frozen commit or tag. The local optimizer archive is present on the research workstation. Anyone with the committed inference bundle can reproduce inference without access to that archive. [Archive receipt](../../../results/v4/stage5/cleanup.json) · [Archive index](v4_archive.md)

## Verified closeout

A clean Windows snapshot passed 26 tests. A disposable pinned-core install built a wheel, passed `pip check`, ran the installed frontier smoke and parsed all 120 original Montoya XML instances from outside the source directory. The clean snapshot loaded all nine deployment weights directly from the bundled archive and independently validated their outputs on the deadline mechanism fixture. The corrected analysis JSONL and both CSVs reproduced exactly after line-ending normalization. The audit checked 152 raw artifact hashes, six table hashes and 22 frozen source fingerprints. It verified the removal of 27 duplicate working checkpoints and the V4 feature cache. Windows results are local. No V4 remote CI run occurred. [Verification receipt](../../../results/v4/stage5/verification.json)
