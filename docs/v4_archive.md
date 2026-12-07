# Research recovery index

| Evidence | Recovery location | Dependency check |
|---|---|---|
| V3 negative closeout, initial and corrected diagnostics, raw journals and exact source | `6f29f0f7f10d7e17474cebd4cf1115e41b5d78ae`, tag `rf-nco-v3-development-closeout` | Detached archive recovery checked both gates, four corrected journals and principal source. [Verification](../results/v4/stage1/v3_recovery.json) |
| V1/V2 code, results, checkpoints and older configurations | `e4f06883c0ecc3558b1ad4e8c0d501324acdf4db`, tag `hat-evrp-nl-v2-frozen-e4f0688`, local verified bundle | Prior independent recovery checked four cornerstone artifacts. [Archive manifest](../archive_manifest.json) |
| Goeke raw source | Version 1, CC BY-NC 3.0, archived file SHA-256 and mirror revision | Locked V4 derivation reads the public source in `data/v4/goeke_source/`. [Source release](https://doi.org/10.17632/h3mrm5dhxw.1) |

V4 changes the active study entry point and extends the existing solver. V3 provenance, results and historical reproduction commands remain available locally and at their immutable revision. A first cleanup inspection found no active untracked implementation from the owner apart from the supplied V4 specification. Historical modules used by numerical regression and the calibration constructor are retained with their dependencies. Fresh temporary source downloads are ignored and stored separately from canonical data. The specification's original bytes are preserved.
