# HAT-EVRP-NL v2 issues

| ID | Status | Evidence and next action |
|---|---|---|
| S1-ENV | RESOLVED | Escalated retrieval installed dependencies in a fresh venv without inherited site packages. Package check passed. |
| S1-CI | REMOTE_NOT_RUN | Authenticated GitHub logs confirmed the historical job failed before tests. v2 has a single lock-driven Python 3.12 install and a local smoke runner. No new remote run exists. |
| S1-LINUX | NOT_RUN | WSL is unavailable and there is no local Linux container runtime. Windows verification is separate from remote CI. |
| S1-TEMP | RESOLVED | Tests originally had three permissions errors in the default Windows temporary directory. The smoke runner uses a scratch directory in the checkout. |
| S1-EXACT-SCOPE | OPEN | The 35 reference cases test bounded line fixtures. Assumptions about station-repeat pruning and numerical behavior in new regimes require validation when expanding beyond the audited workloads. |
| S1-DIMACS | RESOLVED | The historical export lacked machine metadata and failed the schema and Java checker. The fresh exporter passed both. Original XML and failures remain in the archive and audit records. |
| S1-LICENSE | OWNER_REVIEW | No v1 code license was declared. Keep the existing attribution and review licensing before redistribution. |
| S2-WANG-ID | RESOLVED | The Wang author table prints `tc2c160s24ct4`, absent from the official set. Its value is kept as an unmatched source row. The official `tc2c160s24ct1` retains the verified Froger reference. |
| S2-EXTERNAL-EXECUTABLE | REFERENCES_ONLY | The Froger and Wang sources provide comparable published results. No compatible open executable for either full uncapacitated comparison method was established. The e-VRO library solves the fixed-order charging subproblem, and ElectricRouting.jl implements a separate routing-scheduling model. |
| S2-TIMING-ISOLATION | DISCLOSED | A concurrent Python process appeared during the Stage 2 matrix and its identity was unavailable under the local permissions. Preserve the same-run records and use the matched wall comparisons as local pilot evidence. |
| S3-LABEL-START | RESOLVED | An initial label invocation failed while opening the journal because of a malformed multiline context manager. The initial files contain no candidate rows. The corrected run uses a separate output directory and the same predeclared sampling design. |
| S3-TIMING-ISOLATION | DISCLOSED | CPU-time snapshots show another Python process active during parts of the matched matrix. Its workload was unverified. The matrix interleaves the methods within each cell, uses one numerical thread per run, and provides local development timing. |
| S3-TABULAR-CONVERGENCE | DISCLOSED | Each B6 head reached the frozen 150-iteration optimization cap without reporting convergence. Calibration converged. The matrix uses the resulting checkpoint, including in the predeclared adaptive correction. |
| S3-GATE-ENCODING | RESOLVED | The initial evaluator computed the gate but failed to write JSON because an effect comparison returned a NumPy boolean. Returning native scalar effect values fixed serialization. The raw matrix, estimators, comparison rule and thresholds were unchanged. |
| S5-REPORT-DIGEST | RESOLVED | The first isolated report replay matched every numerical table and figure. Git newline conversion changed the recorded protocol file digest. The report now uses newline-normalized hashes for legacy text inputs and retains byte-level hashes for the frozen Stage 3 archive. |
| S5-SCREENING-EVIDENCE | RESOLVED | The Stage 2 field `same_best_neighbor` was computed from final objective values. The audited report gives both objectives, records eight improving scans, and states the precision of the comparison. |
| S5-INDEPENDENT-GATE | RESOLVED | The original report writer independently checked point estimates and copied archived intervals. The audited writer reconstructs intervals, the ordinary-regime guard, and both gate decisions from run data while preserving the frozen results. |
