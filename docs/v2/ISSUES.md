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
