# BRF-NI research progress

| Stage | Status | Evidence |
|---|---|---|
| 1. Construction diagnosis | COMPLETE | 36/46 primary cheapest insertion covers versus 26/46 with matched route tails. [Diagnosis and raw evidence](brf_ni_stage1_report.md) |
| 2. Bidirectional resource compatibility | COMPLETE | 614 definitive comparisons agreed with forward pricing, with two boundary fallbacks and 40 independent LP checks. [Derivation and profile](brf_ni_stage2_report.md) |
| 3. Learned insertion | COMPLETE | Nine fits at 5,000 updates. The bidirectional view did not improve matched construction. [Training and assignment diagnosis](brf_ni_stage3_report.md) |
| 4. Competitive optimization | NEGATIVE RESULT | Search improved on V4 and greedy, but the higher-cap solver missed coverage, cost and matched-resource targets. [Equal-budget evidence](brf_ni_stage4_report.md) |
| 5. Independent confirmation | NOT RUN | The frozen gate did not pass. [Development manuscript](../paper/brf_ni_development_report.md) |

The study starts at V4 `435a4b499be50d42fce984925870db3030786129`. The historical code, results and checkpoints remain the frozen comparator. The route physics and scoring continue to use V4's hard service-start windows, directed metric arcs, nonlinear partial charging, fleet cap and independent validator.
