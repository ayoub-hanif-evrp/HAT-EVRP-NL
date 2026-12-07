# RF-NCO v3 decision log

| ID | Decision | Basis |
|---|---|---|
| S1-01 | Preserve the complete pre-v3 tree at `hat-evrp-nl-v2-frozen-e4f0688` before active migration. | The archived v1 and v2 studies, including the negative learned-ranking gate and the parallel decoder experiments, provide independent research evidence. |
| S1-02 | Use kWh, hours and kg in RF-NCO. The legacy fixed-order evaluator has an explicit kWh-to-Wh adapter. | Prevent silent unit changes. The historical Montoya objective uses zero demands and a zero vehicle penalty. |
| S1-03 | Reserve the Stage 2 development diagnostic from training and selection datasets. | The diagnostic must precede model training and compare continuous-state information with the strongest low-dimensional controls using common feasibility access. |
