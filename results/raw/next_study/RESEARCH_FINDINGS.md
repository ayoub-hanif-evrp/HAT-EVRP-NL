# Research findings

One H2 behavior-cloning checkpoint, seeds 42, was evaluated on 20 new synthetic n=10 instances. Sixteen are physically coverable. Every method is feasible on exactly those sixteen.

On the coverable instances, limited discrepancy that tries the second-best customer action, then finishes greedily, averages 21.124 h against greedy 22.000 h. The difference is −0.876 h, about 4.0%. The paired Student-t interval is [−1.781, +0.029] and includes zero. Eight instances improve and eight are unchanged. None get worse. The exact sign test on the eight changes is 0.0078. Adding the second-best route action does not change any of the twenty penalized durations. Mean solver executions are 142 for the customer discrepancies and 55 for greedy.

The same discrepancy result is 1.264 h shorter than classical randomized greedy plus local search under a shared cap of 400 solver executions. The classical search used 236 executions on the coverable instances and the discrepancy search used 153. The t interval against classical search is [−2.262, −0.265]. The sign test is 0.30 because several differences are zero. This is one training checkpoint, so it is not a five-seed claim and it is not written into `paper_draft.md`.

Beam widths 2 and 4, depth 4, same 400-call cap, are shorter than greedy on the coverable mean by 0.696 h and 0.739 h. Both t intervals include zero. They do not beat customer-only discrepancy.

The neural route pool, which may use every route produced by the neural methods and by classical search, averages 20.991 h on the coverable instances. On 19 of 20 instances that duration is the duration of some method already returned. One instance improves by 0.014 h through recombination. The pool's reported solver count is zero because the MILP does not call `frvcpy`; the routes were paid for by the earlier methods. That incremental gain is too small to carry a new hybrid claim.

Classical route-pool assembly matches classical search exactly on this set. It does not find a better combination of the classical routes.

## What was not run

No new behavior-cloning or REINFORCE training was started. The earlier return-to-go study, best-of-K study, and guided self-imitation study remain the evidence on learning. History-token and DeepSets retraining, and a new charging-feature ablation, were not repeated. The existing H2 versus H4 comparison stays the Cycle-3 fair-local-search pair, 19.813 h versus 19.886 h, which does not show a DeepSets advantage.
