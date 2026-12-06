# Failed and withheld experiments

- Return-to-go REINFORCE on 500 instances did not shorten the greedy route relative to an equally trained behavior-cloning control. Confirmation was +0.023 h. Record: `docs/REINFORCE_ROOT_CAUSE_AND_FIX.md`.
- Best-of-K had a zero gradient on 62.7% of updates because the advantage is zero when greedy wins. That estimator was not repaired by inventing a positive advantage.
- Guided self-imitation on 40 instances and 80 steps did not move the greedy policy by the predeclared 1%.
- On this bake-off, second-best route discrepancies added no duration change beyond second-best customer discrepancies (0 of 20 instances differ).
- Beam search at widths 2 and 4 did not improve on customer-only discrepancy.
- Set partitioning recombined routes into a new duration on 1 of 20 instances, by 0.014 h. The method is implemented and tested. It is not retained as a result that beats the best single construction by a meaningful amount.
- A new multi-seed training run for history modes, DeepSets pooling, or charging-curve features was not started. The search gain appears with the frozen behavior-cloning policy, so another training objective was not the next justified experiment.
