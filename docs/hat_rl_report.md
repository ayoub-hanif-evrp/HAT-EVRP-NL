# HAT-RL research campaign

HAT-RL evaluates sequential selection of groups of complete routes under the native Montoya objective. Every matched selector uses the same regional reconstruction, exact fixed-order charging evaluator, acceptance test, and route pool. The classical control B0 runs from an independent checkout at `e2d969d`. [Registered protocol](../configs/hat_rl.json) · [Frozen classical benchmark](montoya_final_campaign.md)

## Research record

| Milestone | Evidence |
|---|---|
| Starting revision and recovery | `e2d969d` verified on GitHub and checked out in a detached worktree. The canonical snapshot matches all 913 baseline Git blobs. The companion archive preserves 18,881 local research files and its sample checkpoint archive passed extraction and checksum verification. Removed 656 tracked files totaling 74,116,327 bytes and 1,216 verified old local files totaling 10,835,070 bytes. [Recovery receipt](../results/hat_rl/cleanup_receipt.json) · [Local cleanup](../results/hat_rl/local_cleanup.json) |
| Native transition and PPO verification | The initial 7 training episodes made 20 on-policy decisions. Fifteen produced positive objective reward. Three minibatch updates changed the actor key weights by 0.05529 in L2 norm. Episode reward totals matched the change in independently validated objective. [Smoke record](../results/hat_rl/smoke/training.jsonl) |
| Initial training and development | The registered arms are full-return resource PPO (R), resource-blind PPO (G), and myopic resource PPO (M), each with three independent fits. The first frozen checkpoints used 4,620 decisions and 234 minibatch updates across 1,161 episodes. Positive reward occurred on 65.7–69.9% of decisions across the fits. The runs recorded 699 columns later used in a best incumbent. [Early checkpoint hashes](../results/hat_rl/early_freeze.json) · [Training summary](../results/hat_rl/early_learning_summary.json) |
| Regional evidence | The fixed 72-group replay improved 30 validated starting covers, and pool-only assembly improved zero. The first 180-run analytical screen was fully feasible. Geographical delegation led at ten seconds. [Candidate and regional replay](../results/hat_rl/development_replay.jsonl) · [First selector screen](../results/hat_rl/development_selectors_v1.jsonl) |
| Early matched checkpoint | All 216 ten-second trajectories on 12 generated development cases and three paired seeds returned feasible solutions. Full-return PPO averaged 0.268% higher cost than B0, 0.222% higher than the shared resource rule and 0.153% higher than blind PPO. Its mean saving over myopic PPO was 0.036%, with a descriptive interval from −0.086% to 0.157%. [Paired effects](../results/hat_rl/early_development_effects.json) · [Raw schedules](../results/hat_rl/early_development.jsonl) |
| Learned action replay | On identical held-out development observations, the trained full-return actors chose a different route group from their initialized weights in 30 of 36 comparisons. The resource-blind and myopic counts were 19 and 33. [Recorded groups](../results/hat_rl/early_action_replay.jsonl) |
| First full checkpoint probe | After 2,048 or more decisions per fit, all 216 matched ten-second runs on the same 12-case panel were feasible. Full-return PPO averaged 0.187% lower cost than B0 and 0.221% lower than the revised B3b rule. The saving versus blind PPO was 0.033%, with a descriptive interval from −0.082% to 0.148%. The saving versus myopic PPO was 0.351%, with an interval from 0.162% to 0.540%. Full-return PPO also improved 0.156% over its first trained checkpoint. [Checkpoint hashes](../results/hat_rl/dev_2000_freeze.json) · [Raw schedules](../results/hat_rl/development_2000.jsonl) · [Paired effects](../results/hat_rl/development_2000_effects.json) |
| Second validation milestone | All nine fits completed both registered 36-case validation panels. From approximately 2,000 to 4,000 decisions per fit, full-return PPO improved by 0.050% on average. Individual fit changes were +0.057%, +0.361% and −0.267%. The blind and myopic controls changed by −0.082% and −0.184%, respectively. [Learning checkpoint comparison](../results/hat_rl/development_4000_learning.json) |
| Initial fits completed | Nine fits used 46.18 environment-worker hours plus 1.82 hours of development validation and the measured optimizer work. They completed 10,110 episodes, 43,772 on-policy decisions and 2,241 optimizer updates. Each fit changed the actor parameters. Fit lengths ranged from 4,801 to 4,925 decisions under the registered time cap. [Development model freeze](../results/hat_rl/initial_freeze.json) · [Fit logs](../results/hat_rl/fits) · [Optimizer archive receipt](../results/hat_rl/initial_optimizer_archive_receipt.json) |

The training host is Windows with an Intel Core i7-13700 and 24 logical processors. An RTX A2000 is installed, and the available PyTorch 2.14.0 build uses CPU. Python is 3.12.10, NumPy is 2.5.3 and SciPy is 1.18.1. The nine independent fit processes each use one numerical thread. The learning envelope is 48 aggregate worker-hours before any bounded improvement round. A separate envelope covers the evaluation. The 120 Montoya XMLs are excluded from training.

The generator registry contains 2,040 training descriptors, 120 separate development descriptors and 180 fresh evaluation descriptors. The fresh set includes 60 of each charging profile and 54 shifted draws. The registry is an export of the seed namespaces and generator definition used at launch. [Registry](../results/hat_rl/seed_registry.jsonl) · [Registry receipt](../results/hat_rl/registry_receipt.json)

On the first generated development panel, 50.8% of B0 routes charged in the ordinary profile, 58.1% charged in the intensive profile, and none charged in the no-charge profile. Charging accounted for 1.49%, 2.20% and 0% of the respective objective values. The panel contains four cases per profile. [Charging strata](../results/hat_rl/early_charging_strata.json)

Review identified that the early geographical and analytical policies stopped after selecting three routes. The repeated screen permitted four-route choices whenever legal. All 180 runs were feasible, and each revised policy actually selected four routes. The B3b resource rule averaged 0.449% lower paired objective than geography, with B3a within 0.001 percentage points of B3b. The registered selection rule advances B3b to the full development comparison against geography. The regional executor, training action support and learned policies are the same across those screens. [Repeated selector screen](../results/hat_rl/development_selectors.jsonl)

Both physical simulators replayed the historic 28.5623052073-hour result against 28.58 hours on `tc1c80s12cf2`. They also reproduced the 28.2468716852-hour incumbent against 28.11 hours on `tc0c40s8cf4`. These schedules come from the classical record. [Witness replay](../results/hat_rl/baseline_witness_recheck.json)

## Earlier negative results

V3's development gates left its primary hypothesis unresolved. V4's sequential construction had poor coverage under its limited-fleet setting. BRF-NI did not demonstrate a consistent benefit from bidirectional information under matched controls. The subsequent analytical repair study exhausted the shared repair neighborhood on all 64 common incumbent cases, and its frozen neural gate failed. These studies used different problem variants. [Baseline historical archive](https://github.com/ayoub-hanif-evrp/HAT-EVRP-NL/blob/e2d969d8b0541c24d27f3c2660b8c6e0ac084b9f/archive/neural/README.md) · [Coordinated-repair study](https://github.com/ayoub-hanif-evrp/HAT-EVRP-NL/blob/e2d969d8b0541c24d27f3c2660b8c6e0ac084b9f/docs/coordinated_repair_report.md)

## Reproduction

Run from the repository with Python 3.12, the `optimization` extra and PyTorch. Set `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to `1`. Use a fresh output path. The benchmark accepts `--baseline` for a detached checkout at the pinned commit. Native and fresh evaluation require checkpoint hashes and a frozen analytical selector.

```powershell
py -3.12 -m experiments.rl_train --arm R --seed 1837 --smoke --output replay/smoke
py -3.12 -m experiments.rl_train --all-fits --output replay/fits
py -3.12 -m experiments.rl_benchmark dev-screen --workers 4 --output replay/development-selectors.jsonl
py -3.12 -m experiments.rl_diagnostics --output replay/development-replay.jsonl
py -3.12 -m experiments.rl_campaign --results replay
py -3.12 -m experiments.rl_release_report --results replay --output replay/final_report.md
py -3.12 -m experiments.rl_solve dataset/montoya-et-al-2017/tc0c80s8ct0.xml --checkpoint replay/weights-initial/R-0.pt --seconds 60
```

For inference, use the checkpoint path in the final `frozen.json` manifest. Timing includes the common initializer, observation construction, model inference and regional and ordinary search. The benchmark separately measures process setup and offline validation. Peak RSS denotes the lifetime high-water mark of the solver worker process, with the separate HiGHS subprocess outside that measurement.
