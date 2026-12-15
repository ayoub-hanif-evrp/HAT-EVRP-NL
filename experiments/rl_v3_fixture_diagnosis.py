"""Multi-root equal-clock recheck of the family-specific V2 result."""

from collections import Counter
import json
from random import Random
from time import perf_counter

from experiments.rl_benchmark import read_lines, ROOT
from experiments.rl_v2_closure_train import chain_menu, fixture_path, train, trap
from experiments.rl_v2_replay_analysis import paired_interval
from experiments.rl_v3_experience import OUT
from rf_nco.rl_v2.state import SearchState


def run():
    start = perf_counter()
    actions = Counter()
    for row in read_lines(ROOT/'results/hat_rl_v2/closure-transfer/trials.jsonl'):
        actions.update(row['arms']['ppo-greedy']['actions'])
    actor = train(OUT/'fixture-refit',fixture_only=True)
    rows = []
    for n in range(48):
        seed = 8517000+n
        state = trap(seed,n%3)
        snapshot = state.snapshot()
        size = len(chain_menu(state).targets)
        arms = ['sampled','analytical']
        Random(seed).shuffle(arms)
        outcomes = {}
        for arm in arms:
            begins = perf_counter()
            end = begins+.15
            count, best = 0, 0.
            while perf_counter()<end-.002:
                fork = SearchState.restore(snapshot)
                _,record = fixture_path(fork,seed+count,actor if arm=='sampled' else None,
                                        prescribed=(count%size,2-count//size%3),deadline=end-.001)
                best = max(best,record['saving_pct'])
                count += 1
            outcomes[arm] = {'saving':best,'attempts':count,'worker_s':perf_counter()-begins}
        rows.append(dict(seed=seed,family=n%3,arms=outcomes))
    family = {i:paired_interval({str(r['seed']):[r['arms']['sampled']['saving']-r['arms']['analytical']['saving']]
                                 for r in rows if r['family']==i}) for i in range(3)}
    (OUT/'fixture-diagnosis.json').write_text(json.dumps(dict(rows=rows,paired=family,greedy_audit=actions,
                                                worker_s=perf_counter()-start),allow_nan=False))


if __name__=='__main__':
    run()
