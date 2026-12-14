"""Plot the raw scratch and warm-start PPO fixture reward traces."""

from statistics import mean

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from experiments.rl_benchmark import ROOT, read_lines


def draw(root):
    fig, ax = plt.subplots(figsize=(6.1, 3.3), layout='constrained')
    for name, label in [('chain-learning-probe', 'Scratch PPO'), ('chain-warm-probe', 'Imitation then PPO')]:
        trace = read_lines(root / name / 'training.jsonl')
        batch = 24
        x = list(range(batch, len(trace)+1, batch))
        y = [mean(r['saving_pct'] for r in trace[end-batch:end]) for end in x]
        ax.plot(x, y, marker='o', markersize=3, label=label)
    ax.set(xlabel='Training episodes', ylabel='Mean verified saving per rollout (%)',
           title='PWL ejection-chain fixtures')
    ax.grid(alpha=.25)
    ax.legend(frameon=False)
    fig.savefig(root / 'chain-fixture-learning.pdf')
    plt.close(fig)


if __name__ == '__main__':
    draw(ROOT / 'results/hat_rl_v2')
