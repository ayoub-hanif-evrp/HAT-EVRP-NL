"""Paired effects for physical PPO, with separate development cohorts."""

import json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from experiments.rl_v3_experience import OUT


def draw():
    results=json.loads((OUT/'analysis.json').read_text())
    fig,axes=plt.subplots(1,2,figsize=(10,3.1),layout='constrained')
    panels=[('Original development instances',results['physical_development'],[
        ('Tail PPO','physical-ppo vs matched analytical'),('Pool PPO','pool-ppo vs matched analytical'),
        ('Insertion PPO','insertion-ppo vs matched analytical')]),
        ('Fresh development instances',results['fresh_prior'],[
            ('PPO vs continuation','ppo vs continue'),('PPO vs analytical','ppo vs analytical'),
            ('PPO vs initialization','ppo vs warm')])]
    for ax,(title,data,rows) in zip(axes,panels):
        for j,(label,key) in enumerate(rows):
            row=data[key]
            ax.hlines(j,*row['ci95'],color='#207376',linewidth=2)
            ax.scatter(row['pct'],j,color='#15323d',s=30,zorder=3)
        ax.axvline(0,linestyle='--',linewidth=.8,color='#737373')
        ax.set_yticks(range(len(rows)),[label for label,_ in rows])
        ax.set_title(title)
        ax.invert_yaxis()
        ax.set_xlabel('Paired relative saving (%)')
        ax.spines[['right','top','left']].set_visible(False)
    fig.savefig(OUT/'physical-effects.pdf',metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)


if __name__=='__main__':
    draw()
