"""Generate the primary coverage and objective comparisons from audited outcomes."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.v4_stage1 import read


def plot(baseline,expanded,output):
    committees=(baseline,expanded)
    methods=("v4_dc_rf","scalar_search","forward_search","bidirectional_search","classical_regret","classical_search")
    names=("V4 DC-RF","Scalar","Forward","Bidirectional","Regret","Classical search")
    colors=("#677887","#946c3c","#328187","#143f57","#79645e","#9b443f")
    fig,(coverage,comparison)=plt.subplots(1,2,figsize=(10,3.6),layout="constrained",width_ratios=(1.35,1))
    for index,(method,name,color) in enumerate(zip(methods,names,colors,strict=True)):
        for offset,record,alpha in ((-.155,committees[0],.43),(.155,committees[1],1.0)):
            entry=record["methods"]["primary"][method]
            ratio=100*entry["covers"]/entry["trials"]
            coverage.bar(index+offset,ratio,.29,color=color,alpha=alpha)
            coverage.text(index+offset,ratio+1.5,str(round(ratio)),ha="center",fontsize=7)
    coverage.axhline(95,color=".35",linewidth=.8,linestyle="--")
    coverage.set(xticks=range(len(names)),xticklabels=names,ylim=(0,110),ylabel="Complete covers (%)",title="Forty primary development cases")
    coverage.tick_params(axis="x",labelrotation=27)
    coverage.text(.02,.97,"Left 8 starts · right 32 starts",transform=coverage.transAxes,va="top",fontsize=8)
    pairs=[next(row for row in expanded["contrasts"] if row["population"]=="primary" and row["reference"]==method)
           for method in ("scalar_search","forward_search","classical_regret","classical_search")]
    for index,(pair,label,color) in enumerate(zip(pairs,("Scalar","Forward","Regret","Classical search"),(colors[1],colors[2],colors[4],colors[5]),strict=True)):
        center=pair["objective_excess_pct"]
        lo,hi=pair["objective_ci_pct"]
        comparison.errorbar(center,index,xerr=np.array([[center-lo],[hi-center]]),fmt="o",color=color,capsize=3,markersize=4)
    comparison.axvline(0,color=".35",linewidth=.8)
    comparison.set(yticks=range(4),yticklabels=("Scalar","Forward","Regret","Classical search"),
                   xlabel="Bidirectional excess objective (%)",title="Matched common feasible cases")
    comparison.invert_yaxis()
    for axis in (coverage,comparison):
        axis.spines[["right","top"]].set_visible(False)
        axis.grid(axis="y" if axis is coverage else "x",color=".9",linewidth=.6)
        axis.set_axisbelow(True)
    fig.savefig(output,metadata={"CreationDate":None,"ModDate":None})


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--initial",type=Path,required=True)
    parser.add_argument("--expanded",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    plot(read(args.initial),read(args.expanded),args.output)
