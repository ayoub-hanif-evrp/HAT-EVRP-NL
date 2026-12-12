"""Render an independently referenced deadline/energy tradeoff and exact actions."""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from experiments.v4_correctness import tiny_optimum
from experiments.v4_continuous_reference import solve
from experiments.v4_stage1 import ROOT, PROTOCOL, FOUNDATION, new, read, rows, write
from rf_nco.charging import Status
from rf_nco.environment import Environment
from rf_nco.frontier import FrontierEngine
from rf_nco.v4_data import restore
from rf_nco.validate import TIME_TOL_H, validate_route
from tests.test_v4_contract import mechanism


def figure(i,f,output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig,ax=plt.subplots(figsize=(5.8,3.4),layout="constrained")
    for piece in f.pieces:
        values=[(f.minimum_time(q),f.witness(q)[1]) for q in (piece.lo,piece.hi)]
        ax.plot(*zip(*values),color="#1b5c79",linewidth=2.1)
    min_q=i.energy_kwh[1][2]+i.energy_kwh[2][4]
    latest=i.nodes[2].window_h[1]-i.travel_h[1][2]
    for x,y,c,name in ((f.minimum_time(0),f.witness(0)[1],"#1b5c79","Earliest"),
                        (f.minimum_time(min_q),min_q,"#a54b26","Attainable middle state"),
                        (f.minimum_time(max(p.hi for p in f.pieces)),max(p.hi for p in f.pieces),"#54836e","Max SOC")):
        ax.scatter(x,y,c=c,s=26,label=name,zorder=3)
    ax.axhline(min_q,color="#516b79",linewidth=.8,linestyle="--")
    ax.axvline(latest,color="#516b79",linewidth=.8,linestyle=":")
    ax.set(xlabel="Time immediately after customer 1 (h)",ylabel="Actual state of charge (kWh)",xlim=(.27,.65),ylim=(5.4,9.4))
    ax.spines[["top","right"]].set_visible(False)
    ax.legend(fontsize=8,frameon=False,loc="lower right")
    fig.savefig(output,metadata={"CreationDate":None,"ModDate":None})


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    i=mechanism()
    eng=FrontierEngine(i)
    f=eng.extend(eng.initial_frontier(),1).frontier
    r=eng.solve((1,2))
    truth=solve(i,(1,2),deadline=perf_counter()+5)
    assert r.status==truth.status==Status.FEASIBLE and abs(r.duration_h-truth.duration_h) <= TIME_TOL_H
    validated=validate_route(i,r.stops)
    with new(args.output,"example.json") as file:
        json.dump(dict(route=[asdict(s) for s in r.stops],check=asdict(validated),reference_h=truth.duration_h,
                       reference_cells=truth.cells,windows={j:i.nodes[j].window_h for j in i.customers}),file,indent=2)
        file.write("\n")
    figure(i,f,args.output/"deadline_frontier.pdf")
    config,foundation=read(PROTOCOL),read(FOUNDATION)
    cases=[r for r in rows(ROOT/"data/v4/tiny/instances.jsonl") if r["size"]<=5 and r["status"]=="WITNESSED"][:12]
    with new(args.output,"conditional_tiny.jsonl") as file:
        for row in cases:
            i=restore(row,config,foundation)
            result= tiny_optimum(i,perf_counter()+4)
            events=[]
            if result[0]==Status.FEASIBLE:
                env=Environment(i)
                first=env.transition(env.initial(),result[2][0][0]).state
                for j in env.actions(first):
                    transition=env.transition(first,j)
                    stage=dict(action=j,transition=transition.status.value)
                    if transition.state is not None:
                        branch=transition.state
                        s,c,orders,n=tiny_optimum(i,perf_counter()+3,fixed=branch.frontier.order,pending=branch.unserved,slots=branch.vehicles_left)
                        stage.update(reference_status=s.value,objective_h=c+branch.closed_h if c is not None else None, orders=n)
                    events.append(stage)
            write(file,dict(id=i.name,base_status=result[0].value,base_objective_h=result[1],actions=events))
    print("Validated the middle-state fixture and priced the exact tiny forced-action sample.")


if __name__=="__main__":
    main()
