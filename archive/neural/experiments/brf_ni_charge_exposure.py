"""Paired calibration for elongated regional delivery corridors and clustered chargers."""

from argparse import ArgumentParser
from dataclasses import replace
from math import cos, fsum, sin, tau
from pathlib import Path
from random import Random
from statistics import mean

from experiments.brf_ni_training_data import setup
from experiments.v4_stage1 import ROOT, new, read, rows, write
from experiments.v4_teacher import solve_teacher
from rf_nco.instance import Instance, Kind
from rf_nco.v4_data import certificate, geometry


DESIGN=ROOT/"configs/brf_ni_exposure.json"


def corridor(original,seed,config):
    depot=original.nodes[0]
    angle=Random(seed+601).random()*tau
    c,s=cos(angle),sin(angle)
    stations=set(original.stations[::2])
    nodes=[depot]
    for index,node in enumerate(original.nodes[1:],1):
        dx,dy=node.x_km-depot.x_km,node.y_km-depot.y_km
        x,y=c*dx+s*dy,-s*dx+c*dy
        if node.kind==Kind.CUSTOMER:
            x*=config["longitudinal_scale"]
            y*=config["transverse_scale"]
        elif index in stations:
            y*=config["corridor_station_transverse_scale"]
        nodes.append(replace(node,x_km=depot.x_km+c*x-s*y,y_km=depot.y_km+s*x+c*y))
    return Instance.from_points(original.name+"-corridor",nodes,physics=original.euclidean,
                                battery_kwh=original.battery_kwh,payload_kg=original.payload_kg,
                                horizon_h=original.horizon_h,vehicle_cost_h=original.vehicle_cost_h,
                                mode=original.mode,fleet_limit=original.fleet_limit)


def prices(row,instance,design,protocol,teacher,draw):
    built=certificate(instance,row,draw,protocol)
    if built is None:
        return dict(fingerprint=instance.fingerprint(),status="UNWITNESSED")
    case,_,builder,windows=built
    result=solve_teacher(case,row,teacher)
    values=dict(fingerprint=case.fingerprint(),window_h=windows,construction_variant=builder,
                battery_kwh=case.battery_kwh,horizon_h=case.horizon_h,fleet=case.fleet_limit,solved=result)
    if result["components"]:
        routes=[(0,*order,0) for order in result["orders"]]
        values["direct_order_range_conflicts"]=sum(fsum(case.energy_kwh[a][b] for a,b in zip(route,route[1:]))>case.battery_kwh
                                                 for route in routes)
        values["charged_routes"]=sum(any(stop["charge_kwh"]>1e-8 for stop in route) for route in result["routes"])
    return dict(status="WITNESSED",**values)


def run(output):
    design=read(DESIGN)
    teacher,protocol,foundation=setup()
    with new(output,"pairs.jsonl") as journal:
        for index in range(design["count"]):
            seed=design["seed"]+index
            row=dict(id=f"brf-ni-exposure-{seed}",split="brf_ni_exposure",size=design["sizes"][index%len(design["sizes"])],
                     energy="high",windows="tight",fleet="tight",index=index,seed=seed,locked=False,primary=True)
            for attempt in range(protocol["construction"]["max_attempts"]):
                try:
                    base,draw=geometry(row,attempt,protocol,foundation)
                    changed=corridor(base,seed,design)
                except ValueError as error:
                    if "positive between distinct nodes" not in str(error):
                        raise
                    write(journal,dict(descriptor=row,attempt=attempt,status="COLOCATION"))
                    continue
                a=prices(row,base,design,protocol,teacher,draw)
                b=prices(row,changed,design,protocol,teacher,draw)
                write(journal,dict(descriptor=row,attempt=attempt,draw=draw,status="EVALUATED",base=a,corridor=b))
                break
            journal.flush()
    evaluated=[p for p in rows(output/"pairs.jsonl") if p["status"]=="EVALUATED"]
    both=[p for p in evaluated if all(p[m].get("solved",{}).get("components") for m in ("base","corridor"))]
    modes={}
    for mode in ("base","corridor"):
        completed=[p[mode] for p in both]
        totals=[p["solved"]["components"] for p in completed]
        modes[mode]=dict(witnessed=sum(p[mode]["status"]=="WITNESSED" for p in evaluated),
                         teacher_complete=sum(bool(p[mode].get("solved",{}).get("components")) for p in evaluated),
                         paired_charge_share=mean(t["charge_h"]/t["objective_h"] for t in totals) if totals else None,
                         paired_mean_travel_h=mean(t["travel_h"] for t in totals) if totals else None,
                         paired_direct_order_conflicts=sum(p["direct_order_range_conflicts"] for p in completed),
                         paired_charged_routes=sum(p["charged_routes"] for p in completed))
    with new(output,"summary.jsonl") as stream:
        write(stream,dict(evaluated=len(evaluated),paired_covers=len(both),**modes))


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    run(args.output)
