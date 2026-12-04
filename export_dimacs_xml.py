"""Export a concrete hybrid solution as DIMACS E-VRP-NL XML."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import platform
import time
import xml.etree.ElementTree as ET

from charging import RoutePlan, check_solution
from data import Instance, instance_files, parse_instance


def export_solution_xml(
    instance: Instance,
    plans: list[RoutePlan],
    solver: str,
    output: Path,
    *,
    cpu_time_ms: int,
    cpu_ghz: float,
    cores: int,
    ram_gb: float,
    operating_system: str,
) -> None:
    valid, reason = check_solution(instance, plans)
    if not valid:
        raise ValueError(f"Cannot export an invalid solution: {reason}")
    if (cpu_time_ms < 0 or cores <= 0 or not operating_system
            or any(not math.isfinite(value) or value <= 0 for value in (cpu_ghz, ram_gb))):
        raise ValueError("DIMACS requires measured runtime and machine metadata")
    root = ET.Element("solution", instance=instance.name, solver=solver, optimal="false")
    for route_id, plan in enumerate(plans):
        route = ET.SubElement(root, "route", id=str(route_id))
        for node, amount in plan.stops:
            kind = instance.nodes[node].kind
            if kind == 0:
                ET.SubElement(route, "depot", id=str(node))
            elif kind == 2:
                station = ET.SubElement(route, "station", id=str(node))
                ET.SubElement(station, "wait").text = "0"
                charge = 0.0 if amount is None else max(float(amount), 0.0)
                ET.SubElement(station, "charge").text = repr(charge)
            else:
                ET.SubElement(route, "customer", id=str(node))
    runtime = ET.SubElement(root, "runtime")
    machine = ET.SubElement(runtime, "machine")
    for name, value in (("cpu", cpu_ghz), ("cores", cores), ("ram", ram_gb),
                        ("language", "Python"), ("os", operating_system)):
        ET.SubElement(machine, name).text = str(value)
    ET.SubElement(runtime, "cputime").text = str(cpu_time_ms)
    tree = ET.ElementTree(root)
    ET.indent(tree, space="\t")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as handle:
        tree.write(handle, encoding="UTF-8", xml_declaration=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instance", default="tc0c10s2cf1")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("dataset"))
    parser.add_argument("--cpu-ghz", type=float, required=True, help="host CPU clock in GHz")
    parser.add_argument("--cores", type=int, required=True, help="host physical CPU cores")
    parser.add_argument("--ram-gb", type=float, required=True, help="host installed RAM in GB")
    parser.add_argument("--fair-ls-passes", type=int, default=3)
    parser.add_argument("--fair-ls-budget", type=int, default=4000)
    args = parser.parse_args()
    from train import decode, load_policy

    started = time.process_time()
    path = next(p for p in instance_files(args.data) if p.stem == args.instance)
    instance = parse_instance(path)
    model = load_policy(args.checkpoint)
    result = decode(
        model,
        instance,
        sample=False,
        local_passes=args.fair_ls_passes,
        local_budget=args.fair_ls_budget,
    )
    if not result["feasible"]:
        raise SystemExit(result["reason"])
    export_solution_xml(
        instance,
        result["plans"],
        "HAT-EVRP-NL hybrid",
        args.output,
        cpu_time_ms=round((time.process_time() - started) * 1000),
        cpu_ghz=args.cpu_ghz,
        cores=args.cores,
        ram_gb=args.ram_gb,
        operating_system=platform.platform(),
    )
    print(f"Wrote {args.output}; objective={result['objective']:.6f} h")


if __name__ == "__main__":
    main()
