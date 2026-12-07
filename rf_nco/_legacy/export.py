"""Export a concrete hybrid solution as DIMACS E-VRP-NL XML."""

from __future__ import annotations

import math
from pathlib import Path
import xml.etree.ElementTree as ET

from .charging import RoutePlan, check_solution
from .data import Instance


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
