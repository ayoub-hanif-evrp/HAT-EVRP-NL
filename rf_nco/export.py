"""Export a checked original Montoya solution in the DIMACS convention."""

from pathlib import Path

from ._legacy.charging import RoutePlan
from ._legacy.export import export_solution_xml
from .charging import legacy_view
from .instance import Kind
from .validate import validate_solution


def export_montoya_solution(instance, routes, destination, *, solver, cpu_time_ms, cpu_ghz, cores, ram_gb, operating_system):
    if instance.mode != "montoya":
        raise ValueError("Only original Montoya routes can be exported as DIMACS submissions")
    routes = tuple(tuple(route) for route in routes)
    checked = validate_solution(instance, routes)
    plans = [RoutePlan(True, measured.duration_h, tuple(
        (stop.node, stop.charge_kwh * 1000 if instance.nodes[stop.node].kind == Kind.STATION else None)
        for stop in route)) for route, measured in zip(routes, checked.routes, strict=True)]
    export_solution_xml(legacy_view(instance), plans, solver, Path(destination),
                        cpu_time_ms=cpu_time_ms, cpu_ghz=cpu_ghz, cores=cores,
                        ram_gb=ram_gb, operating_system=operating_system)
    return checked
