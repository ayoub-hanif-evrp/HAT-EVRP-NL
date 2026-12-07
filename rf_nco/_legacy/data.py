"""Minimal parser for the Montoya et al. E-VRP-NL XML instances."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math
import xml.etree.ElementTree as ET


@dataclass(frozen=True)
class Node:
    id: int
    kind: int  # 0 depot, 1 customer, 2 charging station
    x: float
    y: float
    station_type: str | None = None


@dataclass(frozen=True)
class ChargingCurve:
    station_type: str
    times: tuple[float, ...]
    energies: tuple[float, ...]


def validate_charging_curve(curve: ChargingCurve, battery_wh: float) -> None:
    """Validate cumulative hours as a convex function of energy in Wh."""
    times, energies = curve.times, curve.energies
    if len(times) != len(energies) or len(times) < 2:
        raise ValueError(f"{curve.station_type}: invalid charging breakpoints")
    if not all(math.isfinite(x) for x in (*times, *energies)):
        raise ValueError(f"{curve.station_type}: nonfinite charging breakpoints")
    if times[0] != 0 or energies[0] != 0 or energies[-1] != battery_wh:
        raise ValueError(f"{curve.station_type}: charging curve must span zero to capacity")
    segments = list(zip(times, times[1:], energies, energies[1:]))
    if any(t1 <= t0 or e1 <= e0 for t0, t1, e0, e1 in segments):
        raise ValueError(f"{curve.station_type}: charging breakpoints must strictly increase")
    slopes = [(t1 - t0) / (e1 - e0) for t0, t1, e0, e1 in segments]
    if any(not math.isfinite(m) or m <= 0 or not math.isfinite(1 / m) for m in slopes):
        raise ValueError(f"{curve.station_type}: invalid charging slope")
    if any(b < a and not math.isclose(a, b, rel_tol=1e-12) for a, b in zip(slopes, slopes[1:])):
        raise ValueError(f"{curve.station_type}: cumulative charging time must be convex")


@dataclass
class Instance:
    name: str
    path: Path
    nodes: tuple[Node, ...]
    depot: int
    customers: tuple[int, ...]
    stations: tuple[int, ...]
    service_times: tuple[float, ...]
    speed_kmph: float
    consumption_wh_per_km: float
    battery_wh: float
    max_route_hours: float
    decimals: int
    curves: dict[str, ChargingCurve]
    distances_km: tuple[tuple[float, ...], ...]
    travel_hours: tuple[tuple[float, ...], ...]
    energy_wh: tuple[tuple[float, ...], ...]


def _required_text(parent: ET.Element, path: str) -> str:
    element = parent.find(path)
    if element is None or element.text is None:
        raise ValueError(f"Missing XML field {path}")
    return element.text


def parse_instance(path: str | Path) -> Instance:
    """Parse one benchmark file without modifying or rounding its data."""
    path = Path(path)
    root = ET.parse(path).getroot()
    name = _required_text(root, "./info/name")

    parsed_nodes: list[Node] = []
    for element in root.findall("./network/nodes/node"):
        kind = int(element.attrib["type"])
        station_type = (
            _required_text(element, "./custom/cs_type") if kind == 2 else None
        )
        parsed_nodes.append(
            Node(
                id=int(element.attrib["id"]),
                kind=kind,
                x=float(_required_text(element, "cx")),
                y=float(_required_text(element, "cy")),
                station_type=station_type,
            )
        )
    parsed_nodes.sort(key=lambda node: node.id)
    if [node.id for node in parsed_nodes] != list(range(len(parsed_nodes))):
        raise ValueError(f"{name}: node IDs must be contiguous from zero")
    nodes = tuple(parsed_nodes)
    if any(n.kind not in (0, 1, 2) or not all(map(math.isfinite, (n.x, n.y))) for n in nodes):
        raise ValueError(f"{name}: invalid node kind or coordinates")

    depots = tuple(node.id for node in nodes if node.kind == 0)
    if len(depots) != 1:
        raise ValueError(f"{name}: expected one depot, found {len(depots)}")
    customers = tuple(node.id for node in nodes if node.kind == 1)
    stations = tuple(node.id for node in nodes if node.kind == 2)

    vehicle = root.find("./fleet/vehicle_profile")
    if vehicle is None:
        raise ValueError(f"{name}: missing vehicle profile")
    speed = float(_required_text(vehicle, "speed_factor"))
    consumption = float(_required_text(vehicle, "./custom/consumption_rate"))
    battery = float(_required_text(vehicle, "./custom/battery_capacity"))
    max_route = float(_required_text(vehicle, "max_travel_time"))
    if any(not math.isfinite(v) or v <= 0 for v in (speed, consumption, battery, max_route)):
        raise ValueError(f"{name}: speed, consumption, capacity and duration must be finite and positive")

    curves: dict[str, ChargingCurve] = {}
    for function in vehicle.findall("./custom/charging_functions/function"):
        station_type = function.attrib["cs_type"]
        points = [
            (
                float(_required_text(point, "charging_time")),
                float(_required_text(point, "battery_level")),
            )
            for point in function.findall("breakpoint")
        ]
        if len(points) < 2 or station_type in curves:
            raise ValueError(f"{name}: missing breakpoints or duplicate curve {station_type}")
        times, energies = zip(*points)
        curve = ChargingCurve(station_type, times, energies)
        validate_charging_curve(curve, battery)
        curves[station_type] = curve

    for station in stations:
        station_type = nodes[station].station_type
        if station_type not in curves:
            raise ValueError(f"{name}: station {station} has no matching curve")

    service_times = [0.0] * len(nodes)
    requested = set()
    for request in root.findall("./requests/request"):
        node_id = int(request.attrib["node"])
        value = float(_required_text(request, "service_time"))
        if node_id not in customers or node_id in requested or not math.isfinite(value) or value < 0:
            raise ValueError(f"{name}: invalid request or service time at node {node_id}")
        requested.add(node_id)
        service_times[node_id] = value

    distances: list[tuple[float, ...]] = []
    travel: list[tuple[float, ...]] = []
    energy: list[tuple[float, ...]] = []
    for source in nodes:
        distance_row = tuple(
            math.hypot(source.x - target.x, source.y - target.y)
            for target in nodes
        )
        distances.append(distance_row)
        travel.append(tuple(distance / speed for distance in distance_row))
        energy.append(tuple(distance * consumption for distance in distance_row))

    return Instance(
        name=name,
        path=path,
        nodes=nodes,
        depot=depots[0],
        customers=customers,
        stations=stations,
        service_times=tuple(service_times),
        speed_kmph=speed,
        consumption_wh_per_km=consumption,
        battery_wh=battery,
        max_route_hours=max_route,
        decimals=int(_required_text(root, "./network/decimals")),
        curves=curves,
        distances_km=tuple(distances),
        travel_hours=tuple(travel),
        energy_wh=tuple(energy),
    )


def instance_files(data_dir: str | Path) -> list[Path]:
    return sorted(Path(data_dir).rglob("*.xml"))
