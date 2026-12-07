"""Original Montoya XML input and explicitly named capacity augmentation."""

from dataclasses import replace
import csv
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import random

from ._legacy.data import parse_instance as parse_wh_xml
from .instance import Curve, Euclidean, Instance, Kind, Node


def parse_montoya(path):
    legacy = parse_wh_xml(path)
    if legacy.depot != 0:
        raise ValueError("Original Montoya depot must be node 0")
    curves = {key: Curve(tuple(q / 1000 for q in c.energies), c.times) for key, c in legacy.curves.items()}
    kinds = (Kind.DEPOT, Kind.CUSTOMER, Kind.STATION)
    nodes = tuple(Node(kinds[n.kind], n.x, n.y, service_h=legacy.service_times[n.id],
                       curve=curves.get(n.station_type)) for n in legacy.nodes)
    physics = Euclidean(legacy.speed_kmph, legacy.consumption_wh_per_km / 1000)
    energy = tuple(tuple(v / 1000 for v in row) for row in legacy.energy_wh)
    return Instance(legacy.name, nodes, legacy.travel_hours, energy, legacy.battery_wh / 1000,
                    1.0, legacy.max_route_hours, 0.0, "montoya", physics)


def montoya_demand_seed(name, namespace):
    return namespace + int(sha256(name.encode()).hexdigest()[:6], 16)


def augment_montoya(instance, seed):
    if instance.mode != "montoya":
        raise ValueError("Capacity augmentation requires an original Montoya instance")
    rng = random.Random(seed)
    nodes = tuple(replace(node, demand_kg=float(rng.randint(20, 150)))
                  if node.kind == Kind.CUSTOMER else node for node in instance.nodes)
    total = sum(node.demand_kg for node in nodes)
    payload = float(max(max(node.demand_kg for node in nodes), 25 * ceil(total / (25 * ceil(len(instance.customers) / 8)))))
    return replace(instance, name=f"v3-montoya-cap-{instance.name}", nodes=nodes,
                   payload_kg=payload, vehicle_cost_h=0.5, mode="montoya_capacity")


def official_files(directory):
    return sorted(Path(directory).glob("*.xml"))


class GeographicProjection:
    """Archived point layouts with new payloads and a fixed vehicle cost."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.design = json.loads((self.directory / "v2_geography_design.json").read_text(encoding="utf-8"))
        calibration = json.loads((self.directory / "v2_geography_calibration.json").read_text(encoding="utf-8"))
        self.calibration = calibration["curve_calibration"]
        with (self.directory / "census_afdc_points.csv").open(encoding="utf-8", newline="") as stream:
            self.points = {(r["territory"], r["kind"], r["source_id"]): (float(r["x_km"]), float(r["y_km"]))
                           for r in csv.DictReader(stream)}

    def layouts(self):
        with (self.directory / "v2_geographic_layouts.jsonl").open(encoding="utf-8") as stream:
            yield from map(json.loads, stream)

    def instance(self, layout, seed):
        rng = random.Random(seed)
        territory = layout["territory"]
        vehicle = layout["vehicle_profile"]
        profile = self.design["vehicle_profiles"][vehicle]
        calibration = self.calibration[vehicle]
        battery = profile["battery_wh"] / 1000
        energy = tuple(battery * fraction for fraction in calibration["fast_soc_knots"])
        curves = {kind: Curve(energy, tuple(t / relative for t in calibration["fast_cumulative_time_h"]))
                  for kind, relative in self.design["station_curves_relative_speed"].items()}

        def point(kind, identifier):
            return self.points[territory, kind, identifier]

        nodes = [Node(Kind.DEPOT, *point("depot", layout["depot_source_id"]))]
        nodes.extend(Node(Kind.CUSTOMER, *point("customer", c), demand_kg=float(rng.randint(18, 105)),
                          service_h=self.design["service_h"]) for c in layout["customer_source_ids"])
        nodes.extend(Node(Kind.STATION, *point("station", s), curve=curves[kind])
                     for s, kind in zip(layout["station_source_ids"], layout["station_types"], strict=True))
        physics = Euclidean(self.design["speed_kmph"], profile["consumption_wh_per_km"] / 1000)
        # These are modeled working payload limits, not manufacturer maxima.
        payload = {"kangoo_45": 520.0, "courier_46": 500.0}[vehicle]
        return Instance.from_points(f"v3-{layout['instance_id'][3:]}", nodes, physics=physics,
                                    battery_kwh=battery, payload_kg=payload,
                                    horizon_h=self.design["horizon_h"], mode="census_afdc_capacity")
