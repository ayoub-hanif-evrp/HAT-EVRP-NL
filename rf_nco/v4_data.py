"""Limited-fleet, windowed synthetic scenarios and benchmark projections."""

from dataclasses import replace
from hashlib import sha256
from itertools import product
from math import atan2, ceil, fsum
import random

from .charging import FixedOrderReference, Status
from .generate import Case, materialize
from .instance import Curve, Euclidean, Instance, Kind, Node
from .validate import InvalidPlan, validate_route, validate_solution


def descriptors(split, config):
    rule = config["splits"][split]
    factorial = config["factorial"]
    cells = tuple(product(factorial["windows"], factorial["fleet"], factorial["energy"]))
    sizes = rule["sizes"]
    main = rule.get("primary_count", 0)
    for i in range(rule["count"]):
        group = i if i < main else i - main
        size = sizes[group % len(sizes)]
        position = group // len(sizes)
        options = cells if not main else tuple(cell for cell in cells if cell != ("tight", "tight", "high"))
        if i < main:
            windows, fleet, energy = "tight", "tight", "high"
        else:
            windows, fleet, energy = options[position % len(options)]
            if position % factorial["no_charge_every"] == factorial["no_charge_every"]-1:
                energy = "no_charge"
        yield dict(id=f"v4-{split}-{rule['seed']+i}", split=split, seed=rule["seed"]+i, size=size,
                   windows=windows, fleet=fleet, energy=energy, index=i, locked=rule.get("locked", False),
                   primary=(windows, fleet, energy) == ("tight", "tight", "high"))


def geometry(row, attempt, protocol, foundation):
    source, options = row["energy"], protocol["construction"]
    raw_regime = {"ordinary": "low", "high": "high", "no_charge": "no_charge"}[source]
    templates = foundation["regimes"]
    if source != "no_charge":
        templates = {**templates, raw_regime: {**templates[raw_regime], "span_to_range": options[f"nondimensional_span_{source}"]}}
    family = "held_out" if row["split"] == "scaling" else "regional" if source == "high" or row["index"] % 2 else "urban"
    case = Case(row["split"], row["size"], raw_regime, row["index"], row["seed"], family, row["locked"])
    instance, draw = materialize(case, attempt, foundation | {"regimes": templates})
    max_stops = options["nominal_customers_per_route"][row["fleet"]]
    fraction = options["nominal_payload_fraction"][row["fleet"]]
    load = fsum(instance.nodes[n].demand_kg for n in instance.customers)
    cap = min(row["size"], max(1, ceil(load/(instance.payload_kg*fraction)), ceil(row["size"]/max_stops)))
    return replace(instance, name=row["id"], mode="v4_synthetic", fleet_limit=cap), draw


def _groups(instance, candidate, rng):
    depot = instance.nodes[0]
    rotation = rng.uniform(-3.14, 3.14)
    pending = sorted(instance.customers, key=lambda j: ((atan2(instance.nodes[j].y_km-depot.y_km,
                                                               instance.nodes[j].x_km-depot.x_km)-rotation) % 6.283185307, j))
    if candidate % 3 == 2:
        j = rng.choice(pending)
        chain = [j]
        pending.remove(j)
        while pending:
            j = min(pending, key=lambda k: (instance.travel_h[j][k], k))
            chain.append(j)
            pending.remove(j)
        pending = chain
    for remaining_routes in range(instance.fleet_limit, 0, -1):
        count = ceil(len(pending) / remaining_routes)
        group, pending = pending[:count], pending[count:]
        if not group:
            continue
        if candidate % 3 == 0:
            j = 0
            order = []
            while group:
                j = min(group, key=lambda k: (instance.travel_h[j][k], k))
                order.append(j)
                group.remove(j)
            group = order
        elif candidate % 3 == 1:
            group.reverse()
        yield tuple(group)


def certificate(instance, row, draw, protocol):
    """Construct, then forward-check, one K-limited cover before assigning windows."""
    oracle = FixedOrderReference(instance)
    rng = random.Random(draw ^ 0x329F81)
    for candidate in range(protocol["construction"]["cover_orders_per_draw"]):
        plans = []
        for order in _groups(instance, candidate, rng):
            result = oracle.solve(order)
            if result.status != Status.FEASIBLE:
                break
            plans.append(result.stops)
        else:
            try:
                validate_solution(instance, plans)
            except InvalidPlan:
                continue
            slack = protocol["construction"]["slack_h_each_side"][row["windows"]]
            fraction = protocol["construction"]["fraction_with_windows"]
            windows = {}
            for route in plans:
                checked = validate_route(instance, route)
                for stop, t in zip(route, checked.arrival_h, strict=True):
                    if instance.nodes[stop.node].kind == Kind.CUSTOMER and rng.random() < fraction:
                        windows[stop.node] = (max(0.0, t - rng.uniform(*slack)), min(instance.horizon_h, t + rng.uniform(*slack)))
            ready = with_windows(instance, windows)
            validate_solution(ready, plans)
            return ready, plans, candidate, windows
    return None


def with_windows(instance, windows):
    return replace(instance, nodes=tuple(replace(node, window_h=windows.get(i)) for i, node in enumerate(instance.nodes)))


def restore(row, protocol, foundation):
    base, _ = geometry(row, row["attempt"], protocol, foundation)
    instance = with_windows(base, {int(j): limits for j, limits in row["window_h"].items()})
    if instance.fingerprint() != row["sha256"]:
        raise ValueError(f"Instance manifest drifted: {row['id']}")
    return instance


def stress_windows(instance, row, config):
    rng = random.Random(row["seed"])
    narrow = config["construction"]["stress_window_shrink"]
    return {j: (max(0, t-narrow), min(instance.horizon_h, t+narrow)) for j in instance.customers
            for t in (rng.uniform(0, instance.horizon_h),)}


def benchmark(path, size, settings):
    """Read a Goeke source and map its time and distance jointly onto a fixed shift."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    nodes = []
    fields = {}
    for line in lines[1:]:
        cols = line.split()
        if len(cols) == 8 and cols[1] in ("d", "c", "f"):
            nodes.append((cols[0], cols[1], *map(float, cols[2:])))
        elif "/" in line:
            fields[cols[0]] = float(line.split("/")[1])
    (_, _, dx, dy, _, _, horizon, _) = next(n for n in nodes if n[1] == "d")
    factor = settings["source_scale_h"] / horizon
    speed, battery = settings["speed_kmph"], settings["battery_kwh"]
    payload = fields["C"]
    consumption = battery * fields["r"] / (fields["Q"] * factor * speed)
    raw_customers = [n for n in nodes if n[1] == "c"][:size]
    facility = {(dx, dy)} | {(x, y) for _, _, x, y, *_ in raw_customers}
    out = [Node(Kind.DEPOT, dx*factor*speed, dy*factor*speed)]
    out += [Node(Kind.CUSTOMER, x*factor*speed, y*factor*speed, demand, service*factor,
                 window_h=(a*factor, b*factor)) for _, _, x, y, demand, a, b, service in raw_customers]
    for index, (_, _, x, y, *_) in enumerate(n for n in nodes if n[1] == "f"):
        # A station exactly on the depot/customer would violate the declared positive arc model.
        if (x, y) in facility:
            continue
        facility.add((x, y))
        full_h = fields["g"] * fields["Q"] * factor * (0.90, 1.0, 1.20)[index % 3]
        curve = Curve((0.0, 0.40*battery, 0.75*battery, battery), (0.0, 0.22*full_h, 0.49*full_h, full_h))
        out.append(Node(Kind.STATION, x*factor*speed, y*factor*speed, curve=curve))
    capacity_based = ceil(fsum(n.demand_kg for n in out)/(0.70*payload))
    k = min(len(raw_customers), max(1, capacity_based, ceil(len(raw_customers)/5)))
    instance = Instance.from_points(f"v4-goeke-nl-{path.stem}-n{size}", out, physics=Euclidean(speed, consumption),
                                    battery_kwh=battery, payload_kg=payload, horizon_h=settings["source_scale_h"],
                                    mode="v4_goeke_derived", fleet_limit=k)
    return instance, sha256(path.read_bytes()).hexdigest()
