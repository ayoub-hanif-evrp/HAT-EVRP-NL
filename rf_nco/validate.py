"""Independent forward simulation of concrete capacitated routes."""

from dataclasses import dataclass
from math import fsum, isfinite

from .instance import Instance, Kind


TIME_TOL_H = 1e-7
ENERGY_TOL_KWH = 1e-10


class InvalidPlan(ValueError):
    """A submitted concrete schedule violates the physical or coverage contract."""


@dataclass(frozen=True, slots=True)
class Stop:
    node: int
    charge_kwh: float = 0.0


@dataclass(frozen=True, slots=True)
class RouteCheck:
    customers: tuple[int, ...]
    payload_kg: float
    travel_h: float
    service_h: float
    charge_h: float
    departure_kwh: tuple[float, ...]
    wait_h: float = 0.0
    arrival_h: tuple[float, ...] = ()
    departure_h: tuple[float, ...] = ()
    arrival_kwh: tuple[float, ...] = ()

    @property
    def duration_h(self):
        return fsum((self.travel_h, self.service_h, self.charge_h, self.wait_h))


@dataclass(frozen=True, slots=True)
class SolutionCheck:
    routes: tuple[RouteCheck, ...]
    travel_h: float
    service_h: float
    charge_h: float
    duration_h: float
    vehicle_cost_h: float
    objective_h: float
    literature_h: float | None
    wait_h: float = 0.0


def _simulate(instance, stops, order, *, closed):
    stops = tuple(stops)
    if closed and (len(stops) < 3 or stops[0].node != 0 or stops[-1].node != 0):
        raise InvalidPlan("A nonempty route must start and end at depot 0")
    if not closed and (len(stops) < 2 or stops[0].node != 0):
        raise InvalidPlan("A nonempty prefix must start at depot 0")
    soc = instance.battery_kwh
    travel, service, charging, departures, customers = [], [], [], [], []
    waiting, arrival_h, departure_h, arrival_kwh = [], [], [], []
    elapsed = 0.0
    for i, stop in enumerate(stops):
        node = stop.node
        if type(node) is not int or not 0 <= node < len(instance.nodes):
            raise InvalidPlan(f"Unknown node {node}")
        point = instance.nodes[node]
        if point.kind == Kind.DEPOT and i != 0 and not (closed and i == len(stops) - 1):
            raise InvalidPlan("Interior depot visit")
        if not closed and i == len(stops) - 1 and point.kind != Kind.CUSTOMER:
            raise InvalidPlan("An open prefix must end at its last customer")
        quantity = stop.charge_kwh
        if not isfinite(quantity) or quantity < 0 or (quantity != 0 and point.kind != Kind.STATION):
            raise InvalidPlan("Charging must be nonnegative, finite, and at a station")
        if i:
            previous = stops[i - 1].node
            travel.append(instance.travel_h[previous][node])
            elapsed += travel[-1]
            soc -= instance.energy_kwh[previous][node]
            if soc < -ENERGY_TOL_KWH:
                raise InvalidPlan(f"Negative arrival charge at node {node}")
            soc = max(0.0, soc)
        arrival_h.append(elapsed)
        arrival_kwh.append(soc)
        if point.kind == Kind.CUSTOMER:
            customers.append(node)
            service.append(point.service_h)
            if point.window_h is not None:
                a, b = point.window_h
                if elapsed > b + TIME_TOL_H:
                    raise InvalidPlan(f"Missed service-start deadline at customer {node}")
                waiting.append(max(0.0, a - elapsed))
                elapsed = max(a, elapsed)
            elapsed += point.service_h
        if quantity:
            charged = soc + quantity
            if charged > instance.battery_kwh + ENERGY_TOL_KWH:
                raise InvalidPlan(f"Battery over capacity at station {node}")
            charged = min(charged, instance.battery_kwh)
            charging.append(point.curve.time_at(charged) - point.curve.time_at(soc))
            elapsed += charging[-1]
            soc = charged
        departures.append(soc)
        departure_h.append(elapsed)
    if not customers or len(customers) != len(set(customers)):
        raise InvalidPlan("A route must serve distinct customers")
    if order is not None and tuple(customers) != tuple(order):
        raise InvalidPlan("Concrete route changes the fixed customer order")
    payload = fsum(instance.nodes[c].demand_kg for c in customers)
    if payload > instance.payload_kg:
        raise InvalidPlan("Payload capacity exceeded")
    checked = RouteCheck(tuple(customers), payload, fsum(travel), fsum(service), fsum(charging), tuple(departures),
                         fsum(waiting), tuple(arrival_h), tuple(departure_h), tuple(arrival_kwh))
    if checked.duration_h > instance.horizon_h + TIME_TOL_H:
        raise InvalidPlan("Route horizon exceeded")
    return checked


def validate_route(instance: Instance, stops, *, order=None):
    return _simulate(instance, stops, order, closed=True)


def validate_prefix(instance: Instance, stops, *, order=None):
    return _simulate(instance, stops, order, closed=False)


def validate_solution(instance: Instance, routes):
    checked = tuple(validate_route(instance, route) for route in routes)
    if instance.fleet_limit is not None and len(checked) > instance.fleet_limit:
        raise InvalidPlan("Fleet limit exceeded")
    covered = sorted(customer for route in checked for customer in route.customers)
    if covered != list(instance.customers):
        raise InvalidPlan("Complete solution must serve every customer exactly once")
    travel = fsum(r.travel_h for r in checked)
    service = fsum(r.service_h for r in checked)
    charge = fsum(r.charge_h for r in checked)
    wait = fsum(r.wait_h for r in checked)
    duration = fsum((travel, service, charge, wait))
    penalty = len(checked) * instance.vehicle_cost_h
    literature = fsum((travel, charge)) if instance.mode == "montoya" else None
    return SolutionCheck(checked, travel, service, charge, duration, penalty, duration + penalty, literature, wait)
