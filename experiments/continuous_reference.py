"""Small-case reference by explicit station walks and charging polytope vertices."""

from dataclasses import dataclass
from fractions import Fraction
from math import fsum, inf
from time import perf_counter


@dataclass(frozen=True, slots=True)
class Reference:
    duration_h: float
    complete: bool
    walks: int


def _curve_time(knots, q):
    for ((a, u), (b, v)) in zip(knots, knots[1:]):
        if q <= b:
            return u + (v - u) * (q - a) / (b - a)
    raise ValueError("Reference evaluated beyond capacity")


def walk_charge(battery, visits, travelled_energy, threshold, zero, numerical_slack):
    """Minimize charge duration for one concrete walk and terminal SOC lower bound."""
    need = max(zero, travelled_energy + threshold - battery)
    if not visits:
        return zero if need <= numerical_slack else inf
    vertices = {zero, need}
    for travelled, curve in visits:
        vertices.update(travelled - battery + energy for energy, _ in curve)
    levels = sorted(q for q in vertices if q >= zero)
    costs = {zero: zero}
    for index, (travelled, curve) in enumerate(visits):
        next_energy = visits[index + 1][0] if index + 1 < len(visits) else travelled_energy + threshold
        minimum = max(zero, next_energy - battery)
        successors = {}
        for before, cost in costs.items():
            arrival = battery - travelled + before
            if not -numerical_slack <= arrival <= battery + numerical_slack:
                continue
            arrival = min(battery, max(zero, arrival))
            incoming_time = _curve_time(curve, arrival)
            for level in levels:
                if level + numerical_slack < max(before, minimum):
                    continue
                if level > travelled + numerical_slack:
                    break
                departure = min(battery, max(arrival, battery - travelled + level))
                time = cost + _curve_time(curve, departure) - incoming_time
                successors[level] = min(successors.get(level, inf), time)
        costs = successors
    return min(costs.values(), default=inf)


def solve(instance, order, *, close=False, threshold=0.0, exact_rational=False, horizon_slack=0.0, deadline=None):
    """Enumerate all horizon-feasible station walks, without production dominance."""
    order = tuple(order)
    if not order or len(order) != len(set(order)) or not set(order) <= set(instance.customers):
        raise ValueError("Expected a nonempty order of distinct customers")
    if not 0 <= threshold <= instance.battery_kwh:
        raise ValueError("Invalid terminal threshold")
    if fsum(instance.nodes[c].demand_kg for c in order) > instance.payload_kg:
        return Reference(inf, True, 0)
    if exact_rational:
        cast = lambda value: Fraction(str(value))
        epsilon = Fraction(0)
    else:
        cast = float
        epsilon = 1e-12
    zero = cast(0)
    terminal = cast(threshold)
    battery = cast(instance.battery_kwh)
    horizon = cast(instance.horizon_h) + cast(horizon_slack)
    time = tuple(tuple(map(cast, row)) for row in instance.travel_h)
    energy = tuple(tuple(map(cast, row)) for row in instance.energy_kwh)
    charger = {s: tuple(zip(map(cast, instance.nodes[s].curve.energy_kwh),
                            map(cast, instance.nodes[s].curve.cumulative_h))) for s in instance.stations}
    required = (*order, 0) if close else order
    service = sum((cast(instance.nodes[c].service_h) for c in order), zero)
    tail = [zero] * (len(required) + 1)
    for index in range(len(required) - 2, -1, -1):
        tail[index] = time[required[index]][required[index + 1]] + tail[index + 1]
    best, complete, count = inf, True, 0
    stack = [(0, 0, zero, zero, zero, ())]
    while stack:
        if deadline is not None and perf_counter() >= deadline:
            complete = False
            break
        node, index, moving_time, spent_energy, last_station_energy, visits = stack.pop()
        mandatory = required[index]
        if moving_time + time[node][mandatory] + tail[index] + service > min(best, horizon) + epsilon:
            continue
        for following in (*instance.stations, mandatory):
            if following == node:
                continue
            new_time = moving_time + time[node][following]
            new_energy = spent_energy + energy[node][following]
            if new_time + service > min(best, horizon) + epsilon or new_energy - last_station_energy > battery + epsilon:
                continue
            if following != mandatory:
                stack.append((following, index, new_time, new_energy, new_energy,
                              (*visits, (new_energy, charger[following]))))
            elif index + 1 < len(required):
                stack.append((following, index + 1, new_time, new_energy, last_station_energy, visits))
            else:
                count += 1
                charging = walk_charge(battery, visits, new_energy, terminal, zero, epsilon)
                duration = new_time + service + charging
                if duration <= horizon + epsilon:
                    best = min(best, duration)
    return Reference(float(best), complete, count)
