"""Pre-evaluation move features and group-compatible ranking outputs."""

from math import fsum, isfinite

import numpy as np

from evrp_v2.classical import IMPROVEMENT_H


KINDS = ("eliminate", "inter_relocate", "inter_swap", "inter_two_opt",
         "intra_relocate", "intra_swap", "intra_two_opt", "split")
GEOMETRY = (
    *[f"move_{kind}" for kind in KINDS],
    "old_routes", "new_routes", "customers", "longest_new_route", "direct_delta_h",
    "old_direct_h", "new_direct_h", "longest_direct_h", "n_customers",
)
PHYSICS = (
    "analytical_priority_h", "lower_delta_h", "tightest_bound_slack_h",
    "maximum_energy_over_capacity", "old_energy_over_capacity", "deficit_over_capacity",
    "total_station_detour_h", "no_single_station_access", "current_charge_h",
    "current_charging_stops", "current_duration_h", "battery_kwh", "route_limit_h",
    "station_fraction", "fastest_station_c_rate", "slowest_station_tail_c_rate",
)
FEATURES = GEOMETRY + PHYSICS


class MoveFeatures:
    """The only exact inputs are the already validated incumbent route plans."""

    def __init__(self, bounds, state):
        self.bounds = bounds
        self.state = state
        instance = bounds.instance
        self.capacity = instance.battery_wh
        self.route_limit = instance.max_route_hours
        self.incumbent_bounds = [bounds.measure(route) for route in state.routes]
        self.charging = []
        for plan, bound in zip(state.plans, self.incumbent_bounds, strict=True):
            stops = plan.stops
            concrete_travel = fsum(instance.travel_hours[a[0]][b[0]] for a, b in zip(stops, stops[1:]))
            self.charging.append((max(0.0, plan.duration_hours - concrete_travel - bound.service_h),
                                  sum(node in bounds.power_by_station for node, _ in stops)))
        tails = []
        for station in instance.stations:
            curve = instance.curves[instance.nodes[station].station_type]
            tails.append((curve.energies[-1] - curve.energies[-2]) / (curve.times[-1] - curve.times[-2]))
        self.scenario = (self.capacity / 1000, self.route_limit,
                         len(instance.stations) / len(instance.customers),
                         bounds.max_power / self.capacity, min(tails, default=0.0) / self.capacity)

    def row(self, item, *, geometry_only=False):
        move, new = item.move, item.bound
        old = [self.incumbent_bounds[i] for i in move.affected]
        old_direct = fsum(b.travel_h for b in old)
        new_direct = fsum(b.travel_h for b in new)
        lengths = tuple(map(len, move.routes))
        core = tuple(float(move.kind == kind) for kind in KINDS) + (
            len(old), len(new), sum(lengths), max(lengths, default=0),
            new_direct - old_direct, old_direct, new_direct,
            max((b.travel_h for b in new), default=0.0), len(self.bounds.instance.customers),
        )
        if geometry_only:
            return core
        lower = [min(2 * self.route_limit, b.lower_h) for b in new]
        charge = [self.charging[i] for i in move.affected]
        return core + (
            min(4 * self.route_limit, item.priority), fsum(lower) - item.old_h,
            self.route_limit - max(lower, default=0.0),
            max((b.energy_wh for b in new), default=0.0) / self.capacity,
            fsum(b.energy_wh for b in old) / self.capacity,
            fsum(b.deficit_wh for b in new) / self.capacity,
            fsum(min(self.route_limit, b.station_detour_h) for b in new),
            float(any(not isfinite(b.station_detour_h) for b in new)),
            fsum(h for h, _ in charge), sum(n for _, n in charge), item.old_h,
            *self.scenario,
        )


def outcomes(status, delta):
    """Feasible, joint feasible-and-improving and positive gain targets."""
    if status == "INFEASIBLE":
        return 0.0, 0.0, 0.0
    if status == "FEASIBLE":
        gain = -delta if delta < -IMPROVEMENT_H else 0.0
        return 1.0, float(gain > 0), gain
    return None


def rank_matrix(builder, items, geometry_only):
    return np.asarray([builder.row(item, geometry_only=geometry_only) for item in items],
                      dtype=np.float32)
