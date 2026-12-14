"""Enumerate first neighborhoods of a three-route nonlinear charging fixture."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import chain
import json
from math import fsum
from pathlib import Path
from time import perf_counter

from experiments.rl_benchmark import check_checkpoints
from rf_nco.charging import Status
from rf_nco.frontier import FrontierEngine
from rf_nco.instance import Curve, Euclidean, Instance, Kind, Node
from rf_nco.montoya_pricing import Route
from rf_nco.rl_v2.chains import Chain, Move
from rf_nco.validate import validate_solution


def fixture():
    points = ((10, 0), (10, 1), (-5, 8), (-6, 8), (-5, -8), (-6, -8))
    stations = ((10.3, .4), (-5.4, 8.3), (-5.4, -8.3))
    curve = Curve((0, 10, 19), (0, .15, .70))
    nodes = (Node(Kind.DEPOT, 0, 0),
             *(Node(Kind.CUSTOMER, x, y, service_h=2.6) for x, y in points),
             *(Node(Kind.STATION, x, y, curve=curve) for x, y in stations))
    return Instance.from_points('ejection-enumeration-pwl', nodes, physics=Euclidean(40, 1),
                                battery_kwh=19., payload_kg=1., horizon_h=7.6,
                                vehicle_cost_h=0., mode='montoya')


def complete_orders(draft, output):
    if draft.pending is None:
        canonical = tuple(sorted(o for o in draft.orders if o))
        output[len(draft.recipients)].add(canonical)
        return
    for r, target in enumerate(draft.orders):
        if r in draft.recipients or (r == draft.source and not draft.recipients):
            continue
        eject = (None,)
        if r != draft.source and len(draft.recipients) + 1 < draft.max_moves:
            eject = (*eject, *(j for j in target if j not in draft.moved))
        for customer in eject:
            for at in range(len(target) + 1 - int(customer is not None)):
                complete_orders(draft.move(Move(r, at, customer)), output)


def enumerate_fixture(output):
    start = perf_counter()
    instance = fixture()
    oracle = FrontierEngine(instance)
    prices = {}

    def price(order):
        if order not in prices:
            result = oracle.solve(order, deadline=perf_counter() + 5.)
            if result.status not in (Status.FEASIBLE, Status.PROVEN_INFEASIBLE):
                raise RuntimeError(f'Exhaustive fixture pricing unresolved for {order}: {result.status}')
            if result.status == Status.FEASIBLE:
                cost = result.duration_h - fsum(instance.nodes[j].service_h for j in order)
                prices[order] = Route(order, cost, result.stops)
            else:
                prices[order] = None
        return prices[order]

    route_orders = ((1, 3), (4, 5), (6, 2))
    original = tuple(price(order) for order in route_orders)
    first = validate_solution(instance, [route.stops for route in original])
    candidates = defaultdict(set)
    for i, route in enumerate(original):
        for customer in route.order:
            complete_orders(Chain.open(original, i, customer, max_moves=3), candidates)
    by_depth = []
    for length, orders in sorted(candidates.items()):
        feasible = 0
        best = None
        for cover in sorted(orders):
            if sorted(chain.from_iterable(cover)) != list(instance.customers):
                raise ValueError('Chain enumeration changed customer coverage')
            routes = tuple(price(order) for order in cover)
            if any(route is None for route in routes):
                continue
            check = validate_solution(instance, [route.stops for route in routes])
            feasible += 1
            if best is None or check.literature_h < best['objective_h']:
                best = {'orders': cover, 'objective_h': check.literature_h, 'charging_h': check.charge_h,
                        'schedules': [[(stop.node, stop.charge_kwh) for stop in route.stops] for route in routes]}
        if best is not None:
            witness = dict(best, status='FEASIBLE', time_to_best_s=0., cut_s=1.)
            check_checkpoints(instance, {'checkpoints': [witness]})
            best['independent_wh_objective_h'] = witness['wh_objective_h']
        by_depth.append({'moves': length, 'reachable_closed_orders': len(orders), 'feasible': feasible, 'best': best})
    evidence = {'fingerprint': instance.fingerprint(), 'initial_h': first.literature_h,
                'initial_charge_h': first.charge_h, 'initial_orders': route_orders,
                'outcomes': by_depth, 'exact_distinct_orders': len(prices), 'wall_s': perf_counter() - start,
                'scope': 'Exact within the one-pending-customer neighborhood on the three-route fixture.'}
    with output.open('x', encoding='utf-8') as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    enumerate_fixture(parser.parse_args().output)
