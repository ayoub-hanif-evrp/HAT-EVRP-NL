"""Certify unrestricted fleet reassignment with a route-feasibility separation oracle."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
import json
from math import ceil, inf, isfinite
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_array

from experiments.coordinated_repair import BRF, plan_record, setup
from experiments.coordinated_repair_extended import align
from experiments.v4_stage1 import ROOT, new, read, rows, write
from rf_nco.coordinated_repair import ExactRepair, RepairTimeout, checked_plan
from rf_nco.charging import Status
from rf_nco.validate import TIME_TOL_H, validate_solution
from rf_nco.v4_data import certificate, geometry, restore


class RouteConflicts:
    def __init__(self, instance):
        self.repair = ExactRepair(instance)
        self.results = {}
        self.counts = Counter()

    def route(self, group, deadline):
        group = frozenset(group)
        if not group:
            return ()
        if group in self.results:
            return self.results[group]
        self.counts['route_sets'] += 1

        def search(prefix, pending):
            if perf_counter() >= deadline:
                raise RepairTimeout
            if not pending:
                result = self.repair.price(prefix, deadline)
                return result.stops if result.status == Status.FEASIBLE else None
            ranked = []
            for customer in pending:
                trial = (*prefix, customer)
                bound = self.repair.engine.lower_bound(trial)
                if bound <= self.repair.i.horizon_h + TIME_TOL_H:
                    ranked.append((bound, trial, customer))
            for _, trial, customer in sorted(ranked):
                found = search(trial, pending - {customer})
                if found is not None:
                    return found
            return None

        self.results[group] = search((), group)
        return self.results[group]

    def minimal_conflict(self, group, deadline):
        conflict = frozenset(group)
        for customer in sorted(group):
            reduced = conflict - {customer}
            if self.route(reduced, deadline) is None:
                conflict = reduced
        return conflict


def separate(i, partial, lower, upper, witness, options, *, prior_cuts=()):
    if lower > upper:
        raise ValueError('Unrestricted lower bound exceeds its feasible upper bound')
    started = perf_counter()
    deadline = started + options['wall_s_per_unrestricted_audit']
    customers = tuple(i.customers)
    position = {j: column for column, j in enumerate(customers)}
    origin = {j: r for r, order in enumerate(partial) for j in order}
    k = i.fleet_limit
    oracle = RouteConflicts(i)
    iterations = []
    conflicts = {frozenset((a, b)) for a in customers for b in customers if a > b and
                 min(oracle.repair.engine.lower_bound((a, b)), oracle.repair.engine.lower_bound((b, a)))
                 > i.horizon_h + TIME_TOL_H}
    conflicts.update(map(frozenset, prior_cuts))

    def assignment():
        indices, values, lhs, rhs = [], [], [], []

        def constraint(items, low, high):
            indices.extend((len(rhs), col) for col, _ in items)
            values.extend(val for _, val in items)
            lhs.append(low)
            rhs.append(high)

        for column in range(len(customers)):
            constraint([(column*k+r, 1.) for r in range(k)], 1., 1.)
        for r in range(k):
            constraint([(column*k+r, i.nodes[j].demand_kg) for column, j in enumerate(customers)], -inf, i.payload_kg)
            for cut in sorted(tuple(sorted(c)) for c in conflicts):
                constraint([(position[j]*k+r, 1.) for j in cut], -inf, len(cut)-1.)
        cost = [int(j in origin and r != origin[j]) for j in customers for r in range(k)]
        constraint([(column, val) for column, val in enumerate(cost) if val], lower, upper-1.)
        row, col = np.asarray(indices, dtype=np.int32).T
        matrix = coo_array((values, (row, col)), shape=(len(rhs), len(cost))).tocsc()
        remaining = deadline - perf_counter()
        if remaining <= 0:
            raise RepairTimeout
        return milp(cost, integrality=np.ones(len(cost)), bounds=Bounds(0., 1.),
                    constraints=LinearConstraint(matrix, lhs, rhs), options={'time_limit': remaining})

    while lower < upper:
        try:
            mip = assignment()
            solve = dict(status=int(mip.status), cuts=len(conflicts), dual=None, new_cuts=[])
            iterations.append(solve)
            if mip.status == 2:
                lower = upper
                break
            dual = getattr(mip, 'mip_dual_bound', None)
            if dual is not None and isfinite(dual):
                solve['dual'] = dual
                lower = max(lower, ceil(dual - options['numerical_mip_bound_margin']))
            if mip.x is None:
                break
            slots = np.argmax(mip.x.reshape((len(customers), k)), axis=1)
            groups = tuple(tuple(j for j, slot in zip(customers, slots, strict=True) if slot == r) for r in range(k))
            paths = []
            for group in groups:
                path = oracle.route(group, deadline)
                if path is None:
                    # Record the valid full-set cut even when minimization runs out of time.
                    cut = frozenset(group)
                    if cut in conflicts:
                        raise ValueError('MILP assignment violated a known route conflict')
                    conflicts.add(cut)
                    solve['new_cuts'].append(sorted(cut))
                    minimal = oracle.minimal_conflict(group, deadline)
                    if minimal != cut:
                        conflicts.remove(cut)
                        conflicts.add(minimal)
                        solve['new_cuts'][-1] = sorted(minimal)
                elif path:
                    paths.append(path)
            if not solve['new_cuts']:
                check = validate_solution(i, paths)
                order_iterator = iter(check.routes)
                orders = tuple(next(order_iterator).customers if group else () for group in groups)
                plan = checked_plan(i, orders, paths)
                value = sum(slots[position[j]] != r for j, r in origin.items())
                if lower <= value < upper:
                    upper, witness = int(value), plan_record(plan)
                else:
                    raise ValueError('MILP assignment violated its recorded reassignment bounds')
        except RepairTimeout:
            break
    return dict(lower_bound=lower, upper_bound=upper, exact=lower==upper, witness=witness,
                iterations=iterations, wall_s=perf_counter()-started, **oracle.counts)


def registration_teacher(i, row, protocol, foundation):
    base, seed = geometry(row, row['attempt'], protocol, foundation)
    rebuilt, paths, _, _ = certificate(base, row, seed, protocol)
    records = [[asdict(stop) for stop in path] for path in paths]
    digest = sha256(json.dumps(records, separators=(',', ':')).encode()).hexdigest()
    if digest != row['certificate_sha256'] or rebuilt.fingerprint() != i.fingerprint():
        raise ValueError('Original feasibility certificate did not reproduce')
    value = validate_solution(i, paths)
    return dict(status='FEASIBLE', orders=[r.customers for r in value.routes], routes=records)


def main():
    arg = ArgumentParser(description=__doc__)
    arg.add_argument('--root', type=Path, required=True)
    arg.add_argument('--output', type=Path, required=True)
    arg.add_argument('--shard', type=int, default=0)
    arg.add_argument('--shards', type=int, default=1)
    args = arg.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    _, _, protocol, foundation = setup()
    options = read(ROOT/'configs/coordinated_repair_assignment_audit.json')
    registered = {r['id']: r for r in rows(BRF/'validation_registry/instances.jsonl') if not r['locked']}
    initial = {(r['id'], r['mode']): r for f in args.root.glob('audit_[0-9]/audit.jsonl') for r in rows(f)}
    refined = sorted((r for f in args.root.glob('extended_[0-9]/extended.jsonl') for r in rows(f)),
                     key=lambda r: (r['id'], r['mode']))
    with new(args.output, 'assignment.jsonl') as stream:
        for index, previous in enumerate(refined):
            if index % args.shards != args.shard:
                continue
            registration = registered[previous['id']]
            i = restore(registration, protocol, foundation)
            partial = initial[i.name, previous['mode']]['partial']
            teacher = registration_teacher(i, registration, protocol, foundation)
            old = previous['unrestricted']
            upper, witness = align(i, partial, teacher, retain_order=False)
            saved_upper, saved_witness = old['upper_bound'], old['witness']
            if saved_upper is None or upper < saved_upper:
                saved_upper, saved_witness = upper, plan_record(witness)
            free = separate(i, partial, old['lower_bound'], saved_upper, saved_witness, options)
            anchor = previous['anchored']
            if anchor['minimum'] is None:
                anchor = dict(anchor, lower_bound=max(anchor['lower_bound'], free['lower_bound']))
                if free['witness']:
                    plan = free['witness']
                    compatible = all(tuple(j for j in before if j in after) == tuple(j for j in after if j in before)
                                     for before, after in zip(partial, plan['orders']))
                    if compatible and (anchor['upper_bound'] is None or free['upper_bound'] < anchor['upper_bound']):
                        anchor.update(upper_bound=free['upper_bound'], witness=plan)
                if anchor['lower_bound'] == anchor['upper_bound']:
                    anchor.update(status='OPTIMAL_IN_NEIGHBORHOOD', minimum=anchor['upper_bound'])
            write(stream, dict(id=i.name, mode=previous['mode'], size=previous['size'], unrestricted=free, anchored=anchor))
            stream.flush()


if __name__ == '__main__':
    main()
