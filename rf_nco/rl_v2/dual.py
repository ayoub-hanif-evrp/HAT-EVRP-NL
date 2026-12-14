"""Restricted-master equality duals and exact reduced cost of optional columns."""

from dataclasses import dataclass
from heapq import nsmallest
from math import fsum, isfinite
from time import perf_counter
from warnings import catch_warnings, filterwarnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_array

from ..validate import TIME_TOL_H, validate_route


@dataclass(frozen=True, slots=True)
class MasterDual:
    customers: tuple
    prices_h: tuple
    objective_h: float
    residual: float
    min_reduced_h: float
    columns: int

    def amounts(self):
        return dict(zip(self.customers, self.prices_h, strict=True))


@dataclass(frozen=True, slots=True)
class ColumnMove:
    order: tuple
    customer: int
    exchange: bool
    direct_h: float
    reduced_lower_h: float
    gap_h: float
    dual_h: float


def lp_duals(customers, routes, deadline, *, threads=None):
    """Solve min c*x with A*x=1 and x>=0. Verify the returned dual sign and gap."""
    if deadline - perf_counter() <= .008:
        return None
    ids = {j: i for i, j in enumerate(customers)}
    if len(ids) != len(customers) or not ids or not routes:
        raise ValueError('Restricted master requires distinct customers and feasible columns')
    left, right, costs = [], [], []
    for k, route in enumerate(routes):
        if not route.order or len(set(route.order)) != len(route.order) or not set(route.order) <= ids.keys():
            raise ValueError('A restricted-master column must cover distinct known customers')
        left.extend(ids[j] for j in route.order)
        right.extend([k] * len(route.order))
        costs.append(route.cost)
    A = csc_array((np.ones(len(left)), (left, right)), shape=(len(ids), len(costs)))
    b, c = np.ones(len(ids)), np.array(costs)
    remaining = deadline - perf_counter()
    if remaining <= .008:
        return None
    opts = {'time_limit': .80 * remaining}
    if threads is not None:
        opts['threads'] = threads
    with catch_warnings():
        filterwarnings('ignore', category=OptimizeWarning, message='Unrecognized options detected.*threads')
        result = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method='highs-ds',
                         options=opts)
    if perf_counter() >= deadline or result.status == 1:
        return None
    if not result.success:
        raise RuntimeError(f'Nonoptimal restricted master status {result.status}: {result.message.strip()}')
    x, y = result.x, result.eqlin.marginals
    residual = float(np.max(np.abs(A @ x - b)))
    reduced = float(np.min(c - A.T @ y))
    gap = abs(float(c @ x - b @ y))
    tol = 1e-7
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.min(x) >= -tol and
            residual <= tol and reduced >= -tol and gap <= tol * max(1., abs(result.fun))):
        raise ValueError('Restricted-master primal and dual certificates disagree')
    return MasterDual(tuple(customers), tuple(map(float, y)), float(result.fun), residual, reduced, len(routes))


def pool_duals(state, deadline, worker, cap=1200):
    s = state.search
    if not state.best or perf_counter() >= deadline - .01:
        return None
    share = {j: route.cost / len(route.order) for route in state.best for j in route.order}
    columns = nsmallest(cap, s.pool.columns.values(),
                        key=lambda r: (r.cost - fsum(share[j] for j in r.order)) / len(r.order))
    routes = tuple(dict.fromkeys((*state.best, *columns)))
    return worker.solve_master(s.customers, routes, deadline)


def reduced_cost(order, cost, duals):
    if len(set(order)) != len(order):
        raise ValueError('Reduced cost sums one equality dual per customer')
    return cost - fsum(duals[j] for j in order)


def exact_column(search, order, prices, deadline, *, retain_diversity=False):
    """Screen this completed order, then validate its full physical schedule."""
    if not order or perf_counter() >= deadline:
        return None
    lower = search.p.lower(order)
    if not isfinite(lower) or (not retain_diversity and reduced_cost(order, lower, prices) >= -TIME_TOL_H):
        return None
    route = search.p.price(order, deadline)
    if route is None or perf_counter() >= deadline:
        return None
    checked = validate_route(search.i, route.stops, order=order)
    rc = reduced_cost(order, route.cost, prices)
    if abs(checked.travel_h + checked.charge_h - route.cost) > TIME_TOL_H:
        raise ValueError('Exact dual column objective disagrees with physical replay')
    if perf_counter() >= deadline:
        return None
    if rc >= -TIME_TOL_H and not retain_diversity:
        return None
    return route, rc


def greedy_columns(state, dual, deadline, *, trials=14, max_customers=13):
    """Small dual-conditioned control with a reserved integer diversity quota."""
    search = state.search
    mu = dual.amounts()
    seen = set(search.pool.columns)
    new, negative, diverse = 0, 0, 0
    seeds = sorted(search.customers, key=lambda j: (-mu[j], j))[:trials]
    for k, root in enumerate(seeds):
        if perf_counter() >= deadline:
            break
        order = (root,)
        winner = None
        keep_diversity = k % 5 == 0
        for _ in range(max_customers - 1):
            if perf_counter() >= deadline:
                break
            neighbors = tuple(dict.fromkeys(j for a in (order[0], order[-1])
                                             for j in search.neighbors[a][:12] if j not in order))
            extensions = ((*order[:at], j, *order[at:]) for j in neighbors
                          for at in range(len(order) + 1))
            choice, score = None, float('inf')
            for proposal in extensions:
                if perf_counter() >= deadline:
                    break
                proxy = reduced_cost(proposal, search.p.lower(proposal), mu)
                if proxy < score:
                    choice, score = proposal, proxy
            if choice is None:
                break
            order = choice
            key = sum(1 << j for j in order)
            if key in seen:
                continue
            priced = exact_column(search, order, mu, deadline, retain_diversity=keep_diversity)
            if priced is not None and (winner is None or priced[1] < winner[1]):
                winner = priced
        if winner is not None and perf_counter() < deadline:
            route, rc = winner
            seen.add(sum(1 << j for j in route.order))
            search.pool.add(route)
            new += 1
            negative += int(rc < -TIME_TOL_H)
            diverse += int(rc >= -TIME_TOL_H)
    return {'new': new, 'negative': negative, 'diversity': diverse}


def column_moves(search, order, prices, seen, deadline):
    """A bounded shared append/insert/exchange menu. Each bound belongs to its order."""
    if perf_counter() >= deadline:
        return ()
    neighbors = tuple(dict.fromkeys(j for a in (order[0], order[-1])
                                     for j in search.neighbors[a][:8] if j not in order))
    travel = search.i.travel_h
    moves = []
    for customer in neighbors:
        walk = (0, *order, 0)
        insertion = min(range(len(order)+1), key=lambda at:
                        travel[walk[at]][customer] + travel[customer][walk[at+1]] - travel[walk[at]][walk[at+1]])
        nearest = min(range(len(order)), key=lambda at: travel[order[at]][customer])
        candidates = (
            ((*order, customer), False),
            ((*order[:insertion], customer, *order[insertion:]), False),
            ((*order[:nearest], customer, *order[nearest+1:]), True),
        )
        for proposal, exchanged in dict.fromkeys(candidates):
            if perf_counter() >= deadline:
                return ()
            if proposal in seen:
                continue
            bound = search.p.lower(proposal)
            if not isfinite(bound):
                continue
            direct, _ = search.p.direct(proposal)
            mu = fsum(prices[j] for j in proposal)
            moves.append(ColumnMove(proposal, customer, exchanged, direct, bound - mu,
                                    max(0., bound-search.p.energy_lower(proposal)), mu))
    distinct = {choice.order: choice for choice in moves}
    travel_quota = nsmallest(4, distinct.values(), key=lambda x: (x.direct_h, x.order))
    reduced_quota = nsmallest(6, distinct.values(), key=lambda x: (x.reduced_lower_h, x.order))
    return tuple(dict.fromkeys((*travel_quota, *reduced_quota)))


def sequential_columns(state, dual, deadline, choose, *, retain_intermediate=False):
    search, prices = state.search, dual.amounts()
    existing = set(search.pool.columns)
    root_candidates = sorted(search.customers, key=lambda j: (-prices[j], j))[:5]
    new = negative = diverse = steps = 0
    for index, root in enumerate(root_candidates):
        remaining = deadline - perf_counter()
        if remaining <= .008:
            break
        began = perf_counter()
        slot = remaining / (len(root_candidates) - index)
        provisional_deadline = began + slot
        proposal_deadline = began + .62 * slot
        order = (root,)
        seen = {order}
        completed = {}
        for _ in range(7):
            choices = column_moves(search, order, prices, seen, proposal_deadline)
            if not choices:
                break
            selected = (choose(order, choices) if choose is not None else
                        min(range(len(choices)), key=lambda j: choices[j].reduced_lower_h))
            steps += 1
            if selected is None:
                break
            move = choices[selected]
            order = move.order
            completed[order] = move.reduced_lower_h
            seen.add(order)
        ranked = (sorted(completed, key=completed.__getitem__)[:4] if retain_intermediate else (order,))
        for candidate in ranked:
            key = sum(1 << j for j in candidate)
            if key in existing:
                continue
            valid = exact_column(search, candidate, prices, min(deadline, provisional_deadline),
                                 retain_diversity=(index == 0 and (not retain_intermediate or diverse == 0)))
            if valid is None:
                continue
            route, rc = valid
            existing.add(key)
            search.pool.add(route)
            new += 1
            negative += int(rc < -TIME_TOL_H)
            diverse += int(rc >= -TIME_TOL_H)
    return {'new': new, 'negative': negative, 'diversity': diverse, 'column_steps': steps}
