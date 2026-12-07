"""Shared offline construction state for a finite fleet and an exact open route."""

from collections import Counter
from dataclasses import dataclass
from math import fsum
from time import perf_counter

from .charging import FixedOrderResult, Status
from .frontier import Frontier, FrontierEngine
from .validate import TIME_TOL_H, InvalidPlan, validate_solution


CLOSE = 0


@dataclass(frozen=True, slots=True)
class State:
    unserved: frozenset[int]
    closed: tuple
    closed_h: float
    frontier: Frontier
    cap_kg: float
    vehicles_left: int
    closure: FixedOrderResult | None = None

    @property
    def terminal(self):
        return not self.unserved and not self.frontier.order


@dataclass(frozen=True, slots=True)
class Step:
    status: Status
    state: State | None = None
    reason: str = ""


class Environment:
    def __init__(self, instance, *, engine=None):
        self.i = instance
        self.engine = engine or FrontierEngine(instance, cache_capacity=384)
        self.counters = Counter()

    def initial(self):
        i = self.i
        return State(frozenset(i.customers), (), 0.0, self.engine.initial_frontier(), i.payload_kg,
                     i.fleet_limit or len(i.customers))

    def deadline_load_allows_completion(self, state):
        """Check a necessary capacity bound on customers forced onto later vehicles."""
        if not state.frontier.order or not state.unserved:
            return True
        i = self.i
        elapsed = state.frontier.minimum_time(0.0)
        direct = i.travel_h[state.frontier.order[-1]]
        outside = []
        for j in state.unserved:
            node = i.nodes[j]
            a, b = node.window_h or (0.0, i.horizon_h)
            start = max(a, elapsed+direct[j])
            if (node.demand_kg > state.cap_kg+1e-9 or start > b+TIME_TOL_H
                    or start+node.service_h+i.travel_h[j][0] > i.horizon_h+TIME_TOL_H):
                if state.vehicles_left == 1:
                    return False
                outside.append(node.demand_kg)
        return fsum(outside) <= (state.vehicles_left-1)*i.payload_kg+1e-9

    def actions(self, state):
        if state.terminal or state.vehicles_left == 0:
            return ()
        i = self.i
        total = fsum(i.nodes[j].demand_kg for j in state.unserved)
        spare = (state.vehicles_left - 1)*i.payload_kg
        if total > spare + state.cap_kg + 1e-9:
            return ()
        source = state.frontier.order[-1] if state.frontier.order else 0
        elapsed = state.frontier.minimum_time(0.0)
        actions = []
        for j in sorted(state.unserved):
            node = i.nodes[j]
            if node.demand_kg > state.cap_kg + 1e-9:
                continue
            a, b = node.window_h or (0.0, i.horizon_h)
            start = max(a, elapsed+i.travel_h[source][j])
            if start <= b+TIME_TOL_H and start+node.service_h+i.travel_h[j][0] <= i.horizon_h+TIME_TOL_H:
                actions.append(j)
        if state.closure is not None and (not state.unserved or
                                         (state.vehicles_left > 1 and total <= spare + 1e-9)):
            actions.append(CLOSE)
        return tuple(actions)

    def transition(self, state, action, *, deadline=None, eligible=None):
        if deadline is not None and perf_counter() >= deadline:
            return Step(Status.TIMEOUT, reason="Construction budget exhausted")
        if action not in (self.actions(state) if eligible is None else eligible):
            return Step(Status.PROVEN_INFEASIBLE, reason="Necessary action constraint")
        self.counters["attempts"] += 1
        if action == CLOSE:
            self.counters["accepted_closes"] += 1
            closure = state.closure
            closed = (*state.closed, closure.stops)
            value = state.closed_h+closure.duration_h+self.i.vehicle_cost_h
            next_state = State(state.unserved, closed, value, self.engine.initial_frontier(),
                               self.i.payload_kg, state.vehicles_left-1)
            if next_state.terminal:
                try:
                    check = validate_solution(self.i, closed)
                except InvalidPlan as error:
                    return Step(Status.ERROR, reason=str(error))
                if abs(value-check.objective_h) > TIME_TOL_H:
                    return Step(Status.ERROR, reason="Complete objective differs from independent simulation")
            return Step(Status.FEASIBLE, next_state)
        self.counters["extends"] += 1
        result = self.engine.extend(state.frontier, action, deadline=deadline)
        self.counters["cache_hits"] += int(result.counters.cache_hit)
        self.counters["peak_pieces"] = max(self.counters["peak_pieces"], result.counters.peak_pieces)
        if result.status != Status.FEASIBLE:
            return Step(result.status, reason=result.reason)
        self.counters["closes"] += 1
        closure = self.engine.close(result.frontier, deadline=deadline)
        if closure.status != Status.FEASIBLE:
            return Step(closure.status, reason=closure.reason)
        spare = self.i.payload_kg - fsum(self.i.nodes[j].demand_kg for j in result.frontier.order)
        return Step(Status.FEASIBLE, State(state.unserved - {action}, state.closed, state.closed_h,
                                          result.frontier, spare, state.vehicles_left, closure))
