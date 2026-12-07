"""Budgeted shared decoder for the matched routing policies."""

from collections import Counter
from dataclasses import asdict
from time import perf_counter

import torch

from .charging import Status
from .environment import Environment
from .policy import Features
from .validate import validate_solution


def encode(model, features, device):
    return model.encode(torch.as_tensor(features.static, device=device), torch.as_tensor(features.kind, device=device))


@torch.inference_mode()
def decode(instance, model, mode, *, width, expansion_cap, wall_s, keep_states=0, deadline_load_bound=False,
           observer=None):
    started = perf_counter()
    deadline = started + wall_s
    env = Environment(instance)
    features = Features(instance)
    device = next(model.parameters()).device
    embed = encode(model, features, device)
    beam = [(0., env.initial())]
    best = None
    trace, prefixes = [], []
    counters = Counter()
    timings = Counter()
    best_cover = 0
    reason = "action depth exhausted"
    for depth in range(len(instance.customers)+(instance.fleet_limit or len(instance.customers))):
        if perf_counter() >= deadline:
            reason = "wall limit"
            break
        states = [(score, state, env.actions(state)) for score, state in beam]
        active = [(score, state, actions) for score, state, actions in states if actions]
        counters["no_cheap_actions"] += len(states)-len(active)
        if not active:
            if observer is not None:
                observer(depth, states, (), [])
            reason = "no legal cheap action"
            break
        clock = perf_counter()
        observation = features.observe([(state, actions) for _, state, actions in active], mode)
        counters["peak_observation_bytes"] = max(counters["peak_observation_bytes"],
                                                 sum(getattr(observation, f).nbytes for f in observation.__slots__))
        timings["observation_s"] += perf_counter()-clock
        clock = perf_counter()
        logits = model(embed, *observation.tensors(device)).log_softmax(dim=1).cpu().numpy()
        timings["inference_s"] += perf_counter()-clock
        counters["forwards"] += 1
        counters["states_scored"] += len(active)
        counters["actions_masked"] += sum(len(instance.customers)+1-len(actions) for _, _, actions in active)
        successors = {}
        events = [] if observer is not None else None
        for order, (logp, state, actions) in enumerate(active):
            # The slice limits attempts, including failed exact transitions.
            ranked = sorted(actions, key=lambda action: (-logits[order, action], action))[:expansion_cap]
            counters["actions_deferred"] += len(actions)-len(ranked)
            if keep_states and order == 0 and depth in {len(instance.customers)//3, 2*len(instance.customers)//3}:
                prefixes.append((state, tuple(ranked)))
            for action in ranked:
                clock = perf_counter()
                if clock >= deadline:
                    break
                step = env.transition(state, action, deadline=deadline, eligible=actions)
                timings["exact_s"] += perf_counter()-clock
                counters[step.status.value] += 1
                if step.status == Status.ERROR:
                    raise RuntimeError(step.reason)
                if step.status != Status.FEASIBLE:
                    if events is not None:
                        events.append((state, action, step.status.value, step.reason))
                    continue
                nxt = step.state
                best_cover = max(best_cover, len(instance.customers)-len(nxt.unserved))
                if deadline_load_bound and not env.deadline_load_allows_completion(nxt):
                    counters["deadline_load_pruned"] += 1
                    if events is not None:
                        events.append((state, action, "DEADLINE_LOAD_BOUND", "Excluded payload exceeds later fleet capacity"))
                    continue
                if events is not None:
                    events.append((state, action, "FEASIBLE", ""))
                if nxt.terminal:
                    found = perf_counter()
                    if found > deadline:
                        counters["terminal_after_deadline"] += 1
                    elif best is None or nxt.closed_h < best.closed_h:
                        best = nxt
                        trace.append((found-started, best.closed_h))
                    continue
                score = logp+float(logits[order, action])
                key = nxt.closed, nxt.frontier.order
                if key not in successors or score > successors[key][0]:
                    successors[key] = score, nxt
        if not successors:
            if observer is not None:
                observer(depth, states, (), events)
            reason = "wall limit" if perf_counter() >= deadline else "no live successor"
            break
        beam = sorted(successors.values(), key=lambda branch: -branch[0])[:width]
        if observer is not None:
            observer(depth, states, beam, events)
        counters["peak_beam"] = max(counters["peak_beam"], len(beam))
    result = None
    if best is not None:
        check = validate_solution(instance, best.closed)
        result = dict(objective_h=check.objective_h, travel_h=check.travel_h, charge_h=check.charge_h,
                      wait_h=check.wait_h, service_h=check.service_h, vehicles=len(best.closed),
                      orders=[route.customers for route in check.routes],
                      routes=[[asdict(stop) for stop in path] for path in best.closed])
    return dict(status="FEASIBLE" if result else "NO_SOLUTION_WITHIN_BUDGET", result=result, trace=trace,
                first_feasible_s=trace[0][0] if trace else None, wall_s=perf_counter()-started,
                best_cover=best_cover, reason=reason, counters=dict(counters | env.counters),
                timings=dict(timings)), prefixes
