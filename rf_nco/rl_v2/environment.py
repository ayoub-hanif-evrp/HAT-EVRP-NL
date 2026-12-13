"""Time-budgeted sequential PPO episodes with objective-consistent rewards."""

from collections import Counter
from dataclasses import dataclass
from math import fsum, log, sqrt
from random import Random
from time import perf_counter

from ..montoya_assembly import optimization_dependencies
from ..montoya_search import SearchResult
from ..validate import TIME_TOL_H, validate_solution
from .actions import chain_action, column_action, explicit_assembly
from .features import OPERATORS, column_menu, macro_menu, pointer_menu
from .master_worker import InterventionWorker
from .region import intervene_region
from .state import BridgeSearch, SearchState


SECONDS = {
    'continue': (.40, .85, 1.65),
    'region': (.16, .35, .55),
    'chain': (.11, .18, .30),
    'assemble': (.18, .38, .72),
    'dual': (.40, .80, 1.40),
}
RETURN_MARGIN = .025


@dataclass(frozen=True, slots=True)
class Decision:
    action: tuple
    logp: float = 0.
    value: float = 0.


@dataclass(frozen=True, slots=True)
class Transition:
    path: tuple
    logp: float
    value: float
    reward: float
    duration_s: float


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    result: object
    trace: tuple
    telemetry: dict
    actions: dict
    initial_h: float | None
    total_worker_s: float
    warm_s: float
    initial_context: str


class AnalyticalPolicy:
    """Same option menus and pointer masks for matched classical controls."""

    def __init__(self, rule, seed):
        if rule not in ('fixed', 'alns', 'ucb', 'random', 'continue'):
            raise ValueError('Unknown analytical selector')
        self.rule = rule
        self.rng = Random(seed)

    def __call__(self, menu, telemetry):
        candidates = sorted(set(int(i) for i in menu.operators))
        if self.rule == 'random':
            op = self.rng.choice(candidates)
        elif len(candidates) == 1 and candidates[0] in (OPERATORS.index('inside_chain'),
                                                        OPERATORS.index('inside_dual')):
            op = candidates[0]
        elif self.rule == 'continue':
            op = 0
        elif self.rule == 'fixed':
            stagnation = menu.context[8]
            op = 2 if stagnation > .29 and 2 in candidates else (1 if stagnation > .22 and 1 in candidates else 0)
        elif self.rule == 'alns':
            weights = [max(.05, .15 + telemetry.get(OPERATORS[j], (0, 0., 0.))[1]) for j in candidates]
            op = self.rng.choices(candidates, weights=weights)[0]
        else:
            count = sum(x[0] for x in telemetry.values())

            def merit(j):
                n, gain, _ = telemetry.get(OPERATORS[j], (0, 0., 0.))
                return gain + .2 * sqrt(log(2 + count) / (1 + n))

            op = max(candidates, key=merit)
        choices = [j for j, group in enumerate(menu.operators) if group == op]
        if self.rule == 'random' or (self.rule == 'alns' and self.rng.random() < .20):
            target = self.rng.choice(choices)
        elif op == OPERATORS.index('inside_chain') and len(choices) > 1:
            legal = [j for j in choices if menu.targets[j] is not None]
            continuing = [j for j in legal if menu.rows[j, 4] > 0.]
            closing = [j for j in legal if menu.rows[j, 4] == 0.]
            preferred = continuing if menu.rows[legal[0], 5] < 2 / 6 and continuing else closing or continuing
            target = min(preferred, key=lambda j: (menu.rows[j, 12], menu.rows[j, 0], j))
        elif op == 2:
            target = max(choices, key=lambda j: (menu.rows[j, 4] + .6 * menu.rows[j, 12], -j))
        elif op == OPERATORS.index('inside_dual'):
            legal = [j for j in choices if menu.targets[j] is not None]
            target = min(legal, key=lambda j: (menu.rows[j, 12], j)) if legal else choices[-1]
        else:
            target = choices[0]
        legal_efforts = [j for j, allowed in enumerate(menu.efforts[target]) if allowed]
        effort = self.rng.choice(legal_efforts) if self.rule == 'random' else legal_efforts[-1]
        return Decision((op, target, effort))


def learned_selector(model, generator, *, greedy=False):
    import torch
    from .policy import pack_menus

    def select(menu, _telemetry):
        with torch.inference_mode():
            action, logp, _, value = model(pack_menus((menu,)), greedy=greedy, generator=generator)
        return Decision(tuple(int(j) for j in action[0]), logp[0].item(), value[0].item())

    return select


def _transition(state, worker, until, decision_start, selection, menu, decide, telemetry, deterioration):
    op, target_index, effort = selection.action
    option = OPERATORS[op]
    target = menu.targets[target_index]
    record = [(menu, selection)]
    initial = state.value
    switch = min(until, decision_start + SECONDS[option][effort])
    # Cheap interventions leave the balance of the transition for the baseline.
    interval = min(until, decision_start + max(.52, 1.75 * SECONDS[option][effort]))
    status = 'continued'
    if option == 'region':
        status = 'incumbent' if intervene_region(state, target, switch, worker) else 'complete'
    elif option == 'chain':
        def choose(draft, proposals):
            pointer = pointer_menu(state, telemetry, draft, proposals)
            micro = decide(pointer, telemetry)
            record.append((pointer, micro))
            return pointer.targets[micro.action[1]]

        status = chain_action(state, target, (1, 2, 4)[effort], switch, choose,
                              deterioration=deterioration)['status']
    elif option == 'assemble':
        status = 'incumbent' if explicit_assembly(state, switch, worker, regional=target) else 'complete'
    elif option == 'dual' and perf_counter() < switch:
        def choose_column(order, candidates):
            pointer = column_menu(state, telemetry, order, candidates)
            micro = decide(pointer, telemetry)
            record.append((pointer, micro))
            return pointer.targets[micro.action[1]]

        status = column_action(state, switch, worker, choose_column)['status']
    after_action = state.value
    # Stop between original trials. The global deadline still bounds all work.
    state.advance(worker, until=interval, deadline=until)
    return option, status, after_action, initial, tuple(record)


def run_episode(instance, seed, cuts, decide, *, collect=False, allow_dual=True, snapshot=None,
                remaining_limit=None, deterioration=.001, retry_backoff=24):
    optimization_dependencies()
    started = perf_counter()
    if snapshot is None:
        state = SearchState(BridgeSearch(instance, seed, strict_status=True, backoff=retry_backoff),
                            cuts, started=started)
    else:
        state = SearchState.restore(snapshot, now=started)
    end = state.end if remaining_limit is None else min(state.end, started + remaining_limit)
    until = end - RETURN_MARGIN
    worker = InterventionWorker()
    trace, telemetry, counts = [], {}, Counter()
    first_h = None
    try:
        worker.start()
        if snapshot is None:
            state.advance(worker, until=min(until, started + min(.9, .15 * cuts[-1])), deadline=until)
        warm = perf_counter() - started
        if state.best:
            first_h = state.value
        while state.best and perf_counter() < until:
            began = perf_counter()
            menu = macro_menu(state, telemetry, allow_dual=allow_dual)
            selected = decide(menu, telemetry)
            op, status, immediate, before, path = _transition(
                state, worker, until, began, selected, menu, decide, telemetry, deterioration,
            )
            delta = 100 * (before - state.value) / first_h
            if delta < -1e-9:
                raise ValueError('An independently validated incumbent regressed')
            took = perf_counter() - began
            n, gain, duration = telemetry.get(op, (0, 0., 0.))
            observed = 100 * (before - immediate) / first_h
            telemetry[op] = (n + 1, gain + (observed - gain) / (n + 1), duration + took)
            counts[op + ':' + status] += 1
            if collect:
                trace.append(Transition(path, fsum(p.logp for _, p in path), selected.value, delta, took))
        if collect and trace and abs(fsum(t.reward for t in trace) - 100 * (first_h - state.value) / first_h) > 1e-8:
            raise ValueError('PPO rewards failed the finite-horizon telescoping identity')
    finally:
        worker.close()
    worker_s = perf_counter() - started
    result = state.result(worker)
    if remaining_limit is not None:
        observed = tuple(row for row in result.checkpoints if row[0] <= end - state.started)
        result = SearchResult(result.routes, result.objective_h, result.history, observed,
                              result.effort, result.wall_s)
    if result.routes:
        checked = validate_solution(instance, [r.stops for r in result.routes])
        if abs(checked.literature_h - result.objective_h) > TIME_TOL_H:
            raise ValueError('Episode returned an inconsistent verified incumbent')
    return EpisodeResult(result, tuple(trace), telemetry, dict(counts), first_h, worker_s, warm,
                         'full' if snapshot is None else 'residual')
