"""Shared intervention executor for counterfactual controls and learned decisions."""

from collections import Counter
from time import perf_counter

from ..rl_env import classical_choice
from ..rl_group import GroupFeatures
from .chains import Chain, commit, proposals
from .region import geographical_group, intervene_region


def chain_action(state, root, effort, deadline, choose, *, deterioration=0.):
    if not state.current or perf_counter() >= deadline:
        return {'status': 'late_or_no_cover', 'steps': 0}
    source, customer = root
    draft = Chain.open(state.current, source, customer, max_moves=effort)
    proposals_seen = 0
    while draft.pending is not None:
        menu = proposals(state.search, draft, deadline)
        proposals_seen += len(menu)
        if not menu or perf_counter() >= deadline:
            break
        selected = choose(draft, menu)
        if selected is None:
            break
        draft = draft.move(menu[selected].move)
    state.search.counts['chain_attempts'] += 1
    status = commit(state, draft, deadline, deterioration=deterioration)
    state.search.counts['chain_' + status] += 1
    return {'status': status, 'steps': len(draft.recipients), 'customers': draft.moved,
            'changed_routes': len(draft.changed), 'proposals_seen': proposals_seen}


def analytical_chain(draft, menu, *, defer=True):
    continuations = [j for j, action in enumerate(menu) if action.move.ejected is not None]
    closings = [j for j, action in enumerate(menu) if action.move.ejected is None]
    if defer and len(draft.recipients) < 2 and continuations:
        valid = continuations
    else:
        valid = closings or continuations
    return min(valid, key=lambda j: (menu[j].lower_delta_h, menu[j].travel_delta_h, j))


def shared_group(state, name, rng, model=None):
    routes = state.best
    if len(routes) < 2:
        return ()
    if name in ('region_geo', 'region_extended'):
        return geographical_group(state.search, routes)
    arranged = list(range(len(routes)))
    rng.shuffle(arranged)
    first = state.history[0][1]
    features = GroupFeatures(state.search).build(tuple(routes[j] for j in arranged), Counter(), {},
                                                 Counter(), 0, state.end - perf_counter(),
                                                 state.cuts[-1], state.value, first)
    if name in ('region_v1_greedy', 'region_v1_sample'):
        import torch
        from ..rl_policy import batch

        generator = torch.Generator().manual_seed(rng.randrange(1 << 31))
        with torch.inference_mode():
            move, *_ = model(batch((features,)), greedy=name == 'region_v1_greedy', generator=generator)
        choice = tuple(int(j) for j in move[0] if j >= 0)
    else:
        choice = classical_choice(features, 'B3' if name == 'region_resource' else 'B1', rng)
    return tuple(arranged[j] for j in choice)


def explicit_assembly(state, deadline, worker, *, regional=False):
    if perf_counter() >= deadline or not state.best:
        return False
    s = state.search
    region = s.region(state.best) if regional else None
    candidate = s.pool.assemble(state.best, deadline, 6000, worker, region=region)
    improved = state.save(candidate, deadline)
    s.counts['v2_optional_assembly_calls'] += 1
    s.counts['v2_optional_assembly_improvements'] += int(improved)
    if improved:
        state.current = state.best
    return improved


def column_action(state, deadline, worker, choose=None, *, matched_support=False):
    from .dual import greedy_columns, pool_duals, sequential_columns

    s = state.search
    start = perf_counter()
    remaining = deadline - start
    dual = pool_duals(state, start + .28 * remaining, worker)
    if dual is None:
        return {'status': 'no_verified_duals'}
    s.pool.origin = 'dual'
    try:
        until = start + .70 * remaining
        additions = (greedy_columns(state, dual, until) if choose is None and not matched_support
                     else sequential_columns(state, dual, until, choose, retain_intermediate=matched_support))
    finally:
        s.pool.origin = 'B0'
    improved = explicit_assembly(state, deadline, worker) if additions['new'] else False
    return {'status': 'incumbent' if improved else 'complete', 'lp_h': dual.objective_h,
            'pool_basis': dual.columns, **additions}


def destroy_action(state, deadline):
    s = state.search
    if not state.current or perf_counter() >= deadline:
        return False
    s.pool.origin = 'destroy'
    try:
        candidate = s.ruin(state.current, state.trial, deadline)
    finally:
        s.pool.origin = 'B0'
    updated = state.save(candidate, deadline)
    if updated:
        state.current = state.best
    return updated
