"""Learned and analytical priorities with common exact acceptance and expansion."""

from dataclasses import replace
from math import fsum

import numpy as np

from evrp_v2.classical import IMPROVEMENT_H, METHODS, Search
from evrp_v2.ranking import MoveFeatures, rank_matrix


class RankedSearch(Search):
    def __init__(self, instance, method, *, model, adaptive, geometry_only, settings, **kwargs):
        super().__init__(instance, method, **kwargs)
        self.model = model
        self.adaptive = adaptive
        self.geometry_only = geometry_only
        self.settings = settings
        self.model_error = ""

    def ordered(self, state):
        # The fallback priority is computed by the same B4 code as the analytical arm.
        items = list(self.prepared_moves(state))
        if self.model is not None and items and not self.stop():
            started = self.clock()
            features = rank_matrix(MoveFeatures(self.bounds, state), items, self.geometry_only)
            self.times["features"] += self.clock() - started
            if not self.stop():
                started = self.clock()
                try:
                    scores = self.model.score(features)
                    if scores.shape != (len(items),) or not np.isfinite(scores).all():
                        raise ValueError("nonfinite or incorrectly sized model scores")
                except (ValueError, ArithmeticError, RuntimeError) as error:
                    self.model_error = str(error)
                    self.counters["model_fallbacks"] += 1
                    self.model = None
                else:
                    items = [replace(item, priority=-gain) for item, gain in zip(items, scores, strict=True)]
                finally:
                    self.times["model"] += self.clock() - started
        started = self.clock()
        items.sort(key=lambda item: (item.priority, item.move))
        self.times["screening"] += self.clock() - started
        return items

    def improve(self, state, cap=None):
        items = self.ordered(state)
        winner = state
        maximum = min(len(items), cap if cap is not None else len(items))
        if self.adaptive:
            maximum = min(maximum, self.settings["adaptive_maximum"])
            boundary = min(maximum, self.settings["adaptive_first"])
        else:
            boundary = maximum
        evaluated = 0
        while evaluated < maximum and not self.stop():
            if evaluated == boundary:
                if winner is not state and boundary >= self.settings["adaptive_minimum"]:
                    break
                boundary = min(maximum, max(boundary * 2, self.settings["adaptive_minimum"]))
                self.counters["fallback_expansions"] += 1
            item = items[evaluated]
            evaluated += 1
            exact = self.evaluate(item)
            if exact is None:
                continue
            new_h = fsum(plan.duration_hours for plan in exact)
            if state.objective_h - item.old_h + new_h < winner.objective_h - IMPROVEMENT_H:
                candidate = state.replace(item.move, exact)
                if not self.offer(candidate, item.move.kind):
                    break
                winner = candidate
        self.counters["ranking_deferred_moves"] += len(items) - evaluated
        if winner is not state:
            self.counters["accepted_ls_moves"] += 1
        elif evaluated == len(items) and not self.stop():
            self.counters["exhausted_local_optima"] += 1
        return winner


def new_search(instance, method_name, settings, selected_b5, *, model=None, load_error="", **kwargs):
    method_key = {"B5": selected_b5, "B4_ILS": "B5_charging"}.get(method_name, method_name)
    if method_key in METHODS:
        return Search(instance, METHODS[method_key], **kwargs)
    if method_name not in ("B3_adapt", "B4_adapt", "B6", "L1", "L2",
                           "L1_geometry", "L1_no_bounds", "B6_adapt"):
        raise ValueError(f"Unknown Stage 3 method {method_name}")
    geometry_only = method_name == "L1_geometry"
    adaptive = method_name.endswith("_adapt") or method_name == "L2"
    base = METHODS["B5_geometry" if method_name == "B3_adapt" else "B5_charging"]
    if method_name == "L1_no_bounds":
        base = replace(base, safe_bounds=False)
    search = RankedSearch(instance, base, model=model, adaptive=adaptive, geometry_only=geometry_only,
                          settings=settings, **kwargs)
    if load_error:
        search.model_error = load_error
        search.counters["model_fallbacks"] += 1
    return search
