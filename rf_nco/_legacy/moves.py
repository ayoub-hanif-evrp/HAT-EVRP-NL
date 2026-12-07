"""Deterministic neighborhoods over canonical customer-route keys."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

Route = tuple[int, ...]


@dataclass(frozen=True, order=True)
class Move:
    affected: tuple[int, ...]
    routes: tuple[Route, ...]
    kind: str

    @classmethod
    def build(cls, kind: str, affected: tuple[int, ...], routes: tuple[Route, ...]):
        return cls(tuple(sorted(affected)), tuple(sorted(route for route in routes if route)), kind)

    @property
    def key(self) -> tuple:
        return self.affected, self.routes


def moves(routes: tuple[Route, ...]):
    """Enumerate each distinct replacement once, including split and merge."""
    seen = set()

    def emit(kind, affected, changed):
        move = Move.build(kind, affected, changed)
        # Normalize unchanged routes out of the move, including those that shift
        # position in the canonical ordering of route keys.
        old = {routes[i]: i for i in move.affected}
        common = set(move.routes) & old.keys()
        if common:
            move = Move(
                tuple(i for i in move.affected if routes[i] not in common),
                tuple(route for route in move.routes if route not in common),
                kind,
            )
        if move.affected and move.key not in seen:
            seen.add(move.key)
            yield move

    for i, route in enumerate(routes):
        for a, b in combinations(range(len(route)), 2):
            yield from emit("intra_two_opt", (i,), (route[:a] + route[a:b + 1][::-1] + route[b + 1:],))
            swapped = (*route[:a], route[b], *route[a + 1:b], route[a], *route[b + 1:])
            yield from emit("intra_swap", (i,), (swapped,))
        for position, customer in enumerate(route):
            reduced = route[:position] + route[position + 1:]
            for gap in range(len(reduced) + 1):
                yield from emit("intra_relocate", (i,), ((*reduced[:gap], customer, *reduced[gap:]),))
        for gap in range(1, len(route)):
            yield from emit("split", (i,), (route[:gap], route[gap:]))

    for i, j in combinations(range(len(routes)), 2):
        first, second = routes[i], routes[j]
        for source, target in ((first, second), (second, first)):
            for a, customer in enumerate(source):
                reduced = source[:a] + source[a + 1:]
                for gap in range(len(target) + 1):
                    kind = "inter_relocate" if reduced else "eliminate"
                    yield from emit(kind, (i, j), (reduced, (*target[:gap], customer, *target[gap:])))
        for a, customer in enumerate(first):
            for b, other in enumerate(second):
                yield from emit("inter_swap", (i, j), (
                    (*first[:a], other, *first[a + 1:]), (*second[:b], customer, *second[b + 1:]),
                ))
        for a in range(len(first) + 1):
            for b in range(len(second) + 1):
                tails = ((first[a:], second[b:]), (first[a:][::-1], second[b:]),
                         (first[a:], second[b:][::-1]))
                for first_tail, second_tail in tails:
                    changed = (first[:a] + second_tail, second[:b] + first_tail)
                    kind = "inter_two_opt" if all(changed) else "eliminate"
                    yield from emit(kind, (i, j), changed)
