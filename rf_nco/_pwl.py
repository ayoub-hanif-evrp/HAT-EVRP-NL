"""Closed affine pieces of an attainable minimum-time function."""

from dataclasses import dataclass
from math import inf


@dataclass(frozen=True, slots=True)
class Piece:
    lo: float
    hi: float
    time_lo: float
    time_hi: float
    trace: object

    def at(self, q):
        if q == self.lo or self.lo == self.hi:
            return self.time_lo
        if q == self.hi:
            return self.time_hi
        return self.time_lo + (self.time_hi - self.time_lo) * ((q - self.lo) / (self.hi - self.lo))

    def restrict(self, lo, hi):
        return Piece(lo, hi, self.at(lo), self.at(hi), self.trace)

    def within(self, horizon):
        if self.time_lo > horizon:
            return None
        if self.time_hi <= horizon:
            return self
        hi = self.lo + (self.hi - self.lo) * ((horizon - self.time_lo) / (self.time_hi - self.time_lo))
        return Piece(self.lo, hi, self.time_lo, horizon if hi > self.lo else self.time_lo, self.trace)


def at(pieces, energy):
    """Select an attaining piece. A boundary can have multiple closed pieces."""
    return min((p for p in pieces if p.lo <= energy <= p.hi), key=lambda p: p.at(energy), default=None)


def overlay(current, additions):
    """Merge two envelopes with disjoint interval interiors in each input."""
    if not additions:
        return current, False
    if not current:
        return additions, True
    lines = (*current, *additions)
    starts, ends = {}, {}
    for index, piece in enumerate(lines):
        starts.setdefault(piece.lo, []).append(index)
        ends.setdefault(piece.hi, []).append(index)
    points = sorted(starts.keys() | ends.keys())
    active = set()
    intervals = []
    edges = {}

    def append(index, lo, hi):
        line = lines[index]
        for x in (lo, hi):
            edges[x] = min(edges.get(x, inf), line.at(x))
        if intervals and intervals[-1][0] == index and intervals[-1][2] == lo:
            intervals[-1] = index, intervals[-1][1], hi
        else:
            intervals.append((index, lo, hi))

    at_events = []
    for position, lo in enumerate(points):
        active.update(starts.get(lo, ()))
        if active:
            index = min(active, key=lambda i: (lines[i].at(lo), i))
            at_events.append((index, lo))
        active.difference_update(ends.get(lo, ()))
        if not active or position + 1 == len(points):
            continue
        hi = points[position + 1]
        if len(active) == 1:
            append(next(iter(active)), lo, hi)
            continue
        a, b = sorted(active)
        start = lines[a].at(lo) - lines[b].at(lo)
        finish = lines[a].at(hi) - lines[b].at(hi)
        if (start < 0 < finish) or (finish < 0 < start):
            cross = lo + (hi - lo) * (start / (start - finish))
            if lo < cross < hi:
                early, late = (a, b) if start < 0 else (b, a)
                append(early, lo, cross)
                append(late, cross, hi)
                continue
        append(a if start + finish <= 0 else b, lo, hi)
    intervals.extend((index, point, point) for index, point in at_events
                     if lines[index].at(point) < edges.get(point, inf))
    if all(index < len(current) for index, _, _ in intervals):
        return current, False
    intervals.sort(key=lambda entry: (entry[1], entry[2]))
    return tuple(lines[index].restrict(lo, hi) for index, lo, hi in intervals), True
