from __future__ import annotations

import collections
import itertools
import random
from dataclasses import asdict, dataclass
from typing import Tuple


Edge = Tuple[int, int]


@dataclass(frozen=True)
class RewireResult:
    status: str
    original_edges: int
    rewired_edges: int
    attempts: int
    accepted_swaps: int
    changed_edge_fraction: float
    edge_set_identical: bool
    degree_preserved_left: bool
    degree_preserved_right: bool
    duplicate_free: bool
    valid_node_ranges: bool
    structurally_uninformative: bool
    reason: str
    rewired: tuple[Edge, ...]

    def to_dict(self) -> dict:
        row = asdict(self)
        row["rewired"] = list(self.rewired)
        return row


def degree_vectors(edges: set[Edge], atom_count: int, span_count: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    left = collections.Counter(atom for atom, _ in edges)
    right = collections.Counter(span for _, span in edges)
    return (
        tuple(left[index] for index in range(atom_count)),
        tuple(right[index] for index in range(span_count)),
    )


def valid_switches(edges: set[Edge]) -> list[tuple[Edge, Edge, Edge, Edge]]:
    switches = []
    for first, second in itertools.combinations(sorted(edges), 2):
        atom_a, span_a = first
        atom_b, span_b = second
        if atom_a == atom_b or span_a == span_b:
            continue
        crossed_a = (atom_a, span_b)
        crossed_b = (atom_b, span_a)
        if crossed_a in edges or crossed_b in edges:
            continue
        switches.append((first, second, crossed_a, crossed_b))
    return switches


def rewire_bipartite(
    edges: list[Edge] | set[Edge],
    atom_count: int,
    span_count: int,
    seed: int,
) -> RewireResult:
    edge_list = list(edges)
    original = set(edge_list)
    duplicate_free = len(original) == len(edge_list)
    valid_ranges = all(0 <= atom < atom_count and 0 <= span < span_count for atom, span in original)
    left_before, right_before = degree_vectors(original, atom_count, span_count)
    if not duplicate_free:
        return RewireResult("INVALID_INPUT_DUPLICATE_EDGE", len(edge_list), len(original), 0, 0, 0.0, True, True, True, False, valid_ranges, True, "duplicate edge in input", tuple(sorted(original)))
    if not valid_ranges:
        return RewireResult("INVALID_NODE_RANGE", len(original), len(original), 0, 0, 0.0, True, True, True, True, False, True, "edge endpoint outside bipartite node range", tuple(sorted(original)))
    if atom_count < 2:
        return RewireResult("NO_SWITCH_SPACE", len(original), len(original), 0, 0, 0.0, True, True, True, True, True, True, "fewer than two requirement atoms", tuple(sorted(original)))
    if span_count < 2:
        return RewireResult("NO_SWITCH_SPACE", len(original), len(original), 0, 0, 0.0, True, True, True, True, True, True, "fewer than two code spans", tuple(sorted(original)))
    initial_switches = valid_switches(original)
    if not initial_switches:
        return RewireResult("NO_SWITCH_SPACE", len(original), len(original), 0, 0, 0.0, True, True, True, True, True, True, "no valid bipartite 2-switch", tuple(sorted(original)))

    rng = random.Random(seed)
    current = set(original)
    best = set(original)
    best_changed = 0.0
    accepted = 0
    attempts = 0
    maximum_attempts = min(5000, max(200, len(original) * 80))
    while attempts < maximum_attempts:
        attempts += 1
        first, second = rng.sample(tuple(current), 2)
        atom_a, span_a = first
        atom_b, span_b = second
        if atom_a == atom_b or span_a == span_b:
            continue
        crossed_a = (atom_a, span_b)
        crossed_b = (atom_b, span_a)
        if crossed_a in current or crossed_b in current:
            continue
        current.remove(first)
        current.remove(second)
        current.add(crossed_a)
        current.add(crossed_b)
        accepted += 1
        changed = 1.0 - len(original & current) / max(1, len(original))
        if changed > best_changed:
            best_changed = changed
            best = set(current)
        if best_changed == 1.0 and accepted >= len(original):
            break
    if best == original:
        first, second, crossed_a, crossed_b = initial_switches[0]
        best = set(original)
        best.remove(first)
        best.remove(second)
        best.add(crossed_a)
        best.add(crossed_b)
        accepted += 1
    left_after, right_after = degree_vectors(best, atom_count, span_count)
    changed = 1.0 - len(original & best) / max(1, len(original))
    identical = best == original
    status = "REWIRED" if not identical else "UNCHANGED_AFTER_ATTEMPTS"
    return RewireResult(
        status=status,
        original_edges=len(original),
        rewired_edges=len(best),
        attempts=attempts,
        accepted_swaps=accepted,
        changed_edge_fraction=changed,
        edge_set_identical=identical,
        degree_preserved_left=left_before == left_after,
        degree_preserved_right=right_before == right_after,
        duplicate_free=len(best) == len(set(best)),
        valid_node_ranges=all(0 <= atom < atom_count and 0 <= span < span_count for atom, span in best),
        structurally_uninformative=identical,
        reason="" if not identical else "valid switch existed but no changed topology was retained",
        rewired=tuple(sorted(best)),
    )
