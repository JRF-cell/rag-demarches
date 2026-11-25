"""Reciprocal rank fusion of several rankings (D14)."""

from __future__ import annotations

from collections import defaultdict


def rrf(rankings: list[list[str]], k: int) -> list[str]:
    """Fuse rankings by summing 1 / (k + rank); ties keep first-seen order."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores, key=scores.__getitem__, reverse=True)
