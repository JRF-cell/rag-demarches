"""Retrieval metrics and the evaluation subsets they are reported on (decisions D8 and D13).

A ranking is the ordered list of chunk ids returned for one question. Chunk-level metrics use
the relevant chunks of the question; sheet-level metrics map every chunk id to its sheet first
and count a sheet once, at its best rank.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

VALIDATED = Path("eval/questions_validees.jsonl")
TRAPS = Path("eval/questions_pieges.jsonl")
REVIEWED_STATUSES = {"accepted", "edited"}
KS = (5, 10)
MRR_K = 10


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def sheet_of(chunk_id: str) -> str:
    """Sheet id of a chunk id such as 'F1234-007'."""
    return chunk_id.rsplit("-", 1)[0]


def sheet_ranking(ranking: list[str]) -> list[str]:
    """Sheets in order of their first appearance in a chunk ranking."""
    return list(dict.fromkeys(sheet_of(c) for c in ranking))


def first_hit_rank(ranking: list[str], relevant: set[str]) -> int | None:
    """1-based rank of the first relevant item, or None."""
    for rank, item in enumerate(ranking, start=1):
        if item in relevant:
            return rank
    return None


def question_metrics(ranking: list[str], relevant_chunks: list[str]) -> dict[str, float]:
    """Recall@k and MRR@10 at chunk and sheet level for one question."""
    levels = {
        "chunk": (ranking, set(relevant_chunks)),
        "sheet": (sheet_ranking(ranking), {sheet_of(c) for c in relevant_chunks}),
    }
    scores = {}
    for level, (ranked, relevant) in levels.items():
        rank = first_hit_rank(ranked, relevant)
        for k in KS:
            scores[f"{level}_recall@{k}"] = float(rank is not None and rank <= k)
        scores[f"{level}_mrr@{MRR_K}"] = 1.0 / rank if rank is not None and rank <= MRR_K else 0.0
    return scores


def eval_questions() -> list[dict]:
    """Validated questions plus the trap questions that have relevant chunks."""
    traps = [t for t in read_jsonl(TRAPS) if t["relevant_chunk_ids"]]
    return read_jsonl(VALIDATED) + traps


def subsets(questions: list[dict]) -> dict[str, list[str]]:
    """Question ids of each reporting subset (D13)."""
    validated = [q for q in questions if "status" in q]
    groups = {
        "all": [q["id"] for q in validated],
        "reviewed": [q["id"] for q in validated if q["status"] in REVIEWED_STATUSES],
    }
    for category in sorted({q["category"] for q in questions if "category" in q}):
        groups[f"trap_{category}"] = [q["id"] for q in questions if q.get("category") == category]
    return groups


def summarize(per_question: dict[str, dict[str, float]], groups: dict[str, list[str]]) -> dict:
    """Mean of each metric over each subset, with the subset size."""
    summary = {}
    for name, ids in groups.items():
        rows = [per_question[i] for i in ids]
        means = {m: round(float(np.mean([r[m] for r in rows])), 4) for m in rows[0]} if rows else {}
        summary[name] = {"n": len(rows), **means}
    return summary
