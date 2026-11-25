"""Build the validated evaluation set from the candidates and the review decisions.

Each candidate takes its final question, reference answer and relevant chunks from its latest
decision; rejected candidates are dropped. Every line keeps the review status ("accepted",
"edited" or "auto_accepted"), so reviewed and unreviewed questions stay distinguishable.

The script refuses to run while a candidate has no decision, and never overwrites an existing
output file unless `--force` is given (hand-written questions may have been added to it).
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from src.evaluation.generate_questions import CANDIDATES
from src.evaluation.review import DECISIONS, latest_decisions, read_jsonl

VALIDATED = Path("eval/questions_validees.jsonl")
KEPT_STATUSES = {"accepted", "edited", "auto_accepted"}


def validated_record(candidate: dict, decision: dict) -> dict:
    """Candidate metadata with the reviewed question, answer and relevant chunks."""
    relevant = decision["relevant_chunk_ids"]
    if not set(relevant) <= set(candidate["relevant_chunk_ids"]):
        raise ValueError(f"{candidate['id']}: relevant chunks outside the candidate's set")
    return {
        "id": candidate["id"],
        "fiche_id": candidate["fiche_id"],
        "theme": candidate["theme"],
        "question": decision["question"],
        "answer": decision.get("answer") or candidate["answer"],
        "relevant_chunk_ids": relevant,
        "source_chunk_id": candidate["source_chunk_id"],
        "status": decision["status"],
        "edits": decision.get("edits", []),
    }


def build_validated(candidates: list[dict], decisions: dict[str, dict]) -> list[dict]:
    """Validated records in candidate order; raise if a candidate is undecided."""
    undecided = [c["id"] for c in candidates if c["id"] not in decisions]
    if undecided:
        raise ValueError(f"{len(undecided)} candidates have no decision, e.g. {undecided[0]}")
    return [
        validated_record(c, decisions[c["id"]])
        for c in candidates
        if decisions[c["id"]]["status"] in KEPT_STATUSES
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="overwrite an existing output file")
    args = parser.parse_args()
    if VALIDATED.exists() and not args.force:
        raise SystemExit(f"{VALIDATED} already exists; pass --force to overwrite it")
    candidates = read_jsonl(CANDIDATES)
    records = build_validated(candidates, latest_decisions(read_jsonl(DECISIONS)))
    with VALIDATED.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} questions to {VALIDATED}")
    print(dict(Counter(r["status"] for r in records)))


if __name__ == "__main__":
    main()
