import pytest

from src.evaluation.build_validated import build_validated
from src.evaluation.review import latest_decisions, make_decision


def candidate(i: int) -> dict:
    return {
        "id": f"F{i}-q0",
        "fiche_id": f"F{i}",
        "theme": "T",
        "source_chunk_id": f"F{i}-000",
        "relevant_chunk_ids": [f"F{i}-000", f"F{i}-001"],
        "question": "Q ?",
        "answer": "A.",
    }


def test_build_keeps_status_and_edits_and_drops_rejected():
    cands = [candidate(i) for i in range(4)]
    decisions = latest_decisions(
        [
            make_decision(cands[0], "accepted"),
            make_decision(cands[1], "edited", answer="B.", relevant=["F1-001"], edits=["answer"]),
            make_decision(cands[2], "rejected", reason="duplicate"),
            make_decision(cands[3], "auto_accepted"),
        ]
    )
    records = build_validated(cands, decisions)
    assert [(r["id"], r["status"]) for r in records] == [
        ("F0-q0", "accepted"),
        ("F1-q0", "edited"),
        ("F3-q0", "auto_accepted"),
    ]
    assert (records[1]["answer"], records[1]["relevant_chunk_ids"]) == ("B.", ["F1-001"])
    assert records[1]["edits"] == ["answer"]


def test_build_refuses_undecided_candidates_and_foreign_chunks():
    cands = [candidate(0), candidate(1)]
    with pytest.raises(ValueError, match="no decision"):
        build_validated(cands, latest_decisions([make_decision(cands[0], "accepted")]))
    bad = make_decision(cands[0], "edited", relevant=["F9-000"], edits=["relevant"])
    with pytest.raises(ValueError, match="outside"):
        build_validated(cands[:1], latest_decisions([bad]))


def test_decision_without_answer_field_keeps_the_candidate_answer():
    old = make_decision(candidate(0), "accepted")
    del old["answer"], old["edits"]
    record = build_validated([candidate(0)], latest_decisions([old]))[0]
    assert (record["answer"], record["edits"]) == ("A.", [])
