import pytest

from src.evaluation.metrics import question_metrics, sheet_ranking, subsets, summarize


def test_sheet_ranking_keeps_first_appearance():
    assert sheet_ranking(["F1-003", "F2-000", "F1-000", "F3-001"]) == ["F1", "F2", "F3"]


def test_question_metrics_by_hand():
    # Relevant chunk F9-002 at rank 7; its sheet F9 first appears at rank 3 (F9-000),
    # which is sheet rank 2 after F1.
    ranking = ["F1-000", "F1-001", "F9-000", "F2-000", "F3-000", "F4-000", "F9-002", "F5-000"]
    m = question_metrics(ranking, ["F9-002"])
    assert (m["chunk_recall@5"], m["chunk_recall@10"]) == (0.0, 1.0)
    assert m["chunk_mrr@10"] == pytest.approx(1 / 7)
    assert (m["sheet_recall@5"], m["sheet_recall@10"]) == (1.0, 1.0)
    assert m["sheet_mrr@10"] == pytest.approx(1 / 2)


def test_any_relevant_chunk_counts_and_misses_score_zero():
    ranking = [f"F{i}-000" for i in range(20)]
    m = question_metrics(ranking, ["F3-000", "F1-000"])
    assert m["chunk_mrr@10"] == pytest.approx(1 / 2)
    miss = question_metrics(ranking, ["F99-000"])
    assert set(miss.values()) == {0.0}
    late = question_metrics(ranking, ["F12-000"])
    assert (late["chunk_recall@10"], late["chunk_mrr@10"]) == (0.0, 0.0)


def test_subsets_and_summary():
    questions = [
        {"id": "a", "status": "accepted"},
        {"id": "b", "status": "edited"},
        {"id": "c", "status": "auto_accepted"},
        {"id": "t1", "category": "colloquial"},
    ]
    groups = subsets(questions)
    assert groups == {"all": ["a", "b", "c"], "reviewed": ["a", "b"], "trap_colloquial": ["t1"]}
    scores = {"a": {"r": 1.0}, "b": {"r": 0.0}, "c": {"r": 1.0}, "t1": {"r": 0.0}}
    summary = summarize(scores, groups)
    assert summary["all"] == {"n": 3, "r": pytest.approx(2 / 3, abs=1e-4)}
    assert summary["reviewed"] == {"n": 2, "r": 0.5}
