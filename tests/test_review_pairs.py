import pandas as pd

from src.training.review_pairs import draw, parse_verdicts, render, review_stats


def pairs(n: int) -> list[dict]:
    return [
        {"chunk_id": f"F{i}-000", "question": f"Q{i} ?", "side": "dev" if i % 3 == 0 else "train"}
        for i in range(n)
    ]


def test_draw_keeps_train_pairs_and_is_reproducible():
    sample = draw(pairs(30), size=5, seed=0)
    assert len(sample) == 5 and all(p["side"] == "train" for p in sample)
    assert sample == draw(pairs(30), size=5, seed=0)


def test_render_then_parse_and_count_verdicts():
    sample = [
        {"chunk_id": "F1-000", "question": "Q1 ?"},
        {"chunk_id": "F2-000", "question": "Q2 ?"},
    ]
    chunks = pd.DataFrame(
        {"chunk_id": ["F1-000", "F2-000"], "title": ["T1", "T2"], "text": ["a", "b"]}
    )
    text = render(sample, chunks)
    assert parse_verdicts(text) == {"F1-000": "", "F2-000": ""}
    head, first, second = text.split("\nVerdict:")
    filled = f"{head}\nVerdict: ok{first}\nVerdict: bad: does not name the object{second}"
    verdicts = parse_verdicts(filled)
    assert verdicts == {"F1-000": "ok", "F2-000": "bad: does not name the object"}
    stats = review_stats(verdicts)
    assert (stats["reviewed"], stats["ok"], stats["bad"]) == (2, 1, 1)
    assert stats["bad_rate"] == 0.5 and stats["bad_reasons"] == ["does not name the object"]
