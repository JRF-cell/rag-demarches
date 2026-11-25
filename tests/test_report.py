from src.evaluation.report import render


def metrics(value: float) -> dict:
    row = {
        "n": 2,
        **{
            k: value
            for k in [
                "chunk_recall@5",
                "chunk_recall@10",
                "chunk_mrr@10",
                "sheet_recall@5",
                "sheet_recall@10",
                "sheet_mrr@10",
            ]
        },
    }
    subsets = ["all", "reviewed", "trap_colloquial", "trap_false_premise"]
    return {
        "summary": {s: row for s in subsets},
        "median_latency_ms": 1.5,
        "build_seconds": 2.0,
        "chunks_indexed": 10,
    }


def test_render_reads_every_number_from_metrics(tmp_path):
    text = render({"a": metrics(0.5), "b": metrics(0.25)}, root=tmp_path)
    assert "| a | 2 | 0.500 |" in text
    assert "| b | 2 | 0.250 |" in text
    assert "| a | 1.5 | 2.0 | 10 |" in text
    assert "Dense encoding" not in text
