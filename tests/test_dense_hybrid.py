import numpy as np
import pytest

from src.retrieval.dense import top_k
from src.retrieval.hybrid import rrf
from src.retrieval.token_lengths import token_length_stats


def test_top_k_orders_by_dot_product():
    vectors = np.array([[1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [0.8, 0.6]])
    assert top_k(vectors, np.array([1.0, 0.0]), 3).tolist() == [0, 3, 1]
    assert top_k(vectors, np.array([0.0, 1.0]), 10).tolist() == [2, 1, 3, 0]


def test_rrf_by_hand():
    # k = 60: a = 1/61 + 1/63, b = 1/62 + 1/61, c = 1/63, d = 1/62.
    fused = rrf([["a", "b", "c"], ["b", "d", "a"]], k=60)
    assert fused == ["b", "a", "d", "c"]
    assert rrf([["x"], ["y"]], k=60) == ["x", "y"]


def test_token_length_stats():
    stats = token_length_stats(np.array([10, 20, 600, 512]), limit=512)
    assert (stats["over_limit"], stats["max"]) == (1, 600)
    assert stats["over_limit_share"] == pytest.approx(0.25)
