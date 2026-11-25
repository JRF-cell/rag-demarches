import numpy as np

from src.evaluation.bootstrap import paired_bootstrap


def test_identical_runs_give_a_zero_interval():
    a = np.array([1.0, 0.0, 1.0, 0.0])
    stats = paired_bootstrap(a, a.copy(), n_resamples=200, seed=0)
    assert stats["delta"] == 0.0 and stats["ci95"] == [0.0, 0.0]
    assert stats["share_not_better"] == 1.0
    assert (stats["a_wins"], stats["b_wins"]) == (0, 0)


def test_b_always_better_by_hand():
    a, b = np.zeros(50), np.ones(50)
    stats = paired_bootstrap(a, b, n_resamples=200, seed=0)
    assert stats["delta"] == 1.0 and stats["ci95"] == [1.0, 1.0]
    assert (stats["share_not_better"], stats["b_wins"]) == (0.0, 50)


def test_is_deterministic_for_a_seed():
    rng = np.random.default_rng(1)
    a, b = rng.random(30), rng.random(30)
    assert paired_bootstrap(a, b, 500, 42) == paired_bootstrap(a, b, 500, 42)
