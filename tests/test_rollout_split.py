import numpy as np

from scripts.rollout_tiles import split_episodes


def test_alternate_split_measures_odd_episodes():
    test, train = split_episodes(6, "alternate", 0.25, np.random.default_rng(0))
    assert test.tolist() == [1, 3, 5] and train.tolist() == [0, 2, 4]


def test_random_split_keeps_old_behaviour():
    rng_a, rng_b = np.random.default_rng(7), np.random.default_rng(7)
    test, train = split_episodes(8, "random", 0.25, rng_a)
    order = rng_b.permutation(8)
    assert test.tolist() == order[:2].tolist() and train.tolist() == order[2:].tolist()
