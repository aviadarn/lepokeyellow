import numpy as np

from scripts.compare_dreamer import chunk_metrics


def test_chunk_metrics_counts_per_chunk_and_skips_episode_starts():
    n = 6
    arrays = {"map_ids": np.array([1, 1, 2, 2, 5, 5], np.uint8),
              "ys": np.array([0, 1, 1, 1, 0, 0], np.uint8),
              "xs": np.array([0, 0, 0, 0, 0, 0], np.uint8),
              "episode_starts": np.array([1, 0, 0, 0, 1, 0], bool),
              "in_battles": np.array([0, 0, 1, 1, 0, 0], bool),
              "dialog_opens": np.array([0, 1, 1, 1, 0, 0], bool),
              "event_flag_counts": np.array([3, 3, 4, 4, 90, 90], np.uint16),
              "badges": np.array([0, 0, 0, 0, 2, 2], np.uint8)}
    m = chunk_metrics(arrays)
    assert m["steps"] == n and m["maps"] == 3 and m["tiles"] == 4
    assert m["map_changes"] == 1            # 2 -> 5 is a new episode, not a change
    assert m["battle_share"] == 2 / 6 and m["dialog_share"] == 3 / 6
    assert m["event_flag_counts"] == {3, 4, 90}
