from pathlib import Path

import numpy as np

from scripts.build_compare_sets import cap, split_branches, split_longplay, split_teleport, windows, zone
from scripts.dreamer_to_schema3 import Episode, index_episodes


def test_windows_count_and_size():
    wins = windows(1_000_000)
    assert len(wins) == 8
    assert all(hi - lo == 25_000 for lo, hi in wins)
    assert all(0 <= lo < hi <= 1_000_000 for lo, hi in wins)
    assert all(a[1] <= b[0] for a, b in zip(wins, wins[1:]))


def test_zone():
    wins = [(240, 480)]
    assert zone(240, wins, 48) == "test" and zone(479, wins, 48) == "test"
    assert zone(192, wins, 48) == "guard" and zone(527, wins, 48) == "guard"
    assert zone(191, wins, 48) == "train" and zone(528, wins, 48) == "train"


def test_longplay_steps_split_at_window_edges(tmp_path):
    folder = tmp_path / "longplay"
    folder.mkdir()
    n = 31
    np.savez_compressed(folder / "transitions_0001.npz",
                        obs=np.zeros((n, 144, 160, 3), np.uint8),
                        actions=np.zeros(n, np.uint8),
                        episode_starts=np.arange(n) == 0,
                        map_ids=np.zeros(n, np.uint8), ys=np.zeros(n, np.uint8), xs=np.zeros(n, np.uint8),
                        frame_index=np.arange(n, dtype=np.int64) * 24)
    (ep,) = index_episodes(folder)
    train, test = split_longplay([ep], [(240, 480)], guard=48)
    assert [(lo, hi) for _, lo, hi in train] == [(0, 8), (22, 31)]
    assert [(lo, hi) for _, lo, hi in test] == [(10, 20)]


def ep(**start):
    return Episode([(Path("x.npz"), 0, 5)], start, "src")


def test_branch_in_guard_dropped():
    a, b, c = ep(longplay_frames=100), ep(longplay_frames=300), ep(longplay_frames=200)
    train, test = split_branches([a, b, c], [(240, 480)], guard=48)
    assert [p[0] for p in train] == [a]
    assert [p[0] for p in test] == [b]


def test_teleport_split_by_state():
    eps = [ep(state_ids=i % 10) for i in range(20)]
    train, test = split_teleport(eps, share=0.1, rng=np.random.default_rng(0))
    train_states = {p[0].start["state_ids"] for p in train}
    test_states = {p[0].start["state_ids"] for p in test}
    assert len(test_states) == 1 and not train_states & test_states
    assert len(train) + len(test) == 20


def test_cap_keeps_small_sets():
    pieces = [(ep(), 0, 5), (ep(), 0, 5)]
    rng = np.random.default_rng(0)
    assert len(cap(pieces, 100, rng)) == 2
    assert len(cap(pieces, 6, rng)) == 2
    assert len(cap(pieces, 5, rng)) == 1


def test_split_for_probe(tmp_path):
    import h5py
    from scripts.build_compare_sets import split_for_probe
    from scripts.dreamer_to_schema3 import write_sets
    folder = tmp_path / "src"
    folder.mkdir()
    n = 20
    np.savez_compressed(folder / "transitions_0001.npz",
                        obs=np.zeros((n, 144, 160, 3), np.uint8), actions=np.zeros(n, np.uint8),
                        episode_starts=np.isin(np.arange(n), [0, 10]),
                        map_ids=np.zeros(n, np.uint8), ys=np.zeros(n, np.uint8), xs=np.zeros(n, np.uint8))
    rom = tmp_path / "rom.gbc"
    rom.write_bytes(b"x" * 64)
    a, b = index_episodes(folder)
    out = tmp_path / "test.h5"
    write_sets([("t", a, 0, 10), ("t", b, 0, 10)], {"t": out}, rom)
    split_for_probe(out, share=0.6)
    with h5py.File(out) as f:
        assert f["episodes"][:].tolist() == [[0, 6], [6, 4], [10, 6], [16, 4]]
        assert len(f["episode_meta"]) == 4
        assert f.attrs["probe_split"] == "alternate:0.6"
