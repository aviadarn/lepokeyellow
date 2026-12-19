import h5py
import numpy as np
import pytest

from poke.actions import BUTTON_ORDER
from poke.dataset import PokeDataset
from scripts.dreamer_to_schema3 import Episode, grey, index_episodes, location, multihot, steps, write_sets


def chunk(n, starts, extra=None, colour=(160, 150, 140)):
    obs = np.zeros((n, 144, 160, 3), np.uint8)
    obs[:] = colour
    arrays = {
        "obs": obs,
        "actions": np.arange(n, dtype=np.uint8) % 8,
        "episode_starts": np.isin(np.arange(n), starts),
        "map_ids": np.full(n, 37, np.uint8),
        "ys": np.arange(n, dtype=np.uint8),
        "xs": np.arange(n, dtype=np.uint8) + 1,
        "party_counts": np.ones(n, np.uint8),
    }
    arrays.update(extra or {})
    return arrays


def save(folder, index, arrays):
    folder.mkdir(exist_ok=True)
    np.savez_compressed(folder / f"transitions_{index:04d}.npz", **arrays)


@pytest.fixture
def spanning(tmp_path):
    """One episode of 11 steps: 6 in the first chunk, 5 in the second."""
    folder = tmp_path / "branches"
    save(folder, 1, chunk(6, [0], {"longplay_frames": np.full(6, 1200, np.uint32),
                                   "actions": np.array([2, 3, 4, 5, 6, 7], np.uint8)}))
    save(folder, 2, chunk(5, [], {"longplay_frames": np.full(5, 1200, np.uint32)}))
    return folder


def test_grey_snaps_to_dmg():
    obs = np.zeros((1, 144, 160, 3), np.uint8)
    obs[0, 0, 0] = (0, 0, 0)
    obs[0, 0, 1] = (255, 255, 255)
    obs[0, 0, 2] = (85, 85, 85)
    obs[0, 0, 3] = (160, 150, 140)
    g = grey(obs)
    assert g.shape == (1, 144, 160) and g.dtype == np.uint8
    assert g[0, 0, :4].tolist() == [0, 255, 85, 153]


def test_multihot_order():
    rows = multihot(np.arange(8, dtype=np.uint8))
    assert rows.shape == (8, 6) and rows.dtype == np.uint8
    want = ["down", "left", "right", "up", "a", "b", None, None]
    for row, button in zip(rows, want):
        expected = np.zeros(6, np.uint8)
        if button is not None:
            expected[BUTTON_ORDER.index(button)] = 1
        assert row.tolist() == expected.tolist()


def test_unknown_probes_are_minus_one():
    arrays = chunk(3, [0], {"probes_known": np.array([True, False, True])})
    loc = location(arrays)
    assert loc.dtype == np.int16
    assert loc[0].tolist() == [37, 0, 1]
    assert loc[1].tolist() == [-1, -1, -1]
    assert loc[2].tolist() == [37, 2, 3]


def test_episode_spans_chunks(spanning):
    episodes = index_episodes(spanning)
    assert len(episodes) == 1
    ep = episodes[0]
    assert ep.length == 11 and len(ep.parts) == 2
    assert ep.start == {"longplay_frames": 1200}
    assert ep.source == "branches"
    got = steps(ep, 4, 9)
    assert got["ys"].tolist() == [4, 5, 0, 1, 2]


def test_write_roundtrip(spanning, tmp_path):
    rom = tmp_path / "rom.gbc"
    rom.write_bytes(b"x" * 64)
    ep = index_episodes(spanning)[0]
    out = tmp_path / "train.h5"
    stats = write_sets([("train", ep, 0, ep.length)], {"train": out}, rom)
    assert stats["train"]["steps"] == 11 and stats["train"]["episodes"] == 1
    # actions 2..7 then 0..4: start (6) and pass (7) once each
    assert stats["train"]["start_or_pass"] == 2
    data = PokeDataset(out, num_frames=4)
    assert len(data) == 11 - 3
    item = data[0]
    assert "location" in item and item["frames"].shape == (4, 1, 144, 160)
    with h5py.File(out) as f:
        assert f.attrs["act_frames"] == 24
        assert f["episodes"][:].tolist() == [[0, 11]]
        assert set(np.unique(f["frames"][:])) <= {0, 85, 153, 255}
