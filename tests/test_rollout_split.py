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


def test_main_with_alternate_split_writes_report(tmp_path, monkeypatch):
    import json
    import sys
    from dataclasses import asdict

    import torch as t

    from poke.jepa import JEPA
    from scripts import rollout_tiles
    from scripts.build_compare_sets import split_for_probe
    from scripts.dreamer_to_schema3 import index_episodes, write_sets
    from scripts.train import DefaultConfig

    folder = tmp_path / "src"
    folder.mkdir()
    n = 200
    rng = np.random.default_rng(0)
    np.savez_compressed(folder / "transitions_0001.npz",
                        obs=rng.integers(0, 256, (n, 144, 160, 3), dtype=np.uint8),
                        actions=rng.integers(0, 6, n).astype(np.uint8),
                        episode_starts=np.isin(np.arange(n), [0, 100]),
                        map_ids=np.full(n, 3, np.uint8),
                        ys=(np.arange(n) % 9).astype(np.uint8), xs=(np.arange(n) % 7).astype(np.uint8))
    rom = tmp_path / "rom.gbc"
    rom.write_bytes(b"x" * 64)
    data = tmp_path / "test.h5"
    write_sets([("t", e, 0, e.length) for e in index_episodes(folder)], {"t": data}, rom)
    split_for_probe(data)
    checkpoint = tmp_path / "ckpt.pt"
    t.save({"config": asdict(DefaultConfig()), "jepa": JEPA(num_frames=4).state_dict()}, checkpoint)
    out = tmp_path / "rollout.json"
    monkeypatch.setattr(sys, "argv", ["rollout_tiles", str(checkpoint), "--data", str(data), "--horizon", "2",
                                      "--context", "1", "--samples", "16", "--split", "alternate",
                                      "--out", str(out), "--device", "cpu"])
    rollout_tiles.main()
    report = json.loads(out.read_text())
    assert report["holdout_episodes"] == 2
    assert [row["k"] for row in report["results"]["context1"]] == [1, 2]
