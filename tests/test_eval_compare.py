import h5py
import numpy as np
import torch as t

from scripts.eval_compare import copy_last, coverage, table


def test_table_layout():
    row = {"pred": 0.0123456, "tiles": 1.5, "rollout1": 0.9, "rollout8": 2.25, "stay8": 3.0, "map8": 0.875,
           "pred_ratio": 0.5, "seen_tiles": 0.25, "seen_maps": 1.0}
    report = {"runs": {"A": {"branch": row}, "B": {"branch": dict(row, pred=0.02)}}}
    lines = table(report).splitlines()
    assert lines[0].startswith("| run | test | pred |")
    assert "| pred/copy | seen tiles | seen maps |" in lines[0]
    assert lines[1].startswith("|---")
    assert len(lines) == 4
    assert lines[2].startswith("| A | branch | 0.012 | 1.500 |")
    assert lines[3].startswith("| B | branch | 0.020 |")
    assert lines[2].endswith("| 0.875 | 0.500 | 0.250 | 1.000 |")


def test_table_missing_values_print_nan():
    row = {"pred": 0.1, "tiles": 1.0, "rollout1": 1.0, "rollout8": 1.0, "stay8": 1.0, "map8": 0.5}
    lines = table({"runs": {"A": {"t": row}}}).splitlines()
    assert lines[2].endswith("| nan | nan | nan |")


class Mean:
    """encode(): each frame's mean pixel, as a 1-d embedding."""

    def eval(self):
        return self

    def encode(self, frames):
        return frames.mean(dim=(2, 3, 4)).unsqueeze(-1)


def test_copy_last_is_mse_of_consecutive_embeddings():
    frames = t.zeros(2, 4, 1, 2, 2)
    frames[0, :, 0] = t.tensor([0.0, 1.0, 1.0, 3.0]).view(4, 1, 1)
    frames[1, :, 0] = t.tensor([2.0, 2.0, 2.0, 2.0]).view(4, 1, 1)
    loader = [{"frames": frames[:1]}, {"frames": frames[1:]}]
    # window 0: diffs 1, 0, 2 -> mse 5/3; window 1: 0 -> mean over windows 5/6
    assert abs(copy_last(Mean(), loader, t.device("cpu")) - 5 / 6) < 1e-6


def test_coverage_counts_seen_tiles_and_maps(tmp_path):
    train, test = tmp_path / "train.h5", tmp_path / "test.h5"
    with h5py.File(train, "w") as f:
        f["location"] = np.array([[1, 0, 0], [1, 0, 1], [2, 5, 5], [-1, -1, -1]], np.int16)
    with h5py.File(test, "w") as f:
        f["location"] = np.array([[1, 0, 0], [1, 9, 9], [3, 0, 0], [-1, -1, -1]], np.int16)
    got = coverage(train, test)
    assert abs(got["tiles"] - 1 / 3) < 1e-9
    assert abs(got["maps"] - 2 / 3) < 1e-9
