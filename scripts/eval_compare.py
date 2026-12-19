"""Evaluate the comparison's checkpoints on the shared Yellow test sets.

For every checkpoint x test file:
  pred, tiles   scripts.train.validate over every window of the test file: one-step
                embedding prediction loss, and the coordinate head's tile error on the
                predicted embedding;
  pred/copy     pred divided by the same model's "nothing changes" loss, MSE between
                consecutive real embeddings. pred alone is measured in each model's own
                embedding space, so it is not comparable across models; the ratio is
                (below 1 = the predictor beats copying the last frame);
  rollout@k, stay@k, map@k   scripts/rollout_tiles.py (context 1, horizon 8, probe split
                alternate): tiles off after k predicted steps, the "player never moved"
                baseline, and how often the rollout still puts the player on the right map;
  seen tiles, seen maps   with --train: the share of the test file's (map, y, x) tiles and
                maps that occur anywhere in that run's training file.

  uv run python -m scripts.eval_compare --runs A=checkpoints/cmp_A/best.pt ... \
      --tests longplay=data/compare/test_longplay.h5 ... \
      --train A=data/compare/train_A.h5 ... --out results/yellow_data_compare.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch as t
from torch.utils.data import DataLoader

from poke.coord_head import CoordHead
from poke.dataset import PokeDataset
from poke.goals import default_device
from poke.jepa import JEPA
from poke.sigreg import SIGReg
from scripts.train import validate

COLUMNS = ("pred", "tiles", "rollout1", "rollout8", "stay8", "map8", "pred_ratio", "seen_tiles", "seen_maps")
HEADERS = ("pred", "tiles@1", "rollout@1", "rollout@8", "stay@8", "map@8", "pred/copy", "seen tiles", "seen maps")


def table(report: dict) -> str:
    lines = ["| run | test | " + " | ".join(HEADERS) + " |",
             "|---|---|" + "---|" * len(HEADERS)]
    for run, tests in report["runs"].items():
        for test, row in tests.items():
            lines.append(f"| {run} | {test} | "
                         + " | ".join(f"{row.get(c, float('nan')):.3f}" for c in COLUMNS) + " |")
    return "\n".join(lines)


def copy_last(model, loader, device: t.device) -> float:
    """Mean over windows of MSE(e[t+1], e[t]) on real embeddings: the loss of predicting
    "nothing changes", in the same units and weighting as validate's pred."""
    model.eval()
    total, count = 0.0, 0
    with t.no_grad():
        for batch in loader:
            e = model.encode(batch["frames"].to(device))
            total += float(t.nn.functional.mse_loss(e[:, 1:], e[:, :-1])) * e.shape[0]
            count += e.shape[0]
    return total / count


def coverage(train_path, test_path) -> dict:
    """Share of the test file's readable (map, y, x) tiles, and of its maps, found anywhere
    in the training file."""
    def keys(path):
        with h5py.File(path, "r") as f:
            loc = f["location"][:].astype(np.int64)
        loc = loc[loc[:, 0] >= 0]
        return loc[:, 0] * 65536 + loc[:, 1] * 256 + loc[:, 2], loc[:, 0]
    train_tiles, train_maps = keys(train_path)
    test_tiles, test_maps = keys(test_path)
    return {"tiles": float(np.isin(test_tiles, train_tiles).mean()),
            "maps": float(np.isin(test_maps, train_maps).mean())}


def one_step(checkpoint_path: str, data: str, device: t.device) -> dict:
    checkpoint = t.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint["config"]
    model = JEPA(num_frames=config["num_frames"]).to(device)
    model.load_state_dict(checkpoint["jepa"])
    reg = SIGReg().to(device)
    reg.load_state_dict(checkpoint["sigreg"])
    head = None
    if checkpoint.get("coord_head") is not None:
        head = CoordHead(dim=model.dim).to(device)
        head.load_state_dict(checkpoint["coord_head"])
    loader = DataLoader(PokeDataset(data, num_frames=config["num_frames"]), batch_size=64, shuffle=False)
    with t.no_grad():
        total, pred, reg_loss, tiles = validate(model, reg, loader, device, config["regularizer_weight"],
                                                head, config["coord_weight"])
    copy = copy_last(model, loader, device)
    return {"pred": pred, "tiles": tiles, "total": total, "reg": reg_loss,
            "copy_last": copy, "pred_ratio": pred / copy if copy > 0 else float("nan")}


def rollout(checkpoint_path: str, data: str, device: str) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "rollout.json"
        subprocess.run([sys.executable, "-I", "-m", "scripts.rollout_tiles", checkpoint_path, "--data", data,
                        "--horizon", "8", "--context", "1", "--samples", "512", "--split", "alternate",
                        "--out", str(out), "--device", device],
                       check=True, cwd=Path(__file__).resolve().parents[1])
        rows = {row["k"]: row for row in json.loads(out.read_text())["results"]["context1"]}
    return {"rollout1": rows[1]["rollout_tiles"], "rollout8": rows[8]["rollout_tiles"],
            "stay8": rows[8]["stay_tiles"], "map8": rows[8]["map_accuracy"],
            "head1": rows[1]["head_tiles"], "rows": list(rows.values())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="+", required=True, help="NAME=checkpoint.pt")
    parser.add_argument("--tests", nargs="+", required=True, help="NAME=test.h5")
    parser.add_argument("--train", nargs="*", default=[], help="NAME=train.h5, for seen tiles / maps")
    parser.add_argument("--out", default="results/yellow_data_compare.json")
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()
    runs = dict(item.split("=", 1) for item in args.runs)
    tests = dict(item.split("=", 1) for item in args.tests)
    trains = dict(item.split("=", 1) for item in args.train)
    device = t.device(args.device)

    report = {"runs": {}, "checkpoints": runs, "tests": tests, "train": trains}
    for run, checkpoint in runs.items():
        report["runs"][run] = {}
        for test, data in tests.items():
            row = one_step(checkpoint, data, device)
            row.update(rollout(checkpoint, data, args.device))
            if run in trains:
                seen = coverage(trains[run], data)
                row.update(seen_tiles=seen["tiles"], seen_maps=seen["maps"])
            report["runs"][run][test] = row
            print(f"{run} on {test}: " + "  ".join(f"{c}={row.get(c, float('nan')):.3f}" for c in COLUMNS),
                  flush=True)
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps(report, indent=1))
    print(table(report))


if __name__ == "__main__":
    main()
