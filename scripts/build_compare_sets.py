"""Leak-free train/test sets from three Yellow sources, for the three-run JEPA comparison.

Sources (PokeDreamer chunks under --sources): longplay (the verified video, per-step
`frame_index`), branches (play from longplay states, per-episode `longplay_frames`) and
teleport (the older set, per-episode `state_ids`).

Test = game time no run trains on: eight windows over the longplay's video frames
(2.5 % each), with a guard either side that nobody gets. Longplay steps are split by
their own frame; a branch goes wherever its start state was saved. Teleport holds out
10 % of its start states. Then three training sets of equal size:
  A teleport, B branches, C all longplay-train + half the rest each from A's and B's pools.

  uv run python -m scripts.build_compare_sets --out data/compare
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from scripts.dreamer_to_schema3 import Episode, index_episodes, steps, write_sets

Piece = tuple[Episode, int, int]


def windows(n_frames: int, k: int = 8, share: float = 0.025) -> list[tuple[int, int]]:
    size = round(share * n_frames)
    step = n_frames // k
    first = n_frames // (2 * k) - size // 2
    return [(first + i * step, first + i * step + size) for i in range(k)]


def zone(frame: int, wins, guard: int = 600) -> str:
    if any(lo <= frame < hi for lo, hi in wins):
        return "test"
    if any(lo - guard <= frame < hi + guard for lo, hi in wins):
        return "guard"
    return "train"


def _zones(frames: np.ndarray, wins, guard: int) -> np.ndarray:
    out = np.full(len(frames), "train", dtype=object)
    for lo, hi in wins:
        out[(frames >= lo - guard) & (frames < hi + guard)] = "guard"
    for lo, hi in wins:
        out[(frames >= lo) & (frames < hi)] = "test"
    return out


def split_longplay(episodes: list[Episode], wins, guard: int = 600) -> tuple[list[Piece], list[Piece]]:
    train, test = [], []
    for ep in episodes:
        z = _zones(steps(ep)["frame_index"].astype(np.int64), wins, guard)
        edges = np.flatnonzero(z[1:] != z[:-1]) + 1
        for lo, hi in zip(np.r_[0, edges], np.r_[edges, len(z)]):
            {"train": train, "test": test}.get(z[lo], []).append((ep, int(lo), int(hi)))
    return train, test


def split_branches(episodes: list[Episode], wins, guard: int = 600) -> tuple[list[Piece], list[Piece]]:
    train, test = [], []
    for ep in episodes:
        z = zone(ep.start["longplay_frames"], wins, guard)
        {"train": train, "test": test}.get(z, []).append((ep, 0, ep.length))
    return train, test


def split_teleport(episodes: list[Episode], share: float, rng) -> tuple[list[Piece], list[Piece]]:
    states = sorted({ep.start["state_ids"] for ep in episodes})
    held = set(rng.choice(states, size=max(1, round(share * len(states))), replace=False).tolist())
    train = [(ep, 0, ep.length) for ep in episodes if ep.start["state_ids"] not in held]
    test = [(ep, 0, ep.length) for ep in episodes if ep.start["state_ids"] in held]
    return train, test


def cap(pieces: list[Piece], limit: int, rng) -> list[Piece]:
    """Whole pieces in shuffled order until they reach `limit` steps; all of them if short."""
    out, total = [], 0
    for i in rng.permutation(len(pieces)):
        if total >= limit:
            break
        out.append(pieces[i])
        total += pieces[i][2] - pieces[i][1]
    return out


def steps_of(pieces: list[Piece]) -> int:
    return sum(hi - lo for _, lo, hi in pieces)


def split_for_probe(path: Path, share: float = 0.6) -> None:
    """Cut every episode of a test file into a head (the first `share`) and a tail,
    as consecutive episodes: even ones fit rollout_tiles' position probe, odd ones are
    measured (`--split alternate`). Episodes from held-out stretches of the game reach
    maps no other test episode shows, so a random episode split measures the probe on
    maps it never saw; head/tail keeps every measured map in the probe's data."""
    with h5py.File(path, "a") as f:
        episodes, meta = f["episodes"][:], f["episode_meta"][:]
        rows, metas = [], []
        for (start, length), m in zip(episodes, meta):
            head = int(round(int(length) * share))
            rows += [[int(start), head], [int(start) + head, int(length) - head]]
            metas += [m, m]
        del f["episodes"], f["episode_meta"]
        f["episodes"] = np.array(rows, np.int64)
        f["episode_meta"] = np.array(metas, dtype=meta.dtype)
        f.attrs["probe_split"] = f"alternate:{share}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", default="data/sources")
    parser.add_argument("--out", default="data/compare")
    parser.add_argument("--rom", default="pokeyellow.gbc")
    parser.add_argument("--train-steps", type=int, default=450_000)
    parser.add_argument("--test-cap", type=int, default=20_000)
    parser.add_argument("--guard", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    src, out = Path(args.sources), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    longplay = index_episodes(src / "longplay", "longplay")
    branches = index_episodes(src / "branches", "branches")
    teleport = index_episodes(src / "teleport", "teleport")
    last = steps(longplay[-1])["frame_index"]
    n_frames = int(last.max()) + 24
    wins = windows(n_frames)
    starts = np.array([ep.start["longplay_frames"] for ep in branches])
    print(f"longplay {len(longplay)} episodes / {n_frames} video frames; branches {len(branches)} "
          f"(start frames {starts.min()}-{starts.max()}); teleport {len(teleport)}", flush=True)

    lp_train, lp_test = split_longplay(longplay, wins, args.guard)
    br_train, br_test = split_branches(branches, wins, args.guard)
    tp_train, tp_test = split_teleport(teleport, 0.1, rng)

    half = (args.train_steps - steps_of(lp_train)) // 2
    sets = {
        "test_longplay": cap(lp_test, args.test_cap, rng),
        "test_branch": cap(br_test, args.test_cap, rng),
        "test_teleport": cap(tp_test, args.test_cap, rng),
        "train_A": cap(tp_train, args.train_steps, rng),
        "train_B": cap(br_train, args.train_steps, rng),
        "train_C": lp_train + cap(tp_train, half, rng) + cap(br_train, half, rng),
    }
    for name, pieces in sets.items():
        print(f"{name}: {len(pieces)} episodes, {steps_of(pieces)} steps", flush=True)

    flat = [(name, ep, lo, hi) for name, pieces in sets.items() for ep, lo, hi in pieces]
    stats = write_sets(flat, {name: out / f"{name}.h5" for name in sets}, Path(args.rom))
    for name in sets:
        if name.startswith("test_"):
            split_for_probe(out / f"{name}.h5")
    manifest = {
        "windows": wins, "guard": args.guard, "n_frames": n_frames, "seed": args.seed,
        "pools": {"longplay_train": steps_of(lp_train), "longplay_test": steps_of(lp_test),
                  "branch_train": steps_of(br_train), "branch_test": steps_of(br_test),
                  "branch_dropped_in_guard": len(branches) - len(br_train) - len(br_test),
                  "teleport_train": steps_of(tp_train), "teleport_test": steps_of(tp_test)},
        "files": stats,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest["files"], indent=1))


if __name__ == "__main__":
    main()
