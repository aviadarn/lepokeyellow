"""Leg table of the scripted player: one leg per pair of consecutive quiet
states of the verified longplay, with target state and class (pregame, play,
cut, blackout, cutscene: poke/script/legs.py; pregame = the start state has
no map loaded yet, poke/script/quiet.map_loaded).

  .venv/bin/python -m scripts.script_leg_table
"""

from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import h5py
import numpy as np

from poke.profile import ROM
from poke.script.legs import cutscene_at, leg_class, leg_writes, target_of
from poke.script.quiet import map_loaded


def badge2_leg(badges_at_end: list[int]) -> int:
    """The last leg index whose badges_at_end < 2, plus one."""
    return max((k for k, b in enumerate(badges_at_end) if b < 2), default=-1) + 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--states", default="states/longplay/yellow_quiet")
    parser.add_argument("--labels", default="data/human/labels_yellow.h5")
    parser.add_argument("--probes", default="data/human/probes_yellow.h5")
    parser.add_argument("--trace", default="data/human/trace_yellow.h5")
    parser.add_argument("--out", default="data/scripted/legs.json")
    args = parser.parse_args()

    from poke.env import PokeEnv

    t0 = time.time()
    root = Path(args.states)
    rows = json.loads((root / "states.json").read_text())["rows"]
    with h5py.File(args.labels, "r") as f:
        writes = f["state_writes"][:].astype(np.int64)
    with h5py.File(args.probes, "r") as f:
        counts, hps = f["party_counts"][:], f["party_hps"][:]
    frames = writes[:, 0]
    with h5py.File(args.trace, "r") as f:
        trace = {k: f[k][:] for k in ("joy_ignore", "dialog", "battle", "map", "y", "x")}

    targets: dict[int, dict] = {}
    loaded: dict[int, bool] = {}

    def target(i: int) -> dict:
        if i not in targets:
            env = PokeEnv(ROM, str(root / rows[i]["file"]), color=True)
            try:
                env.reset()         # loads the state; reads before it see an empty machine
                targets[i] = target_of(env)
                loaded[i] = map_loaded(env)
            finally:
                env.close()
        return targets[i]

    legs = []
    for k in range(len(rows) - 1):
        f0, f1 = rows[k]["video_frame"], rows[k + 1]["video_frame"]
        # (f0, f1]: the write at f is already inside the state saved at f; the HP probe of
        # frame f is read after that frame too, so the HP scan takes the same frames
        target(k)                   # the start state: has the player had control yet?
        cls = leg_class([tuple(w) for w in leg_writes(frames, writes, f0, f1)],
                        (counts[f0 + 1:f1 + 1], hps[f0 + 1:f1 + 1]),
                        cutscene=cutscene_at(trace, f1), pregame=not loaded[k])
        legs.append({"k": k, "state": rows[k]["file"], "f0": f0, "f1": f1, "cls": cls,
                     "target": target(k + 1), "badges_at_end": rows[k + 1]["badges"]})
        targets.pop(k, None)
        loaded.pop(k, None)
    per_class = dict(Counter(leg["cls"] for leg in legs))
    boundary = badge2_leg([leg["badges_at_end"] for leg in legs])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"n_legs": len(legs), "class_counts": per_class,
                               "BADGE2_LEG": boundary, "legs": legs}))
    print(f"{len(legs)} legs, classes {per_class}, BADGE2_LEG {boundary}, "
          f"{time.time() - t0:.0f} s -> {out}")


if __name__ == "__main__":
    main()
