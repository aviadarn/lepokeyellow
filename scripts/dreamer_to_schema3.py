"""PokeDreamer-schema chunks -> the repo's schema-3 HDF5, which scripts/train.py reads.

One PokeDreamer step (24 game frames) becomes one schema-3 frame:
  * grey: luminance snapped to the DMG greys (0, 85, 153, 255), the rule
    scripts/export_video.greys uses, ties going to the darker grey as its argmin does;
  * actions: the 6-button multihot of poke.actions.BUTTON_ORDER. PokeDreamer's START
    and "pass" have no button there and become all zero (counted);
  * location: (map, y, x) from the RAM probes, -1 where a step's probes are unknown.

Episodes follow `episode_starts` and continue across chunk files.
"""
from __future__ import annotations

import functools
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from poke.actions import BUTTON_ORDER
from poke.writer import EpisodeWriter

DMG_GREYS = np.array([0, 85, 153, 255], np.uint8)
#: Midpoints between neighbouring greys; searchsorted(side="left") sends a tie down.
_MIDPOINTS = np.array([42.5, 119.0, 204.0], np.float32)
DREAMER_ACTIONS = ("down", "left", "right", "up", "a", "b", "start", None)
_TO_BUTTON = np.array([BUTTON_ORDER.index(b) if b in BUTTON_ORDER else -1 for b in DREAMER_ACTIONS])
START_KEYS = ("frame_index", "longplay_frames", "state_ids")
STEP_KEYS = ("obs", "actions", "map_ids", "ys", "xs", "probes_known", "party_counts") + START_KEYS


def grey(obs: np.ndarray) -> np.ndarray:
    """(T, 144, 160, 3) uint8 RGB -> (T, 144, 160) uint8 DMG grey."""
    rgb = obs.astype(np.float32)
    lum = rgb[..., 0] * 0.299 + rgb[..., 1] * 0.587 + rgb[..., 2] * 0.114
    return DMG_GREYS[np.searchsorted(_MIDPOINTS, lum, side="left")]


def multihot(actions: np.ndarray) -> np.ndarray:
    """PokeDreamer action indices (T,) -> (T, 6) uint8 over BUTTON_ORDER."""
    out = np.zeros((len(actions), len(BUTTON_ORDER)), np.uint8)
    button = _TO_BUTTON[np.asarray(actions, np.int64)]
    rows = np.flatnonzero(button >= 0)
    out[rows, button[rows]] = 1
    return out


def location(chunk) -> np.ndarray:
    """(T, 3) int16 (map, y, x); the whole row -1 where probes_known is False."""
    loc = np.stack([chunk["map_ids"], chunk["ys"], chunk["xs"]], axis=1).astype(np.int16)
    if "probes_known" in chunk:
        loc[~np.asarray(chunk["probes_known"], bool)] = -1
    return loc


@dataclass
class Episode:
    parts: list[tuple[Path, int, int]]
    start: dict[str, int] = field(default_factory=dict)
    source: str = ""

    @property
    def length(self) -> int:
        return sum(hi - lo for _, lo, hi in self.parts)


def index_episodes(folder: Path, source: str | None = None) -> list[Episode]:
    """Every episode in a folder of transitions_*.npz, in file order. Reads only the
    small per-step arrays (never `obs`)."""
    folder = Path(folder)
    source = source or folder.name
    episodes: list[Episode] = []
    current: Episode | None = None
    for path in sorted(folder.glob("transitions_*.npz")):
        with np.load(path) as z:
            starts = z["episode_starts"].astype(bool)
            keys = {k: z[k] for k in START_KEYS if k in z.files}
        n = len(starts)
        bounds = np.flatnonzero(starts).tolist()
        if not bounds or bounds[0] != 0:
            if current is None:
                bounds = [0] + bounds
            else:
                current.parts.append((path, 0, bounds[0] if bounds else n))
        for i, s in enumerate(bounds):
            e = bounds[i + 1] if i + 1 < len(bounds) else n
            current = Episode([(path, s, e)], {k: int(v[s]) for k, v in keys.items()}, source)
            episodes.append(current)
    return episodes


@functools.lru_cache(maxsize=2)
def _load(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in STEP_KEYS if k in z.files}


def steps(ep: Episode, lo: int = 0, hi: int | None = None) -> dict[str, np.ndarray]:
    """The episode's per-step arrays for steps [lo, hi) of the episode."""
    hi = ep.length if hi is None else hi
    pieces: dict[str, list[np.ndarray]] = {}
    offset = 0
    for path, a, b in ep.parts:
        take_lo, take_hi = max(lo - offset, 0), min(hi - offset, b - a)
        if take_lo < take_hi:
            for k, v in _load(path).items():
                pieces.setdefault(k, []).append(v[a + take_lo:a + take_hi])
        offset += b - a
    return {k: np.concatenate(v) for k, v in pieces.items()}


def write_sets(pieces: list[tuple[str, Episode, int, int]], paths: dict[str, Path], rom: Path) -> dict[str, dict]:
    """Write each (dest, episode, lo, hi) piece as one schema-3 episode into paths[dest],
    all destinations in one pass over the chunk files."""
    writers = {name: EpisodeWriter(path, rom=rom, state=rom, act_frames=24, seed=0,
                                   game="yellow", task=f"compare_{name}")
               for name, path in paths.items()}
    stats = {name: {"steps": 0, "episodes": 0, "start_or_pass": 0, "sources": {}} for name in paths}
    order = sorted(pieces, key=lambda p: (str(p[1].parts[0][0]), p[1].parts[0][1], p[2]))
    try:
        for name, ep, lo, hi in order:
            s = steps(ep, lo, hi)
            frames, actions, loc = grey(s["obs"]), multihot(s["actions"]), location(s)
            party = s.get("party_counts", np.full(len(actions), 255, np.uint8))
            writer = writers[name]
            for t in range(len(actions)):
                writer.add_step(frames[t][..., None], actions[t], party_count=int(party[t]),
                                location=tuple(int(v) for v in loc[t]))
            first = ep.parts[0]
            writer.end_episode(kind=ep.source[:8], name=f"{first[0].stem[-4:]}:{first[1]}+{lo}"[:24])
            st = stats[name]
            st["steps"] += hi - lo
            st["episodes"] += 1
            st["start_or_pass"] += int((multihot(s["actions"]).sum(1) == 0).sum())
            st["sources"][ep.source] = st["sources"].get(ep.source, 0) + hi - lo
    finally:
        for writer in writers.values():
            writer.close()
    return stats
