"""Replay a verified longplay from power-on and keep what it passes through.

The labels of a longplay (`buttons_repaired` plus the recorded `state_writes`)
replay the whole video in PyBoy, judged frame by frame against it, exactly as
scripts/repair_labels.py verified them. Along the way this module:

  * reads the video in a sliding window (`RollingVideo`): the whole video's
    distinct frames are ~12 GB, a window of 50,000 frames ~0.4 GB;
  * keeps the loss rule of `Search.play` (`replay`): RUN frames out of sync
    in a row, from `judge_from` on, end the replay at the first of them;
  * reads the per-step RAM probes of poke.dreamer straight off the emulator
    (`MemoryView`, `probe_ram`), so a video export can carry them;
  * saves real game states every `every` video frames (`StateSaver`), each at
    a judged, in-sync frame, and checks it reloads: another emulator loaded
    with it plays the next frame to the same screen and memory.

Nothing here is specific to Yellow: addresses come from poke.games / the
POKE_GAME profile, and the judge is the repo's (scripts/sync_opening.py).
"""

from __future__ import annotations

import io

import numpy as np

from poke.dreamer import event_flag_count
from poke.ram import (badge_count, coords, cur_map, dialog_open, facing, in_battle, party_count,
                      party_hp, party_levels)
from scripts.sync_opening import SNAP_BAD_MAX, _long_unjudged, in_sync

RUN = 20            # scripts/repair_labels.RUN: frames out of sync in a row that lose sync


class RollingVideo:
    """`VideoWindow`'s interface over a whole video, holding only a window of
    its distinct frames, reloaded as the replay moves on (and `margin` frames
    back, for the judge's slack and the text check)."""

    def __init__(self, h5, window: int = 50_000, margin: int = 64):
        self.h5, self.window, self.margin = h5, window, margin
        self.first = 0
        self.refs = np.asarray(h5["frame_ref"][:], np.int64)
        self.bad = (np.asarray(h5["snap_bad"][:], np.float32) if "snap_bad" in h5
                    else np.zeros(len(self.refs), np.float32))
        self.long = _long_unjudged(h5, 0, len(self.refs))
        self._lo = self._hi = self._low = 0
        self._unique = None

    def __len__(self) -> int:
        return len(self.refs)

    def unjudged(self, v: int) -> bool:
        return bool(self.bad[v] > SNAP_BAD_MAX)

    def off_palette(self, v: int) -> bool:
        return bool(self.long[v])

    def _hold(self, lo: int, hi: int) -> None:
        """Make frames [lo, hi) resident."""
        if self._unique is not None and self._lo <= lo and hi <= self._hi:
            return
        a = max(lo - self.margin, 0)
        b = min(max(hi, a + self.window), len(self))
        refs = self.refs[a:b]
        low = int(refs.min())
        self._unique = self.h5["uframes"][low:int(refs.max()) + 1]
        self._lo, self._hi, self._low = a, b, low

    def __getitem__(self, v):
        if isinstance(v, slice):
            start, stop, _ = v.indices(len(self))
            self._hold(start, stop)
            return self._unique[self.refs[start:stop] - self._low]
        if not 0 <= v < len(self):
            raise IndexError(f"video frame {v} is outside the video")
        self._hold(v, v + 1)
        return self._unique[self.refs[v] - self._low]


def replay(rep, limit: int, judge_from: int, run: int = RUN, on_frame=None) -> int:
    """Play `rep` (a Replayer, its masks and writes set) to video frame
    `limit`: the video frame where sync is lost, or `limit`. `Search.play`'s
    rule, without its bookkeeping. `on_frame(v, share, text)` is called after
    each tick that drew video frame `v` (share None: not judged)."""
    bad, first_bad = 0, None
    while True:
        out = rep.step()
        # The replayer's lists of draws grow every frame; Search.play clears them.
        for name in ("reads", "drawn", "checked"):
            items = getattr(rep, name, None)
            if items:
                items.clear()
        if out is None:
            if rep.e + rep.offset >= limit:
                return limit
            continue
        v, share, text = out
        if v >= limit:
            return limit
        if on_frame is not None:
            on_frame(v, share, text)
        if share is None:
            continue
        if not in_sync(share, text) and v >= judge_from:
            bad += 1
            first_bad = v if first_bad is None else first_bad
            if bad >= run:
                return first_bad
        else:
            bad, first_bad = 0, None


class MemoryView:
    """What poke.ram's readers need from an env, over a bare PyBoy."""

    def __init__(self, pyboy, game):
        self.pyboy, self.game = pyboy, game

    def read_ram(self, addr: int) -> int | None:
        try:
            return self.pyboy.memory[addr]
        except Exception:
            return None

    def read_ram_range(self, start: int, stop: int) -> bytes:
        return bytes(self.pyboy.memory[start:stop])


#: probe_ram's fields: name -> (dtype, per-frame shape, value when unknown).
PROBES = {
    "map_ids": (np.uint8, (), 255), "xs": (np.uint8, (), 255), "ys": (np.uint8, (), 255),
    "facings": (np.uint8, (), 255), "in_battles": (np.bool_, (), False),
    "dialog_opens": (np.bool_, (), False), "badges": (np.uint8, (), 255),
    "party_hps": (np.int16, (6,), -1), "party_max_hps": (np.int16, (6,), -1),
    "party_counts": (np.uint8, (), 255), "party_levels": (np.uint8, (6,), 255),
    "event_flag_counts": (np.uint16, (), 65535),
}


def probe_ram(env) -> dict:
    """poke.dreamer.probe without the screen."""
    y, x = coords(env)
    hp, max_hp = party_hp(env)
    return {"map_ids": cur_map(env) or 0, "xs": x or 0, "ys": y or 0, "facings": facing(env),
            "in_battles": in_battle(env), "dialog_opens": dialog_open(env),
            "badges": badge_count(env), "party_hps": hp, "party_max_hps": max_hp,
            "party_counts": party_count(env), "party_levels": party_levels(env),
            "event_flag_counts": event_flag_count(env)}


def _screen(rep) -> bytes:
    return np.asarray(rep.pyboy.screen.ndarray[:, :, :3]).tobytes()


class StateSaver:
    """`replay`'s on_frame: a save state at the first judged, in-sync frame
    at or after each mark (`first`, `first + every`, ...), checked on the
    next frame by `checker` (another Replayer, on another emulator): loaded
    with the save, it must draw that frame with the same screen and the same
    state key as the live replay. `when` (a no-argument callable), if given,
    must also hold: the state is kept at the first such frame at or after a
    mark. `rows` holds each state: its mark, video
    frame, the PyBoy state bytes (`blob`) and the check's result."""

    def __init__(self, live, checker, every: int, first: int = 0, describe=None, when=None):
        self.live, self.checker, self.every = live, checker, every
        self.next_mark, self.describe, self.when = first, describe, when
        self.rows: list[dict] = []
        self._pending: tuple | None = None

    def on_frame(self, v: int, share, text) -> None:
        if self._pending is not None:
            row, snapshot = self._pending
            self._pending = None
            self.checker.load(snapshot)
            out = self.checker.step()
            row["reload_ok"] = bool(out is not None and out[0] == v
                                    and _screen(self.checker) == _screen(self.live)
                                    and self.checker.state_key() == self.live.state_key())
        if v < self.next_mark or share is None or not in_sync(share, text):
            return
        if self.when is not None and not self.when():
            return          # the mark stays due: the next frame where `when` holds
        snapshot = self.live.save()
        row = {"mark": self.next_mark, "video_frame": v, "share": float(share), "text": int(text),
               "in_sync": True, "held": int(self.live.pad.held), "blob": snapshot[0],
               "reload_ok": None}
        if self.describe is not None:
            row.update(self.describe(self.live))
        self.rows.append(row)
        self._pending = (row, snapshot)
        while self.next_mark <= v:
            self.next_mark += self.every


def blob_bytes(pyboy) -> bytes:
    buffer = io.BytesIO()
    pyboy.save_state(buffer)
    return buffer.getvalue()
