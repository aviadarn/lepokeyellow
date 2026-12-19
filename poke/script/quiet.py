"""When a scripted player may take over from the replay: nothing is mid-flight."""

from __future__ import annotations

from poke.profile import addr
from poke.ram import dialog_open, in_battle

TRACE_FIELDS = ("map", "y", "x", "facing", "battle", "dialog", "window", "joy_ignore",
                "walk_counter", "menu_item", "text_box_id", "held", "quiet")


def _byte(env, name: str) -> int:
    value = env.read_ram(addr(name))
    return 0 if value is None else int(value)


#: the bytes of the loaded map's header that name it: tileset, height, width and
#: block data pointer (the text pointer is left out: maps swap it at run time)
HEADER_KEY = 5
#: a same-map coordinate jump this many frames ahead marks a frame mid-warp
JUMP_WINDOW = 60


def map_loaded(env) -> bool:
    """The game has entered a map: wCurMapHeight and wCurMapWidth are set (both
    0 before the first one, through the title screen, Oak's speech and naming)."""
    return _byte(env, "wCurMapHeight") != 0 and _byte(env, "wCurMapWidth") != 0


#: wMovementFlags bit 0 (pret BIT_STANDING_ON_DOOR): WarpFound2 sets it as a warp
#: lands; PlayerStepOutFromDoor clears it at once, or after the step out of a door
STANDING_ON_DOOR = 1 << 0


def mid_warp(env) -> bool:
    """A warp is under way, from the step onto its tile to the arrival:
      * wCurMap already names the destination while the map loaded is still the
        one the player left. WarpFound2 sets wCurMap, then fades out (~36
        frames, the coordinates still on the old map's warp tile, the joypad
        not yet ignored), and only then does LoadMapHeader copy the new header
        to wCurMapTileset... So: the loaded header's tileset, size and block
        data pointer are not the ROM header of wCurMap.
      * the arrival is not over: wMovementFlags' standing-on-door bit, set as
        the warp lands, still up -- a 3-frame lull with the joypad live before
        the game walks the player out of a door (wJoyIgnore then), or just
        clears the bit elsewhere. v1 states sat on such lulls on door tiles,
        a place no settled run can stand on (a door warps when stepped on).
    No map loaded yet is no warp."""
    if not map_loaded(env):
        return False
    if _byte(env, "wMovementFlags") & STANDING_ON_DOOR:
        return True
    from poke.script.maptiles import header, rom_available

    if not rom_available():
        return False
    want = header(_byte(env, "wCurMap"))
    base = addr("wCurMapTileset")
    loaded = bytes(_byte_at(env, base + k) for k in range(HEADER_KEY))
    return want is not None and loaded != want[:HEADER_KEY]


def _byte_at(env, address: int) -> int:
    value = env.read_ram(address)
    return 0 if value is None else int(value)


def quiet(env) -> bool:
    """No battle, no dialog, no ignored joypad, no walk in
    progress, no simulated joypad script running, not mid-warp."""
    return (not in_battle(env) and not dialog_open(env)
            and _byte(env, "wJoyIgnore") == 0
            and _byte(env, "wWalkCounter") == 0
            and _byte(env, "wSimulatedJoypadStatesIndex") == 0
            and not mid_warp(env))


def before_jump(maps, ys, xs, window: int = JUMP_WINDOW):
    """Per frame: the position's next change, within `window` frames, is a jump
    of more than one tile on the same map. Such a frame is mid-warp whatever RAM
    says: a warp whose two ends share a map id (a warp pad), or one whose old
    and new headers agree. Takes the trace's map, y, x columns."""
    import numpy as np

    m, y, x = (np.asarray(a).astype(np.int64) for a in (maps, ys, xs))
    n = len(m)
    out = np.zeros(n, bool)
    if n < 2:
        return out
    change = np.flatnonzero((m[1:] != m[:-1]) | (y[1:] != y[:-1]) | (x[1:] != x[:-1])) + 1
    nxt = np.searchsorted(change, np.arange(n), side="right")   # first change after each frame
    has = nxt < len(change)
    at = np.where(has, change[np.minimum(nxt, len(change) - 1)], 0)
    prev = np.maximum(at - 1, 0)
    jump = (has & (at - np.arange(n) <= window) & (m[at] == m[prev])
            & (np.abs(y[at] - y[prev]) + np.abs(x[at] - x[prev]) > 1))
    out[:] = jump
    return out


def trace_row(env, held: int, is_quiet: bool | None = None) -> dict:
    """One video frame of the trace: TRACE_FIELDS -> int. `is_quiet` overrides
    the quiet column (the state saver's own predicate)."""
    from poke.ram import coords, cur_map, facing

    y, x = coords(env)
    is_quiet = quiet(env) if is_quiet is None else is_quiet
    return {"map": cur_map(env) or 0, "y": y or 0, "x": x or 0, "facing": facing(env),
            "battle": int(in_battle(env)), "dialog": int(dialog_open(env)),
            "window": _byte(env, "hWY"), "joy_ignore": _byte(env, "wJoyIgnore"),
            "walk_counter": _byte(env, "wWalkCounter"),
            "menu_item": _byte(env, "wCurrentMenuItem"), "text_box_id": _byte(env, "wTextBoxID"),
            "held": int(held), "quiet": int(is_quiet)}


class TraceWriter:
    """Per-video-frame columns of `trace_row`, one h5 dataset per TRACE_FIELDS
    name, appended in chunks of `flush` frames. A video frame the replay
    passed without drawing repeats the row before it."""

    def __init__(self, path, n: int, flush: int = 50_000, **attrs):
        import h5py
        import numpy as np

        self.n, self.flush_every = n, flush
        self.cols = {k: np.zeros(n, np.uint16 if k == "x" else np.uint8) for k in TRACE_FIELDS}
        self.file = h5py.File(path, "w")
        self.file.attrs.update(attrs)
        self.sets = {k: self.file.create_dataset(k, shape=(0,), maxshape=(None,),
                                                 dtype=self.cols[k].dtype, chunks=(flush,))
                     for k in TRACE_FIELDS}
        self.last, self.done = -1, 0

    def record(self, v: int, row: dict) -> None:
        for k in TRACE_FIELDS:
            self.cols[k][self.last + 1:v + 1] = row[k]     # a skipped frame repeats this row
        self.last = v
        if self.last + 1 - self.done >= self.flush_every:
            self._write(self.last + 1)

    def _write(self, upto: int) -> None:
        for k, ds in self.sets.items():
            ds.resize(upto, axis=0)
            ds[self.done:upto] = self.cols[k][self.done:upto]
        self.file.flush()
        self.done = upto

    def close(self, rows: int | None = None) -> int:
        """Write what is left, `rows` frames in all (default: through the
        last recorded one); returns the number of rows."""
        rows = self.last + 1 if rows is None else rows
        for k in TRACE_FIELDS:      # frames the replay ended before drawing repeat the last row
            self.cols[k][self.last + 1:rows] = self.cols[k][self.last]
        self._write(rows)
        self.file.close()
        return rows
