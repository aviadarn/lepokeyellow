"""When a scripted player may take over from the replay: nothing is mid-flight."""

from __future__ import annotations

from poke.profile import addr
from poke.ram import dialog_open, in_battle

TRACE_FIELDS = ("map", "y", "x", "facing", "battle", "dialog", "window", "joy_ignore",
                "walk_counter", "menu_item", "text_box_id", "held", "quiet")
WINDOW_HIDDEN = 0x90        # hWY at or above this: the window layer is off screen


def _byte(env, name: str) -> int:
    value = env.read_ram(addr(name))
    return 0 if value is None else int(value)


def quiet(env) -> bool:
    """No battle, no dialog, window hidden, no ignored joypad, no walk in
    progress, no simulated joypad script running."""
    return (not in_battle(env) and not dialog_open(env)
            and _byte(env, "hWY") >= WINDOW_HIDDEN
            and _byte(env, "wJoyIgnore") == 0
            and _byte(env, "wWalkCounter") == 0
            and _byte(env, "wSimulatedJoypadStatesIndex") == 0)


def trace_row(env, held: int) -> dict:
    """One video frame of the trace: TRACE_FIELDS -> int."""
    from poke.ram import coords, cur_map, facing

    y, x = coords(env)
    is_quiet = quiet(env)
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
