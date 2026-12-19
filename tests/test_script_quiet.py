"""Quiet points: where a scripted player may take over (poke/script/quiet.py)."""

from types import SimpleNamespace

import pytest

from poke.profile import addr

GOOD = {"wIsInBattle": 0, "wJoyIgnore": 0, "wWalkCounter": 0,
        "wSimulatedJoypadStatesIndex": 0}


class FakeEnv:
    def __init__(self, values, dialog=False):
        self.mem = {addr(name): v for name, v in values.items()}
        self.dialog = dialog
        self.game = SimpleNamespace(ram=SimpleNamespace(in_battle=addr("wIsInBattle")))

    def read_ram(self, a):
        return self.mem.get(a, 0)

    def read_ram_range(self, start, stop):
        from poke.ram import BOX_BOTTOM_RIGHT, BOX_TOP_LEFT, TILE_MAP
        tiles = bytearray(stop - start)
        if self.dialog:
            tiles[12 * 20 + 0 - (TILE_MAP - start)] = BOX_TOP_LEFT
            tiles[17 * 20 + 19 - (TILE_MAP - start)] = BOX_BOTTOM_RIGHT
        return bytes(tiles)


def test_quiet_requires_every_condition():
    from poke.script.quiet import quiet

    assert quiet(FakeEnv(GOOD))
    assert not quiet(FakeEnv(GOOD, dialog=True))
    for name, bad in [("wIsInBattle", 1), ("wJoyIgnore", 0xFC),
                      ("wWalkCounter", 3), ("wSimulatedJoypadStatesIndex", 2)]:
        assert not quiet(FakeEnv({**GOOD, name: bad})), name


class FakeLive:
    def __init__(self):
        self.pad = SimpleNamespace(held=0)

    def save(self):
        return b"x" * 10, ()

    def state_key(self):
        return 1


class FakeChecker(FakeLive):
    def load(self, snapshot):
        pass

    def step(self):
        return (self.v, None, None)


def test_state_saver_waits_for_when(monkeypatch):
    import poke.longplay as lp

    monkeypatch.setattr(lp, "in_sync", lambda share, text: True)
    monkeypatch.setattr(lp, "_screen", lambda rep: b"s")
    live, checker = FakeLive(), FakeChecker()
    ok = {"v": False}
    saver = lp.StateSaver(live, checker, every=100, first=100, when=lambda: ok["v"])
    for v in range(100, 104):
        checker.v = v
        ok["v"] = v >= 103
        saver.on_frame(v, 1.0, 0)
    assert [r["video_frame"] for r in saver.rows] == [103]
    assert saver.rows[0]["mark"] == 100
    assert saver.next_mark == 200


def test_hwy_alone_does_not_make_it_unquiet():
    from poke.script.quiet import quiet

    assert quiet(FakeEnv({**GOOD, "hWY": 0}))      # hWY is 0 in ordinary Yellow overworld walking
    assert quiet(FakeEnv({**GOOD, "hWY": 0x90}))


def _row(i):
    from poke.script.quiet import TRACE_FIELDS
    return {k: (i + j) % 200 for j, k in enumerate(TRACE_FIELDS)}


def test_trace_writer_fill_flush_and_tail(tmp_path):
    import h5py

    from poke.script.quiet import TRACE_FIELDS, TraceWriter

    path = tmp_path / "t.h5"
    w = TraceWriter(path, n=14, flush=5)
    w.record(0, _row(0))
    w.record(1, _row(1))
    w.record(4, _row(4))            # frames 2, 3 were not drawn: they repeat row 4
    assert w.done == 5              # the flush boundary crossed: rows 0-4 are on disk
    w.record(5, _row(5))
    w.record(9, _row(9))            # 6-8 repeat row 9; 10 frames recorded: second flush
    assert w.done == 10
    w.record(10, _row(10))
    assert w.close(14) == 14        # frames 11-13 never drawn: they repeat row 10
    with h5py.File(path) as f:
        assert set(f) == set(TRACE_FIELDS)
        for k in TRACE_FIELDS:
            col = f[k][:]
            assert len(col) == 14
            exp = [_row(i)[k] for i in (0, 1, 4, 4, 4, 5, 9, 9, 9, 9, 10, 10, 10, 10)]
            assert col.tolist() == exp, k


def test_trace_writer_default_rows_is_through_last_frame(tmp_path):
    import h5py

    from poke.script.quiet import TraceWriter

    w = TraceWriter(tmp_path / "t.h5", n=10, flush=4)
    for v in (0, 2, 3):
        w.record(v, _row(v))
    assert w.close() == 4
    with h5py.File(tmp_path / "t.h5") as f:
        assert len(f["map"]) == 4


def test_real_trace_tail_is_what_close_limit_writes():
    """data/human/trace_yellow.h5 (read-only): the replay ends 2 frames before
    the video does, so close(limit) repeats the last drawn row for them."""
    from pathlib import Path

    import h5py
    import pytest

    from poke.script.quiet import TRACE_FIELDS

    path = Path("data/human/trace_yellow.h5")
    if not path.is_file() or path.is_symlink():
        pytest.skip("needs the Step 6 trace")
    with h5py.File(path) as f:
        assert len(f["quiet"]) == 1_485_634
        for k in TRACE_FIELDS:
            col = f[k][-3:]
            assert col[1] == col[0] and col[2] == col[0], k
