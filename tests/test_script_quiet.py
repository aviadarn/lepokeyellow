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
