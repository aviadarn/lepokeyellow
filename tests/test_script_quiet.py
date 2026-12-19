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


def _rom_ok() -> bool:
    from pathlib import Path

    from poke.profile import ROM
    return Path(ROM).is_file()


def _header_env(cur_map, header_of):
    """FakeEnv on wCurMap `cur_map` with the loaded header of map `header_of`."""
    from poke.script.maptiles import header

    env = FakeEnv({**GOOD, "wCurMap": cur_map})
    for k, b in enumerate(header(header_of)):
        env.mem[addr("wCurMapTileset") + k] = b
    return env


@pytest.mark.skipif(not _rom_ok(), reason="needs the ROM")
def test_mid_warp_is_not_quiet():
    """v1 leg 201's target: Cerulean's id (3) over the Pokecenter's door tile,
    Cerulean Pokecenter's (64) header still loaded: the warp's fade."""
    from poke.script.quiet import mid_warp, quiet

    assert quiet(_header_env(3, 3)) and not mid_warp(_header_env(3, 3))
    env = _header_env(3, 64)
    assert mid_warp(env) and not quiet(env)
    env = _header_env(64, 64)
    env.mem[addr("wCurMapTextPtr")] ^= 0xFF          # maps swap their text pointer: no warp
    assert quiet(env)
    env = FakeEnv({**GOOD, "wCurMap": 38, "wCurMapTileset": 4})
    assert quiet(env)                                # Oak's speech: no map loaded yet, no warp
    env = _header_env(3, 3)
    env.mem[addr("wMovementFlags")] = 0x5            # landed on Cerulean's Pokecenter door, the
    assert mid_warp(env) and not quiet(env)          # step out of it still to come
    env.mem[addr("wMovementFlags")] = 0x4            # standing on a warp tile (an exit mat): quiet
    assert quiet(env)


def test_before_jump_marks_frames_ahead_of_a_same_map_jump():
    from poke.script.quiet import before_jump

    # the door of a Pokecenter: (64, 7, 4), then Cerulean's id over that tile for
    # 4 frames, then the arrival (3, 17, 19), a step (3, 18, 19), 70 frames still,
    # then a jump far away (a warp pad) after more than the window
    maps = [64, 3, 3, 3, 3, 3, 3] + [3] * 70 + [3]
    ys = [7, 7, 7, 7, 7, 17, 18] + [18] * 70 + [2]
    xs = [4, 4, 4, 4, 4, 19, 19] + [19] * 70 + [2]
    got = before_jump(maps, ys, xs, window=60)
    assert got[1:5].all()                            # the new id over the old tile
    assert not got[0]                                # next change is a map change
    assert not got[5]                                # next change is one step
    assert not got[6] and got[-2] and got[-60] and not got[-62]


@pytest.mark.skipif(not _rom_ok(), reason="needs the ROM")
def test_leg_targets_before_badge2_are_not_mid_warp():
    """No leg before badge 2 ends mid-warp (in v1 legs 34, 128, 141, 157 and 201
    did): not by RAM (mid_warp of the target state) and not by the trace (a
    same-map jump right after the target frame)."""
    import json
    from pathlib import Path

    import h5py

    from poke.profile import ROM
    from poke.script.quiet import before_jump, mid_warp

    legs_path, trace_path = Path("data/scripted/legs.json"), Path("data/human/trace_yellow.h5")
    states = Path("states/longplay/yellow_quiet")
    if not (legs_path.exists() and trace_path.exists() and states.exists()):
        pytest.skip("needs the leg table, trace and quiet states")
    meta = json.loads(legs_path.read_text())
    legs = meta["legs"][:meta["BADGE2_LEG"]]
    with h5py.File(trace_path) as f:
        last = legs[-1]["f1"] + 200
        jump = before_jump(f["map"][:last], f["y"][:last], f["x"][:last])
    assert [leg["k"] for leg in legs if jump[leg["f1"]]] == []
    from poke.env import PokeEnv
    nxt = {leg["k"]: leg for leg in meta["legs"]}
    env = PokeEnv(ROM, str(states / legs[0]["state"]), color=True)
    try:
        bad = []
        for leg in legs:
            with open(states / nxt[leg["k"] + 1]["state"], "rb") as f:
                env.pyboy.load_state(f)
            if mid_warp(env):
                bad.append(leg["k"])
    finally:
        env.close()
    assert bad == []
