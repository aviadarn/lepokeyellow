"""Legs: targets and classes between consecutive quiet states (poke/script/legs.py)."""

import numpy as np

from poke.profile import addr
from poke.script import legs

CARD_KEY, POTION = legs.ITEM_IDS["CARD_KEY"], 0x14


class FakeEnv:
    def __init__(self, mem):
        self.mem = dict(mem)

    def read_ram(self, a):
        return self.mem.get(a, 0)

    def read_ram_range(self, start, stop):
        return bytes(self.mem.get(a, 0) for a in range(start, stop))


def hp(counts, hps):
    return np.array(counts), np.array(hps)


ALIVE = hp([1, 1], [[10, 0, 0, 0, 0, 0], [9, 0, 0, 0, 0, 0]])


def test_leg_class_rng_only_is_play():
    writes = [(5, addr("hRandomAdd"), 7), (6, addr("hRandomSub"), 9)]
    assert legs.leg_class(writes, ALIVE) == "play"


def test_leg_class_party_write_is_cut():
    assert legs.leg_class([(5, addr("wPartyMon1HP"), 3)], ALIVE) == "cut"
    assert legs.leg_class([(5, addr("wNumBagItems"), 3)], ALIVE) == "cut"
    assert legs.leg_class([(5, addr("wXCoord"), 3)], ALIVE) == "cut"


def test_leg_class_shift_is_cut():
    assert legs.leg_class([(5, -1, 44)], ALIVE) == "cut"


def test_leg_class_all_fainted_is_blackout():
    dead = hp([2, 2], [[0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
    assert legs.leg_class([], dead) == "blackout"
    some = hp([2], [[0, 5, 0, 0, 0, 0]])
    assert legs.leg_class([], some) == "play"
    assert legs.leg_class([], hp([0], [[0] * 6])) == "play"      # no party yet


def test_target_reads_key_items_only():
    bag = addr("wNumBagItems")
    mem = {bag: 2, bag + 1: POTION, bag + 2: 3, bag + 3: CARD_KEY, bag + 4: 1, bag + 5: 0xFF,
           addr("wCurMap"): 7, addr("wYCoord"): 4, addr("wXCoord"): 9, addr("wPartyCount"): 2,
           addr("wPokedexOwned"): 0b101, addr("wEventFlags"): 0x81}
    t = legs.target_of(FakeEnv(mem))
    assert t["key_items"] == [CARD_KEY]
    assert (t["map"], t["y"], t["x"], t["party"], t["owned"]) == (7, 4, 9, 2, 2)
    assert t["event_flags"].startswith("81") and len(t["event_flags"]) == 2 * legs.EVENT_FLAG_BYTES
    assert legs.EVENT_FLAG_BYTES == 320


# --- item ids against the ROM's own name table -----------------------------------------------
import os  # noqa: E402

import pytest  # noqa: E402

from poke.profile import PROFILE, ROM  # noqa: E402

EXPECTED = {"TOWN_MAP": "TOWN MAP", "BICYCLE": "BICYCLE", "OLD_AMBER": "OLD AMBER",
            "DOME_FOSSIL": "DOME FOSSIL", "HELIX_FOSSIL": "HELIX FOSSIL",
            "SECRET_KEY": "SECRET KEY", "BIKE_VOUCHER": "BIKE VOUCHER", "CARD_KEY": "CARD KEY",
            "S_S_TICKET": "S.S.TICKET", "GOLD_TEETH": "GOLD TEETH", "COIN_CASE": "COIN CASE",
            "OAKS_PARCEL": "OAK's PARCEL", "SILPH_SCOPE": "SILPH SCOPE",
            "POKE_FLUTE": "POKé FLUTE", "LIFT_KEY": "LIFT KEY"}
CHARS = {0x7F: " ", 0xE8: ".", 0xBA: "é", 0xE0: "'", 0xBD: "'s"}   # 0xBD is the single 's glyph of OAK's


def _decode(raw: bytes) -> str:
    return "".join(CHARS.get(b) or (chr(b - 0x80 + 65) if 0x80 <= b <= 0x99 else
                                    chr(b - 0xA0 + 97) if 0xA0 <= b <= 0xB9 else "?")
                   for b in raw)


@pytest.mark.skipif(not os.path.exists(ROM), reason="ROM absent")
def test_item_ids_decode_to_their_names_in_the_rom():
    rom = open(ROM, "rb").read()
    bank, address = PROFILE.symbols["ItemNames"]
    offset, names, cur = bank * 0x4000 + address - 0x4000, [], bytearray()
    while len(names) < 0x4C:               # names are 0x50-terminated, ids start at 1
        b = rom[offset]
        offset += 1
        if b == 0x50:
            names.append(bytes(cur))
            cur = bytearray()
        else:
            cur.append(b)
    for key, want in EXPECTED.items():
        assert _decode(names[legs.ITEM_IDS[key] - 1]) == want, key


@pytest.mark.skipif(not os.path.exists(ROM), reason="ROM absent")
def test_hm_ids_follow_get_machine_name():
    """HMs have no ItemNames entry: GetMachineName (bank 0) prints ids below TM01
    (0xC9) as HM, numbered (id + 5) - 0xC8; check those instructions in the ROM."""
    rom = open(ROM, "rb").read()
    start = PROFILE.symbols["GetMachineName"][1]
    code = rom[start:start + 0x30].hex(" ")
    assert "fe c9" in code and "c6 05" in code and "d6 c8" in code    # cp TM01, add 5, sub 0xC8
    for n, key in enumerate(("HM01", "HM02", "HM03", "HM04", "HM05"), 1):
        assert legs.ITEM_IDS[key] < 0xC9 and legs.ITEM_IDS[key] + 5 - 0xC8 == n


def test_leg_writes_are_taken_in_f0_exclusive_f1_inclusive():
    """A frame-v write is applied before the tick that draws v, and the state saved at v is
    taken after it: the write is already in state v, so it belongs to the leg ending at v."""
    rows = np.array([[100, addr("wXCoord"), 1], [150, addr("wYCoord"), 2], [200, -1, 3]])
    frames = rows[:, 0]
    at_f0 = legs.leg_writes(frames, rows, 100, 200)
    assert [r[0] for r in at_f0] == [150, 200]
    assert legs.leg_class([tuple(r) for r in legs.leg_writes(frames, rows, 100, 100 + 49)], ALIVE) == "play"
    assert legs.leg_class([tuple(r) for r in legs.leg_writes(frames, rows, 150, 200)], ALIVE) == "cut"   # write at f1
    assert legs.leg_class([tuple(r) for r in legs.leg_writes(frames, rows, 100, 149)], ALIVE) == "play"  # write only at f0


# --- cutscene legs: the target quiet point is a lull inside a scripted sequence ----------------
def _trace(n=400, at=200):
    """A still player at (12, 5, 5), joypad live, no box."""
    z = np.zeros(n, np.int64)
    return {"joy_ignore": z.copy(), "dialog": z.copy(), "battle": z.copy(),
            "map": z + 12, "y": z + 5, "x": z + 5}, at


def test_cutscene_needs_the_game_on_both_sides_of_f1():
    t, f1 = _trace()
    t["joy_ignore"][f1 - 10:f1] = 0xFF
    t["joy_ignore"][f1 + 10:f1 + 30] = 0xFC
    assert legs.cutscene_at(t, f1)

    before_only, _ = _trace()
    before_only["joy_ignore"][f1 - 10:f1] = 0xFF
    assert not legs.cutscene_at(before_only, f1)

    after_only, _ = _trace()
    after_only["joy_ignore"][f1 + 10:f1 + 30] = 0xFC
    assert not legs.cutscene_at(after_only, f1)

    far, _ = _trace()                                   # both sides, but outside the window
    far["joy_ignore"][f1 - legs.CUTSCENE_WINDOW - 5:f1 - legs.CUTSCENE_WINDOW] = 0xFF
    far["joy_ignore"][f1 + legs.CUTSCENE_WINDOW + 1:f1 + legs.CUTSCENE_WINDOW + 9] = 0xFF
    assert not legs.cutscene_at(far, f1)


def test_cutscene_after_side_is_a_box_before_the_player_moves():
    """Leg 15's shape: the joypad held before f1, a scripted speech right after."""
    t, f1 = _trace()
    t["joy_ignore"][f1 - 40:f1] = 0xFF
    t["dialog"][f1 + 2:f1 + 100] = 1
    assert legs.cutscene_at(t, f1)

    walked, _ = _trace()                                # the player walks up to someone: play
    walked["joy_ignore"][f1 - 40:f1] = 0xFF
    walked["x"][f1 + 5:] = 6
    walked["dialog"][f1 + 20:f1 + 100] = 1
    assert not legs.cutscene_at(walked, f1)

    led, _ = _trace()                                   # the script walks the player: still the game's
    led["joy_ignore"][f1 - 40:f1] = 0xFF
    led["joy_ignore"][f1 + 3:f1 + 60] = 0xFC
    led["y"][f1 + 3:] = 6
    assert legs.cutscene_at(led, f1)

    free, _ = _trace()                                  # control back 30 frames before f1: the
    free["joy_ignore"][f1 - 40:f1 - 30] = 0xFF          # box after is the player's own A (a sign)
    free["dialog"][f1 + 7:f1 + 100] = 1
    assert not legs.cutscene_at(free, f1)

    battle_box, _ = _trace()                            # a battle's box is no scripted speech
    battle_box["joy_ignore"][f1 - 40:f1] = 0xFF
    battle_box["dialog"][f1 + 2:f1 + 50] = 1
    battle_box["battle"][f1 + 2:f1 + 50] = 1
    assert not legs.cutscene_at(battle_box, f1)


def test_cutscene_only_replaces_play():
    dead = hp([2], [[0, 0, 0, 0, 0, 0]])
    assert legs.leg_class([], ALIVE, cutscene=True) == "cutscene"
    assert legs.leg_class([(5, addr("wXCoord"), 3)], ALIVE, cutscene=True) == "cut"
    assert legs.leg_class([], dead, cutscene=True) == "blackout"
    assert legs.leg_class([], ALIVE) == "play"


def test_cutscene_before_side_may_be_a_box_just_closed():
    """Leg 16's shape, the mirror of leg 15's: Oak's speech box up to f1 - 1
    (the joypad live under it), then his scripted walk holds the joypad from
    f1 + 1. A box within CUTSCENE_LULL frames before f1 stands for the game's
    hold on that side."""
    t, f1 = _trace()
    t["dialog"][f1 - 100:f1] = 1
    t["joy_ignore"][f1 + 1:f1 + 60] = 0xFF
    assert legs.cutscene_at(t, f1)

    earlier, _ = _trace()                               # the box closed 30 frames before: the
    earlier["dialog"][f1 - 100:f1 - 30] = 1             # player had control (then a script)
    earlier["joy_ignore"][f1 + 1:f1 + 60] = 0xFF
    assert not legs.cutscene_at(earlier, f1)

    walked_off, _ = _trace()                            # the player walks off after the box
    walked_off["dialog"][f1 - 100:f1] = 1
    walked_off["x"][f1 + 8:] = 6
    walked_off["joy_ignore"][f1 + 20:f1 + 60] = 0xFF
    assert not legs.cutscene_at(walked_off, f1)

    box_again, _ = _trace()                             # boxes on both sides, the joypad never held
    box_again["dialog"][f1 - 100:f1] = 1
    box_again["dialog"][f1 + 3:f1 + 60] = 1
    assert not legs.cutscene_at(box_again, f1)

    battle_box, _ = _trace()                            # a battle's box before is no speech
    battle_box["dialog"][f1 - 100:f1] = 1
    battle_box["battle"][f1 - 100:f1] = 1
    battle_box["joy_ignore"][f1 + 1:f1 + 60] = 0xFF
    assert not legs.cutscene_at(battle_box, f1)


def test_real_leg_16_ends_inside_oaks_walk():
    """v1 leg 16 (f1 12850): one frame after Oak's speech box, one before his
    walk to the lab. Classed play in v1 and failed 3/3."""
    from pathlib import Path

    import h5py
    import pytest

    path = Path("data/human/trace_yellow.h5")
    if not path.exists():
        pytest.skip("needs the trace")
    with h5py.File(path) as f:
        t = {k: f[k][:20000] for k in ("joy_ignore", "dialog", "battle", "map", "y", "x")}
    assert legs.cutscene_at(t, 12850)


def test_pregame_comes_before_every_other_class():
    dead = hp([2], [[0, 0, 0, 0, 0, 0]])
    assert legs.leg_class([], ALIVE, pregame=True) == "pregame"
    assert legs.leg_class([(5, addr("wXCoord"), 3)], dead, cutscene=True, pregame=True) == "pregame"


def test_real_legs_before_first_control_are_pregame():
    """Legs whose start state has no map loaded yet (title screen, Oak's speech,
    naming: v1 legs 0-9, classed play, 0 1 5 6 7 failing 15/15) are pregame;
    the first leg from the bedroom is not."""
    import json
    from pathlib import Path

    import pytest

    path = Path("data/scripted/legs.json")
    if not path.exists():
        pytest.skip("needs the leg table")
    table = json.loads(path.read_text())["legs"]
    pre = [leg["k"] for leg in table if leg["cls"] == "pregame"]
    assert pre == list(range(10))
    assert table[10]["target"]["map"] == 38 and table[10]["cls"] != "pregame"
