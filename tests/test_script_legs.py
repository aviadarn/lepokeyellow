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
