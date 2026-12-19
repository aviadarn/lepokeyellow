"""Scripted battle policy on a fake env: dict-backed RAM, fake ROM tables
(poke/script/battle.py)."""

import numpy as np
import pytest

from poke.profile import addr, bank_addr
from poke.screen_text import CHARS
from poke.synth import BIT

NORMAL, ELECTRIC, WATER, FIRE = 0, 23, 21, 20
ULTRA, GREAT, POKE, MASTER, POTION = 2, 3, 4, 1, 20
TILE = {ch: code for code, ch in CHARS.items()}
CURSOR = 0xED
MAIN_POS = {"FIGHT": (14, 9), "ITEM": (16, 9), "PKMN": (14, 15), "RUN": (16, 15)}


class Memory:
    """RAM by address, ROM by (bank, address), zero elsewhere."""

    def __init__(self):
        self.d = {}

    def __getitem__(self, key):
        return self.d.get(key, 0)


class FakeEnv:
    def __init__(self):
        self.memory = Memory()
        # Moves: id -> (power, type); 6 bytes each from id 1: id, effect, power, type, acc, pp
        self.moves = {1: (35, NORMAL), 2: (40, ELECTRIC), 3: (90, FIRE), 4: (0, NORMAL)}
        bank, at = bank_addr("Moves")
        for mid, (power, typ) in self.moves.items():
            for k, b in enumerate((mid, 0, power, typ, 100, 20)):
                self.memory.d[(bank, at + (mid - 1) * 6 + k)] = b
        # TypeEffects: electric hits water double, fire hits water at half; 0xFF ends it
        bank, at = bank_addr("TypeEffects")
        for k, b in enumerate((ELECTRIC, WATER, 20, FIRE, WATER, 5, 0xFF)):
            self.memory.d[(bank, at + k)] = b
        self.set("wIsInBattle", 1)
        self.set("wEnemyMonSpecies", 0x54)
        self.set("wEnemyMonType1", WATER)
        self.set("wEnemyMonType2", WATER)
        self.hp(40, 40)
        self.enemy_hp(30)

    def set(self, name, value, off=0):
        self.memory.d[addr(name) + off] = value

    def set16(self, name, value, off=0):
        self.set(name, value >> 8, off)
        self.set(name, value & 0xFF, off + 1)

    def hp(self, cur, mx):
        self.set16("wBattleMonHP", cur)
        self.set16("wBattleMonMaxHP", mx)

    def enemy_hp(self, cur):
        self.set16("wEnemyMonHP", cur)

    def moveset(self, moves, pp=(10, 10, 10, 10)):
        for k, m in enumerate(moves):
            self.set("wBattleMonMoves", m, k)
            self.set("wBattleMonPP", pp[k], k)

    def party(self, hps, active=0):
        self.set("wPartyCount", len(hps))
        for k, h in enumerate(hps):
            self.set16("wPartyMon1HP", h, 44 * k)
        self.set("wPlayerMonNumber", active)

    def bag(self, items):
        self.set("wNumBagItems", len(items))
        for k, (item, qty) in enumerate(items):
            self.set("wBagItems", item, 2 * k)
            self.set("wBagItems", qty, 2 * k + 1)

    def text(self, row, col, s):
        for k, ch in enumerate(s):
            self.memory.d[addr("wTileMap") + row * 20 + col + k] = TILE[ch]

    def cursor(self, row, col):
        self.memory.d[addr("wTileMap") + row * 20 + col] = CURSOR

    def clear_screen(self):
        for k in range(360):
            self.memory.d.pop(addr("wTileMap") + k, None)

    def main_menu(self, at="FIGHT"):
        self.clear_screen()
        self.text(14, 10, "FIGHT")
        self.text(16, 10, "ITEM")
        self.text(16, 16, "RUN")
        self.cursor(*MAIN_POS[at])

    def move_menu(self, slot, names=("A", "B", "C", "D")):
        self.clear_screen()
        for k, n in enumerate(names):
            self.text(13 + k, 6, n)
        self.cursor(13 + slot, 5)
        self.set("wTopMenuItemY", 12)
        self.set("wTopMenuItemX", 5)
        self.set("wCurrentMenuItem", slot + 1)

    def bag_menu(self, cur, scroll=0):
        self.clear_screen()
        for k in range(4):
            self.text(4 + 2 * k, 6, "ITEM")
        self.cursor(4 + 2 * cur, 5)
        self.set("wListScrollOffset", scroll)
        self.set("wCurrentMenuItem", cur)

    def party_menu(self, cur, prompt="Bring out which"):
        self.clear_screen()
        for k in range(int(self.memory[addr("wPartyCount")])):
            self.text(1 + 2 * k, 3, "MON")
        self.text(14, 1, prompt)
        self.cursor(1 + 2 * cur, 0)
        self.set("wCurrentMenuItem", cur)

    def yes_no(self, prompt, on="YES"):
        self.clear_screen()
        self.text(8, 2, "YES")
        self.text(10, 2, "NO")
        self.text(14, 1, prompt)
        self.cursor(*((8, 1) if on == "YES" else (10, 1)))


def buttons(frames):
    """The set of button names held in a returned sequence."""
    out = set()
    for mask in frames:
        for name, bit in BIT.items():
            if mask & bit:
                out.add(name)
    return out


def call(env, seed=0, catch=None, run_p=0.0):
    from poke.script.battle import choose_battle_input

    frames = choose_battle_input(env, np.random.default_rng(seed), catch, run_p)
    assert frames and all(isinstance(m, int) for m in frames)
    assert frames[-1] == 0 and frames[-2] == 0          # released, edges visible
    return frames


def test_picks_super_effective_move():
    env = FakeEnv()
    env.moveset([1, 2, 3, 4])               # normal 35, electric 40 x2, fire 90 x0.5
    env.move_menu(0)
    assert buttons(call(env)) == {"down"}   # the cursor is on slot 0, wants slot 1
    env.move_menu(1)
    assert buttons(call(env)) == {"a"}
    env.move_menu(3)
    assert buttons(call(env)) == {"up"}


def test_skips_zero_pp():
    env = FakeEnv()
    env.moveset([1, 2, 3, 4], pp=(10, 0, 10, 10))   # the electric move has no PP left
    env.move_menu(0)
    # best left: fire 90 x 0.5 = 45 beats normal 35, at slot 2
    assert buttons(call(env)) == {"down"}
    env.move_menu(2)
    assert buttons(call(env)) == {"a"}


def test_runs_from_wild_with_seeded_probability():
    from poke.script.battle import choose_battle_input

    def first_target(env, seed, run_p):
        env.main_menu("RUN")
        frames = choose_battle_input(env, np.random.default_rng(seed), None, run_p)
        return buttons(frames)

    ran = []
    for seed in range(40):
        env = FakeEnv()
        got = first_target(env, seed, 0.5)
        assert got in ({"a"}, {"up"}, {"left"})
        ran.append(got == {"a"})
        # the same seed gives the same choice
        assert ran[-1] == (first_target(FakeEnv(), seed, 0.5) == {"a"})
        # and it is the generator's first draw against run_p
        assert ran[-1] == (np.random.default_rng(seed).random() < 0.5)
    assert 5 < sum(ran) < 35
    env = FakeEnv()
    assert first_target(env, 1, 1.0) == {"a"}
    env = FakeEnv()
    assert first_target(env, 1, 0.0) != {"a"}
    # a trainer battle never runs, whatever run_p says
    env = FakeEnv()
    env.set("wIsInBattle", 2)
    assert first_target(env, 1, 1.0) != {"a"}


def test_decision_holds_while_the_turn_does_not_change():
    from poke.script.battle import choose_battle_input

    env = FakeEnv()
    rng = np.random.default_rng(5)
    env.main_menu("FIGHT")
    first = buttons(choose_battle_input(env, rng, None, 0.5))
    for _ in range(5):                      # the cursor has not moved: same answer, no new draw
        assert buttons(choose_battle_input(env, rng, None, 0.5)) == first


def test_throws_ball_at_catch_species():
    env = FakeEnv()
    env.bag([(POKE, 5), (MASTER, 1), (GREAT, 3), (ULTRA, 2), (POTION, 1)])
    env.main_menu("FIGHT")
    assert buttons(call(env, catch=0x54, run_p=1.0)) == {"down"}    # toward ITEM, never RUN
    env.main_menu("ITEM")
    assert buttons(call(env, catch=0x54, run_p=1.0)) == {"a"}
    env.bag_menu(0)
    assert buttons(call(env, catch=0x54)) == {"down"}               # ULTRA is bag slot 3
    env.bag_menu(2, scroll=1)                                        # absolute slot 3
    assert buttons(call(env, catch=0x54)) == {"a"}
    env.bag_menu(3, scroll=2)                                        # slot 5, past it
    assert buttons(call(env, catch=0x54)) == {"up"}


def test_ball_preference_without_ultra():
    env = FakeEnv()
    env.bag([(POKE, 5), (MASTER, 1), (GREAT, 3)])
    env.bag_menu(1)                                                  # GREAT is slot 2
    assert buttons(call(env, catch=0x54)) == {"down"}
    env.bag_menu(2)
    assert buttons(call(env, catch=0x54)) == {"a"}


def test_other_species_is_fought_not_caught():
    env = FakeEnv()
    env.bag([(ULTRA, 2)])
    env.main_menu("FIGHT")
    assert buttons(call(env, catch=0x99, run_p=0.0)) == {"a"}


def test_faint_prompt_switches_to_first_conscious():
    env = FakeEnv()
    env.hp(0, 40)
    env.party([0, 0, 17, 30], active=0)
    env.party_menu(0)
    assert buttons(call(env)) == {"down"}
    env.party_menu(2)
    assert buttons(call(env)) == {"a"}


def test_yes_no_prompts():
    env = FakeEnv()
    env.yes_no("Use next", on="NO")
    assert buttons(call(env)) == {"up"}                              # use next -> YES
    env.yes_no("Use next", on="YES")
    assert buttons(call(env)) == {"a"}
    env.yes_no("Do you want to give a nickname", on="YES")
    assert buttons(call(env)) == {"down"}                            # nickname -> NO
    env.yes_no("Do you want to give a nickname", on="NO")
    assert buttons(call(env)) == {"a"}
    env.yes_no("Delete an older move", on="YES")
    assert buttons(call(env)) == {"down"}                            # keep the moves


def test_potion_when_low_and_rolled():
    env = FakeEnv()
    env.hp(8, 40)                                                    # 20% < 25%
    env.bag([(POKE, 1), (POTION, 2)])
    used = []
    for seed in range(30):
        env.main_menu("FIGHT")
        used.append(buttons(call(env, seed=seed)) == {"down"})
    assert 5 < sum(used) < 25                                        # about half
    env.hp(11, 40)                                                   # 27.5%: never
    env.main_menu("FIGHT")
    assert all(buttons(call(env, seed=s)) == {"a"} for s in range(10))
    env.hp(8, 40)
    env.bag([(POKE, 1)])                                             # no potion: never
    assert all(buttons(call(env, seed=s)) == {"a"} for s in range(10))


def test_potion_target_is_the_active_mon():
    env = FakeEnv()
    env.hp(8, 40)
    env.bag([(POKE, 1), (POTION, 2)])
    env.party([8, 30], active=0)
    seed = next(s for s in range(50)
                if (lambda g: (g.random(), g.random())[1])(np.random.default_rng(s)) < 0.5)
    env.main_menu("ITEM")
    assert buttons(call(env, seed=seed)) == {"a"}
    env.bag_menu(0)
    assert buttons(call(env, seed=seed)) == {"down"}                 # POTION is slot 2
    env.bag_menu(1)
    assert buttons(call(env, seed=seed)) == {"a"}
    env.party_menu(1, prompt="Use item on which")
    assert buttons(call(env, seed=seed)) == {"up"}                   # the active mon is slot 1
    env.party_menu(0, prompt="Use item on which")
    assert buttons(call(env, seed=seed)) == {"a"}


def test_safari_is_a_plain_a():
    env = FakeEnv()
    env.set("wBattleType", 2)
    env.main_menu("RUN")
    assert buttons(call(env, run_p=1.0)) == {"a"}


def test_unplanned_wild_battle_is_handled():
    rng = np.random.default_rng(0)
    env = FakeEnv()
    env.moveset([1, 2, 0, 0], pp=(5, 5, 0, 0))
    env.party([20, 0], active=0)
    env.bag([(POKE, 3)])
    screens = [env.clear_screen, lambda: env.main_menu("PKMN"), lambda: env.move_menu(1),
               lambda: env.bag_menu(1), lambda: env.party_menu(1), lambda: env.yes_no("?"),
               lambda: env.text(14, 1, "Wild RATTATA appeared")]
    for turn in range(60):
        screens[int(rng.integers(len(screens)))]()
        env.set("wBattleType", int(rng.integers(3)))
        env.hp(int(rng.integers(0, 41)), 40)
        env.set("wIsInBattle", int(rng.integers(1, 3)))
        assert call(env, seed=turn, catch=int(rng.integers(2)) * 0x54, run_p=float(rng.random()))


def test_item_ids_and_table_layout_match_the_rom():
    """The ids written in battle.py are the ROM's, and Moves/TypeEffects read as
    the fake ROM assumes (id, effect, power, type, accuracy, PP; triples to 0xFF)."""
    from pathlib import Path

    from poke import profile
    from poke.party import items_by_name
    from poke.script import battle
    from poke.symbols import load

    rom_path = Path(profile.__file__).resolve().parent.parent / profile.ROM
    if not rom_path.exists():
        pytest.skip("no ROM")
    rom = rom_path.read_bytes()
    names = items_by_name(rom, load(profile.SYM_PATH))
    assert (names["MASTER BALL"], names["ULTRA BALL"], names["GREAT BALL"], names["POKé BALL"],
            names["POTION"]) == (battle.MASTER_BALL, battle.ULTRA_BALL, battle.GREAT_BALL,
                                 battle.POKE_BALL, battle.POTION)

    from poke.warp import _offset

    class RomMemory:
        def __getitem__(self, key):
            return rom[_offset(*key)] if isinstance(key, tuple) else rom[key]

    env = type("RomEnv", (), {"memory": RomMemory()})()
    memo = battle._Memo()
    assert battle._move(env, memo, 1) == (40, NORMAL)               # POUND
    assert battle._move(env, memo, 85) == (95, ELECTRIC)            # THUNDERBOLT
    chart = battle._type_chart(env, memo)
    assert chart[(ELECTRIC, WATER)] == 20 and chart[(ELECTRIC, 4)] == 0   # x2, and GROUND: none


def _second_battle_runs(seed, between):
    """Two battles with the same key, one rng; whether the second one runs (run_p 0.5)."""
    from poke.script.battle import choose_battle_input

    env, rng = FakeEnv(), np.random.default_rng(seed)
    env.main_menu("RUN")
    first = buttons(choose_battle_input(env, rng, None, 0.5)) == {"a"}
    between(env)
    env.main_menu("RUN")
    second = buttons(choose_battle_input(env, rng, None, 0.5)) == {"a"}
    return first, second


def test_reset_battle_rerolls_an_identical_next_battle():
    from poke.script.battle import reset_battle

    pairs = [_second_battle_runs(s, reset_battle) for s in range(200)]
    assert any(a != b for a, b in pairs)                    # not tied to the first battle
    assert 60 < sum(b for _, b in pairs) < 140              # about run_p


def test_other_enemy_dvs_reroll_without_a_reset():
    def new_dvs(env):
        env.set("wEnemyMonDVs", 0x12)
        env.set("wEnemyMonDVs", 0x34, 1)

    pairs = [_second_battle_runs(s, new_dvs) for s in range(200)]
    assert any(a != b for a, b in pairs)
    assert 60 < sum(b for _, b in pairs) < 140


def test_catch_any_throws_at_whatever_wild_species():
    """CATCH_ANY: the leg needs only the party count, so any wild species will do."""
    from poke.script.battle import CATCH_ANY

    env = FakeEnv()
    env.bag([(ULTRA, 2)])
    env.main_menu("FIGHT")
    assert buttons(call(env, catch=CATCH_ANY, run_p=1.0)) == {"down"}   # toward ITEM, never RUN
    assert buttons(call(env, catch=0x99, run_p=0.0)) == {"a"}           # a named other species: fight
