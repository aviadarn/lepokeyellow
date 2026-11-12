from pathlib import Path

import numpy as np
import pytest

ROM = Path("pokeyellow.gbc")
STATE = Path("states/cgb/teleport/PalletTown_w0.state")
COLOURS = Path("data/colours_cgb.npy")
pytestmark = pytest.mark.skipif(not (ROM.exists() and STATE.exists() and COLOURS.exists()),
                                reason="needs the ROM, a colour state and the colour table")


def _press(pyboy, name, wait):
    pyboy.button_press(name)
    pyboy.tick(4, True)
    pyboy.button_release(name)
    pyboy.tick(wait, True)


def test_a_written_party_shows_in_the_party_menu():
    from poke.env import PokeEnv
    from poke.party import set_party
    from poke.screen_text import font
    from poke.screens import party_screen
    from poke.symbols import load
    from poke.video import Snapper
    from scripts.sync_opening import emulator_index, text_classes

    rom, symbols = ROM.read_bytes(), load()
    env = PokeEnv(str(ROM), str(STATE), color=True)
    env.reset()
    party = [{"name": "WARTORTLE", "level": 26, "hp": 24, "max_hp": 74, "status": None},
             {"name": "PIDGEOTTO", "level": 27, "hp": 77, "max_hp": 77, "status": "PAR"},
             {"name": "PIKACHU", "level": 26, "hp": 62, "max_hp": 62, "status": "SLP"}]
    guessed = set_party(env.pyboy, rom, symbols, party)
    assert "moves" in guessed and "dvs" in guessed
    env.pyboy.memory[symbols["wBattleAndStartSavedMenuItem"][1]] = 1      # POKéMON
    _press(env.pyboy, "start", 40)
    _press(env.pyboy, "a", 90)
    snapper = Snapper(np.load(COLOURS))
    frame = emulator_index(env.pyboy, snapper)
    shown = party_screen(frame, text_classes(snapper.colours), font(rom, symbols))
    assert shown == party


def test_a_written_bag_lists_its_items():
    from poke.env import PokeEnv
    from poke.party import items_by_name, set_bag
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    env = PokeEnv(str(ROM), str(STATE), color=True)
    env.reset()
    set_bag(env.pyboy, rom, symbols, [("BICYCLE", 1), ("POTION", 3)])
    m, at = env.pyboy.memory, symbols["wBagItems"][1]
    ids = items_by_name(rom, symbols)
    assert m[symbols["wNumBagItems"][1]] >= 2
    assert [m[at + i] for i in range(4)] == [ids["BICYCLE"], 1, ids["POTION"], 3]


def test_written_field_moves_show_in_the_party_submenu():
    from poke.env import PokeEnv
    from poke.party import set_field_moves, set_party
    from poke.screen_text import font
    from poke.screens import party_submenu
    from poke.symbols import load
    from poke.video import Snapper
    from scripts.sync_opening import emulator_index, text_classes

    rom, symbols = ROM.read_bytes(), load()
    env = PokeEnv(str(ROM), str(STATE), color=True)
    env.reset()
    set_party(env.pyboy, rom, symbols,
              [{"name": "PIKACHU", "level": 26, "hp": 62, "max_hp": 62, "status": None},
               {"name": "IVYSAUR", "level": 25, "hp": 70, "max_hp": 70, "status": None}])
    set_field_moves(env.pyboy, rom, symbols, 1, ["CUT"])
    env.pyboy.memory[symbols["wBattleAndStartSavedMenuItem"][1]] = 1      # POKéMON
    _press(env.pyboy, "start", 40)
    _press(env.pyboy, "a", 90)
    _press(env.pyboy, "down", 20)
    _press(env.pyboy, "a", 40)
    snapper = Snapper(np.load(COLOURS))
    frame = emulator_index(env.pyboy, snapper)
    assert party_submenu(frame, text_classes(snapper.colours), font(rom, symbols)) == (1, "IVYSAUR", ["CUT"])


def test_written_moves_and_pp():
    from poke.env import PokeEnv
    from poke.party import moves_by_name, set_moves, set_party
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    env = PokeEnv(str(ROM), str(STATE), color=True)
    env.reset()
    set_party(env.pyboy, rom, symbols,
              [{"name": "PIKACHU", "level": 16, "hp": 40, "max_hp": 40, "status": None},
               {"name": "NIDORAN♀", "level": 15, "hp": 46, "max_hp": 46, "status": None}])
    set_moves(env.pyboy, rom, symbols, 1, ["SCRATCH", "TACKLE", "GROWL"], {0: 20})
    ids, m = moves_by_name(rom, symbols), env.pyboy.memory
    at = symbols["wPartyMon1"][1] + 44
    assert [m[at + 8 + i] for i in range(4)] == [ids["SCRATCH"], ids["TACKLE"], ids["GROWL"], 0]
    assert [m[at + 29 + i] for i in range(4)] == [20, 35, 40, 0]


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_a_member_is_brought_to_the_level_a_cut_shows():
    # 57,250: after grinding the video cut out, "Go! PIKACHU!" shows :L9
    # 26/26; the chain's Pikachu is :L6 20/20, its DVs (0x4A 0x5C) written
    # at 20,281. They are kept; the rest follows the level, as a level-up
    # would have it, THUNDER WAVE (learned at 8) included.
    from poke.party import learnset, level_writes, moves_by_name, species_by_name
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    moves = moves_by_name(rom, symbols)
    mon = symbols["wPartyMon1"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[mon] = species_by_name(rom, symbols)["PIKACHU"]
    memory[mon + 1:mon + 3] = (0, 20)
    memory[mon + 3] = memory[mon + 33] = 6
    memory[mon + 8:mon + 12] = (moves["THUNDERSHOCK"], moves["GROWL"], moves["TAIL WHIP"], 0)
    memory[mon + 14:mon + 17] = (0, 1, 0x90)                 # 400 EXP
    memory[mon + 27:mon + 29] = (0x4A, 0x5C)
    memory[symbols["wPartyCount"][1]] = 1
    writes = dict(level_writes(memory, rom, symbols, 0, level=9, hp=26, max_hp=26))
    assert writes[mon + 33] == writes[mon + 3] == 9
    assert (writes[mon + 1], writes[mon + 2]) == (0, 26)
    assert (writes[mon + 34], writes[mon + 35]) == (0, 26)
    assert (writes[mon + 14], writes[mon + 15], writes[mon + 16]) == (0, 2, 0xD9)   # 729 = 9 ** 3
    # ATTACK: ((55 + 4) * 2) * 9 // 100 + 5; SPEED: ((90 + 5) * 2) * 9 // 100 + 5
    assert (writes[mon + 36], writes[mon + 37]) == (0, 15)
    assert (writes[mon + 40], writes[mon + 41]) == (0, 22)
    assert writes[mon + 11] == moves["THUNDER WAVE"] and writes[mon + 32] == 20
    assert (8, moves["THUNDER WAVE"]) in learnset(rom, symbols, int(memory[mon]))
    assert mon + 8 not in writes                              # moves it knows stay
    assert symbols["wBattleMonLevel"][1] not in writes        # not in a battle

    memory[symbols["wIsInBattle"][1]] = 1                     # in one, sent out
    writes = dict(level_writes(memory, rom, symbols, 0, level=9, hp=26, max_hp=26))
    assert writes[symbols["wBattleMonLevel"][1]] == 9
    assert writes[symbols["wBattleMonMaxHP"][1] + 1] == 26
    assert writes[symbols["wBattleMonAttack"][1] + 1] == 15
    assert writes[symbols["wBattleMonMoves"][1] + 3] == moves["THUNDER WAVE"]


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_a_level_up_the_video_shows_gets_the_exp_and_stat_exp_it_needs():
    # 60,441: after "PIKACHU gained 111 EXP. Points!" (856 in all) the
    # video's grows to level 10 with 25/28, ATTACK 18, DEFENSE 13, SPEED 25,
    # SPECIAL 17. The cut before took the grinding's EXP and stat exp; the
    # least of each that gives what the level-up shows is written.
    from poke.party import _stat, levelup_writes, species_by_name
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    mon = symbols["wPartyMon1"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[mon] = species_by_name(rom, symbols)["PIKACHU"]
    memory[mon + 3] = memory[mon + 33] = 9
    memory[mon + 14:mon + 17] = (0, 3, 0x58)                 # 856 EXP
    memory[mon + 27:mon + 29] = (0x4A, 0x5C)
    stats = {"attack": 18, "defense": 13, "speed": 25, "special": 17}
    writes = dict(levelup_writes(memory, rom, symbols, 0, level=10, max_hp=28, stats=stats))
    word = lambda at: writes[at] << 8 | writes[at + 1]       # noqa: E731
    assert writes[mon + 14] << 16 | word(mon + 15) == 1000    # 10 ** 3
    assert word(mon + 17) == 530 and word(mon + 19) == 2210 and word(mon + 23) == 1522
    assert mon + 21 not in writes and mon + 25 not in writes  # DEFENSE and SPECIAL show as they are
    assert _stat(35, 2, 530, 10, hp=True) == 28 and _stat(35, 2, 529, 10, hp=True) == 27
    assert _stat(55, 4, 2210, 10) == 18 and _stat(55, 4, 2209, 10) == 17
    # Without the window, the box's max HP alone.
    alone = dict(levelup_writes(memory, rom, symbols, 0, level=10, max_hp=28))
    assert mon + 17 in alone and mon + 19 not in alone


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_a_bag_the_video_shows_is_written_first():
    # 65,192: after the cut, the video's bag lists POTION x5, TOWN MAP and
    # POKé BALL x10; the emulator's POTION x2 and TOWN MAP.
    from poke.party import bag_writes, items_by_name
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    ids = items_by_name(rom, symbols)
    count, at = symbols["wNumBagItems"][1], symbols["wBagItems"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[count] = 2
    memory[at:at + 5] = (ids["POTION"], 2, ids["TOWN MAP"], 1, 0xFF)
    shown = [("POTION", 5), ("TOWN MAP", 1), ("POKé BALL", 10)]
    for a, v in bag_writes(memory, rom, symbols, shown):
        memory[a] = v
    assert memory[count] == 3
    assert memory[at:at + 7].tolist() == [ids["POTION"], 5, ids["TOWN MAP"], 1,
                                          ids["POKé BALL"], 10, 0xFF]
    assert bag_writes(memory, rom, symbols, shown) == []          # it agrees now
    assert bag_writes(memory, rom, symbols, [("POTION", 5)]) == []  # what is shown is there
