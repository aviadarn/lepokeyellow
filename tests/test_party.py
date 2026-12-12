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


def test_items_by_name_knows_the_tms_and_hms():
    # 665,911: the video's bag lists HM01, HM05 and TM18 between the other
    # items; dropped as no items, the list's screens joined out of order.
    from poke.party import items_by_name
    from poke.symbols import load

    if not ROM.exists():
        pytest.skip("needs the ROM")
    ids = items_by_name(ROM.read_bytes(), load())
    assert ids["HM01"] == 0xC4 and ids["HM05"] == 0xC8
    assert ids["TM01"] == 0xC9 and ids["TM18"] == 0xC9 + 17 and ids["TM50"] == 0xFA
    assert ids["POTION"] == 0x14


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
def test_a_member_brought_to_a_level_no_screen_shows_the_hp_of_gets_the_games_hp():
    # 414,683: a TM's menu shows levels, not HP. The max HP follows the HP
    # DV and stat exp, as the other stats do, and the HP gains what the max
    # HP gained, as a level-up gives it.
    from poke.party import _stat, level_writes, species_by_name
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    mon = symbols["wPartyMon1"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[mon] = species_by_name(rom, symbols)["PIKACHU"]
    memory[mon + 1:mon + 3] = (0, 12)                        # 12/20
    memory[mon + 3] = memory[mon + 33] = 6
    memory[mon + 17:mon + 19] = (0, 100)                     # HP stat exp
    memory[mon + 27:mon + 29] = (0x4A, 0x5C)                 # HP DV 0b0010
    memory[mon + 34:mon + 36] = (0, 20)
    memory[symbols["wPartyCount"][1]] = 1
    writes = dict(level_writes(memory, rom, symbols, 0, level=9, hp=None, max_hp=None))
    max_hp = _stat(35, 2, 100, 9, hp=True)
    assert (writes[mon + 34], writes[mon + 35]) == (0, max_hp)
    assert (writes[mon + 1], writes[mon + 2]) == (0, 12 + max_hp - 20)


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
def test_a_level_up_no_stat_exp_shows_with_its_dvs_gets_the_dvs_that_do():
    # 141,844: the video's PIDGEY grows to level 16 with 38/41, ATTACK 24,
    # DEFENSE 21, SPEED 26, SPECIAL 19. The chain's (DVs 19 55, a switch's
    # write) has an HP DV of 15: 44 at :L16 with the stat exp it has, and
    # stat exp only grows. One DV changed, the least that lets every stat
    # shown be met, and the stat exp each then needs.
    from poke.party import _exp, _base, _stat, levelup_writes, species_by_name
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    slot, mon = 1, symbols["wPartyMon1"][1] + 44
    memory = np.zeros(0x10000, np.uint8)
    memory[mon] = species_by_name(rom, symbols)["PIDGEY"]
    memory[mon + 1:mon + 3] = (0, 36)
    memory[mon + 3] = memory[mon + 33] = 15
    memory[mon + 14:mon + 17] = (0, 9, 0xDB)                    # 2523 EXP
    memory[mon + 17:mon + 27] = (0, 185, 0, 105, 0, 175, 0, 155, 0, 90)
    memory[mon + 27:mon + 29] = (0x19, 0x55)
    memory[mon + 34:mon + 36] = (0, 39)
    memory[symbols["wIsInBattle"][1]], memory[symbols["wPlayerMonNumber"][1]] = 1, slot
    base = _base(rom, symbols, int(memory[mon]))
    assert _stat(base[1], 15, 185, 16, hp=True) == 44

    shown = {"attack": 24, "defense": 21, "speed": 26, "special": 19}
    writes = dict(levelup_writes(memory, rom, symbols, slot, level=16, max_hp=41, stats=shown))
    after = memory.copy()
    for at, value in writes.items():
        after[at] = value
    word = lambda at: int(after[at]) << 8 | int(after[at + 1])  # noqa: E731
    dvs = tuple(int(d) for d in (after[mon + 27] >> 4, after[mon + 27] & 15,
                                 after[mon + 28] >> 4, after[mon + 28] & 15))
    assert sum(a != b for a, b in zip(dvs, (1, 9, 5, 5))) == 1
    hp_dv = (dvs[0] & 1) << 3 | (dvs[1] & 1) << 2 | (dvs[2] & 1) << 1 | dvs[3] & 1
    assert _stat(base[1], hp_dv, word(mon + 17), 16, hp=True) == 41
    for k, name in enumerate(("attack", "defense", "speed", "special")):
        assert _stat(base[2 + k], int(dvs[k]), word(mon + 19 + 2 * k), 16) == shown[name], name
    assert all(word(mon + 17 + 2 * k) >= old for k, old in enumerate((185, 105, 175, 155, 90)))
    assert int(after[mon + 14]) << 16 | word(mon + 15) == _exp(base[19], 16)
    assert (writes[symbols["wBattleMonDVs"][1]], writes[symbols["wBattleMonDVs"][1] + 1]) == (
        after[mon + 27], after[mon + 28])


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_a_level_up_window_gets_the_dvs_that_show_its_stats():
    # 85,864: "NIDORAN♀ grew to level 3!" lists ATTACK 8, DEFENSE 8, SPEED 8,
    # SPECIAL 8; the chain's (DVs E0 D9, caught in it) has SPECIAL 7. Its
    # SPECIAL DV goes from 9 to the nearest that shows 8, 10: the HP DV
    # that makes keeps its max HP at 16.
    from poke.party import _stat, species_by_name, window_writes
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    mon = symbols["wPartyMon1"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[mon] = species_by_name(rom, symbols)["NIDORAN♀"]
    memory[mon + 1:mon + 3] = (0, 16)
    memory[mon + 3] = memory[mon + 33] = 3
    memory[mon + 17:mon + 27] = (0, 42, 0, 37, 0, 37, 0, 50, 0, 27)
    memory[mon + 27:mon + 29] = (0xE0, 0xD9)
    memory[mon + 34:mon + 44] = (0, 16, 0, 8, 0, 8, 0, 8, 0, 7)
    memory[symbols["wPartyCount"][1]] = 1
    shown = {"attack": 8, "defense": 8, "speed": 8, "special": 8}
    writes = dict(window_writes(memory, rom, symbols, 0, shown))
    assert (writes[mon + 27], writes[mon + 28]) == (0xE0, 0xDA)
    assert (writes[mon + 42], writes[mon + 43]) == (0, 8)
    assert mon + 34 not in writes and mon + 1 not in writes       # max HP and HP stay
    assert symbols["wBattleMonDVs"][1] not in writes              # not in a battle
    assert _stat(40, 9, 27, 3) == 7 and _stat(40, 10, 27, 3) == 8

    memory[mon + 28], memory[mon + 43] = 0xDA, 8                  # as the window shows
    assert window_writes(memory, rom, symbols, 0, shown) == []

    # At :L7 SPECIAL 11 takes a DV of 3 to 9 where the chain's is 0; 3, the
    # nearest, makes the HP DV 3 and max HP 25, 4 keeps it 2 and 24.
    memory[mon + 3] = memory[mon + 33] = 7
    memory[mon + 17:mon + 27] = 0
    memory[mon + 27:mon + 29] = (0xE0, 0xD0)
    stats = [_stat(b, d, 0, 7) for b, d in ((47, 14), (52, 0), (41, 13))]
    memory[mon + 34:mon + 44] = (0, 24, 0, stats[0], 0, stats[1], 0, stats[2], 0, 10)
    writes = dict(window_writes(memory, rom, symbols, 0, dict(zip(
        ("attack", "defense", "speed", "special"), (*stats, 11)))))
    assert writes[mon + 28] == 0xD4 and writes[mon + 43] == 11
    assert _stat(55, 2, 0, 7, hp=True) == 24 and _stat(55, 3, 0, 7, hp=True) == 25

    memory[symbols["wIsInBattle"][1]] = 2                         # in one, sent out
    writes = dict(window_writes(memory, rom, symbols, 0, dict(zip(
        ("attack", "defense", "speed", "special"), (*stats, 11)))))
    assert writes[symbols["wBattleMonDVs"][1] + 1] == 0xD4
    assert writes[symbols["wBattleMonAttack"][1] + 7] == 11


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_a_level_up_window_no_dvs_show_with_its_max_hp_gets_the_stat_exp_that_does():
    # 878,483: "WARTORTLE grew to level 35!" lists DEFENSE 68 and SPECIAL
    # 62, the emulator's (DVs C3 C4) 66 and 61; a SPECIAL DV that shows 62
    # moves the HP DV and max HP from the 99 the video shows to 100. The
    # least stat exp more that gives them -- 3,026 and 9,802 -- keeps every
    # DV; the video's WARTORTLE fought more than the emulator's.
    from poke.party import _stat, species_by_name, window_writes
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    mon = symbols["wPartyMon1"][1] + 2 * 44
    memory = np.zeros(0x10000, np.uint8)
    memory[mon] = species_by_name(rom, symbols)["WARTORTLE"]
    memory[mon + 1:mon + 3] = (0, 76)
    memory[mon + 3] = memory[mon + 33] = 35
    memory[mon + 17:mon + 27] = (56, 39, 14, 128, 8, 7, 23, 2, 36, 75)
    memory[mon + 27:mon + 29] = (0xC3, 0xC4)
    memory[mon + 34:mon + 44] = (0, 99, 0, 62, 0, 66, 0, 60, 0, 61)
    memory[symbols["wPartyCount"][1]] = 6
    memory[symbols["wIsInBattle"][1]] = 2
    memory[symbols["wPlayerMonNumber"][1]] = 2
    shown = {"attack": 62, "defense": 68, "speed": 60, "special": 62}
    writes = dict(window_writes(memory, rom, symbols, 2, shown))
    assert mon + 27 not in writes and mon + 28 not in writes      # the DVs stay
    assert mon + 34 not in writes and mon + 1 not in writes       # max HP and HP stay
    assert (writes[mon + 21], writes[mon + 22]) == (3026 >> 8, 3026 & 255)
    assert (writes[mon + 25], writes[mon + 26]) == (9802 >> 8, 9802 & 255)
    assert mon + 19 not in writes and mon + 23 not in writes      # shown as they are
    assert (writes[mon + 38], writes[mon + 39]) == (0, 68)
    assert (writes[mon + 42], writes[mon + 43]) == (0, 62)
    assert writes[symbols["wBattleMonAttack"][1] + 3] == 68       # the battle's copy
    assert writes[symbols["wBattleMonAttack"][1] + 7] == 62
    assert _stat(80, 3, 3026, 35) == 68 and _stat(80, 3, 3025, 35) == 67 and _stat(80, 3, 2055, 35) == 66
    assert _stat(65, 4, 9802, 35) == 62 and _stat(65, 4, 9801, 35) == 61 and _stat(65, 4, 9291, 35) == 61


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_moves_a_menu_lists_are_written_in_its_order_with_their_pp():
    # 107,946 in Pewter's gym: the video's NIDORAN♀ lists SCRATCH, TACKLE,
    # GROWL, DOUBLE KICK; the emulator's (moves a cut's write put in its
    # empty slots) GROWL, TACKLE, SCRATCH, DOUBLE KICK. Each keeps its PP.
    from poke.party import moves_by_name, moves_writes
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    ids = moves_by_name(rom, symbols)
    mon = symbols["wPartyMon1"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[mon + 8:mon + 12] = [ids[m] for m in ("GROWL", "TACKLE", "SCRATCH", "DOUBLE KICK")]
    memory[mon + 29:mon + 33] = (40, 33, 35, 30)
    shown = ["SCRATCH", "TACKLE", "GROWL", "DOUBLE KICK"]
    writes = dict(moves_writes(memory, rom, symbols, 0, shown))
    assert [writes[mon + 8 + k] for k in range(4)] == [ids[m] for m in shown]
    assert [writes[mon + 29 + k] for k in range(4)] == [35, 33, 40, 30]
    assert symbols["wBattleMonMoves"][1] not in writes           # not in a battle
    memory[symbols["wIsInBattle"][1]] = 2                         # in one, sent out
    writes = dict(moves_writes(memory, rom, symbols, 0, shown))
    assert writes[symbols["wBattleMonMoves"][1]] == ids["SCRATCH"]
    assert writes[symbols["wBattleMonPP"][1] + 2] == 40
    for a, v in writes.items():
        memory[a] = v
    assert moves_writes(memory, rom, symbols, 0, shown) == []
    # A move the member does not know comes with full PP.
    memory[mon + 11] = 0
    assert dict(moves_writes(memory, rom, symbols, 0, shown))[mon + 32] == 30


def test_a_switch_swaps_two_members_as_the_party_menu_does():
    # 126,547: after a cut, the video's PIKACHU leads a party the emulator's
    # NIDORAN♀ leads. The party menu's SWITCH swaps two members' species,
    # data, OT names and nicknames, and nothing else.
    from poke.party import MON_BYTES, NAME_BYTES, switch_writes
    from poke.symbols import load

    symbols = load()
    species, mon = symbols["wPartySpecies"][1], symbols["wPartyMon1"][1]
    ot, nicks = symbols["wPartyMonOT"][1], symbols["wPartyMonNicks"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[symbols["wPartyCount"][1]] = 3
    memory[species:species + 4] = (15, 84, 36, 0xFF)
    for k in range(3):
        memory[mon + MON_BYTES * k:mon + MON_BYTES * (k + 1)] = np.arange(MON_BYTES) + 50 * k
        memory[nicks + NAME_BYTES * k:nicks + NAME_BYTES * (k + 1)] = 0x80 + k
        memory[ot + NAME_BYTES * k] = 0x91                     # one OT: nothing to swap
    before = memory.copy()
    writes = switch_writes(memory, symbols, 0, 1)
    assert all(int(before[a]) != v for a, v in writes)         # only what changes
    for a, v in writes:
        memory[a] = v
    assert memory[species:species + 4].tolist() == [84, 15, 36, 0xFF]
    assert np.array_equal(memory[mon:mon + MON_BYTES], before[mon + MON_BYTES:mon + 2 * MON_BYTES])
    assert np.array_equal(memory[mon + MON_BYTES:mon + 2 * MON_BYTES], before[mon:mon + MON_BYTES])
    assert memory[nicks] == 0x81 and memory[nicks + NAME_BYTES] == 0x80
    changed = set(np.flatnonzero(memory != before).tolist())
    assert changed <= set(range(species, species + 2)) | set(range(mon, mon + 2 * MON_BYTES)) \
        | set(range(nicks, nicks + 2 * NAME_BYTES))


def test_a_deposit_moves_the_last_members_to_the_box_as_the_pc_does():
    # 243,507: the video's party menu lists four members where the
    # emulator's party has six -- the video put two in the PC in a cut. The
    # PC's DEPOSIT (`_MoveMon`) appends each to the current box: its first 33
    # bytes, the box level its level, its OT name and nickname.
    from poke.party import MON_BYTES, NAME_BYTES, deposit_writes
    from poke.symbols import load

    symbols = load()
    species, mon = symbols["wPartySpecies"][1], symbols["wPartyMon1"][1]
    ot, nicks = symbols["wPartyMonOT"][1], symbols["wPartyMonNicks"][1]
    box_count, box_species = symbols["wBoxCount"][1], symbols["wBoxSpecies"][1]
    box_mon, box_ot, box_nicks = (symbols[n][1] for n in ("wBoxMon1", "wBoxMonOT", "wBoxMonNicks"))
    memory = np.zeros(0x10000, np.uint8)
    memory[symbols["wPartyCount"][1]] = 3
    memory[species:species + 4] = (84, 36, 129, 0xFF)
    for k in range(3):
        memory[mon + MON_BYTES * k:mon + MON_BYTES * (k + 1)] = np.arange(MON_BYTES) + 50 * k
        memory[ot + NAME_BYTES * k:ot + NAME_BYTES * (k + 1)] = 0x90 + k
        memory[nicks + NAME_BYTES * k:nicks + NAME_BYTES * (k + 1)] = 0x80 + k
    memory[box_count], memory[box_species:box_species + 2] = 1, (15, 0xFF)
    before = memory.copy()
    writes = deposit_writes(memory, symbols, 1)
    assert all(int(before[a]) != v for a, v in writes)         # only what changes
    for a, v in writes:
        memory[a] = v
    assert memory[symbols["wPartyCount"][1]] == 1 and memory[species + 1] == 0xFF
    assert memory[box_count] == 3 and memory[box_species:box_species + 4].tolist() == [15, 36, 129, 0xFF]
    for k, j in ((1, 1), (2, 2)):                               # box slot k <- party member j
        struct = before[mon + MON_BYTES * j:mon + MON_BYTES * j + 33].copy()
        struct[3] = before[mon + MON_BYTES * j + 33]             # the box level is its level
        assert memory[box_mon + 33 * k:box_mon + 33 * (k + 1)].tolist() == struct.tolist()
        assert memory[box_ot + NAME_BYTES * k] == 0x90 + j and memory[box_nicks + NAME_BYTES * k] == 0x80 + j


def test_a_full_box_takes_no_more_deposits():
    from poke.party import deposit_writes
    from poke.symbols import load

    symbols = load()
    memory = np.zeros(0x10000, np.uint8)
    memory[symbols["wPartyCount"][1]] = 3
    memory[symbols["wPartySpecies"][1]:symbols["wPartySpecies"][1] + 4] = (84, 36, 129, 0xFF)
    memory[symbols["wBoxCount"][1]] = 19
    for a, v in deposit_writes(memory, symbols, 1):
        memory[a] = v
    assert memory[symbols["wBoxCount"][1]] == 20 and memory[symbols["wPartyCount"][1]] == 1


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_a_withdraw_moves_a_box_member_to_the_party_as_the_pc_does():
    # 1,319,080: the video's party menu lists ARTICUNO where the emulator's
    # party has PIDGEOT and the box ARTICUNO -- the video swapped them at a
    # PC in a cut. The PC's WITHDRAW (`_MoveMon`) appends the box member to
    # the party: its 33 bytes, its level the box level, its stats from its
    # DVs and stat exp; the box closes up behind it.
    from poke.party import MON_BYTES, NAME_BYTES, _base, _stat, species_by_name, withdraw_writes
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    ids = species_by_name(rom, symbols)
    species, mon = symbols["wPartySpecies"][1], symbols["wPartyMon1"][1]
    nicks = symbols["wPartyMonNicks"][1]
    box_count, box_species = symbols["wBoxCount"][1], symbols["wBoxSpecies"][1]
    box_mon, box_ot, box_nicks = (symbols[n][1] for n in ("wBoxMon1", "wBoxMonOT", "wBoxMonNicks"))
    memory = np.zeros(0x10000, np.uint8)
    memory[symbols["wPartyCount"][1]] = 1
    memory[species:species + 2] = (ids["PIKACHU"], 0xFF)
    boxed = [ids["ONIX"], ids["ARTICUNO"], ids["LAPRAS"]]
    memory[box_count], memory[box_species:box_species + 4] = 3, boxed + [0xFF]
    for k, s in enumerate(boxed):
        at = box_mon + 33 * k
        memory[at:at + 33] = np.arange(33) + 60 * k
        memory[at] = s
        memory[at + 1:at + 3] = (0, 140 + k)                      # HP
        memory[at + 3] = 50                                       # box level
        memory[at + 17:at + 27] = 0                               # no stat exp
        memory[at + 27:at + 29] = (0xAB, 0xCD)                    # DVs
        memory[box_ot + NAME_BYTES * k:box_ot + NAME_BYTES * (k + 1)] = 0x90 + k
        memory[box_nicks + NAME_BYTES * k:box_nicks + NAME_BYTES * (k + 1)] = 0x80 + k
    before = memory.copy()
    writes = withdraw_writes(memory, rom, symbols, 1)
    assert all(int(before[a]) != v for a, v in writes)         # only what changes
    for a, v in writes:
        memory[a] = v
    assert memory[symbols["wPartyCount"][1]] == 2
    assert memory[species:species + 3].tolist() == [ids["PIKACHU"], ids["ARTICUNO"], 0xFF]
    got = memory[mon + MON_BYTES:mon + 2 * MON_BYTES]
    assert got[:33].tolist() == before[box_mon + 33:box_mon + 66].tolist()
    base = _base(rom, symbols, ids["ARTICUNO"])
    dvs = (0xA, 0xB, 0xC, 0xD)
    hp_dv = sum((dv & 1) << (3 - k) for k, dv in enumerate(dvs))
    assert got[33] == 50 and (int(got[34]) << 8 | int(got[35])) == _stat(base[1], hp_dv, 0, 50, hp=True)
    for k in range(4):
        assert (int(got[36 + 2 * k]) << 8 | int(got[37 + 2 * k])) == _stat(base[2 + k], dvs[k], 0, 50)
    assert memory[nicks + NAME_BYTES] == 0x81 and memory[symbols["wPartyMonOT"][1] + NAME_BYTES] == 0x91
    assert memory[box_count] == 2
    assert memory[box_species:box_species + 3].tolist() == [ids["ONIX"], ids["LAPRAS"], 0xFF]
    assert memory[box_mon + 33:box_mon + 66].tolist() == before[box_mon + 66:box_mon + 99].tolist()
    assert memory[box_ot + NAME_BYTES] == 0x92 and memory[box_nicks + NAME_BYTES] == 0x82


def test_money_a_box_shows_is_written_in_bcd():
    from poke.party import money_writes
    from poke.symbols import load

    symbols = load()
    at = symbols["wPlayerMoney"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[at:at + 3] = (0x00, 0x35, 0x55)                      # ¥3555
    assert money_writes(memory, symbols, 655) == [(at, 0x00), (at + 1, 0x06), (at + 2, 0x55)]
    assert money_writes(memory, symbols, 3555) == []
    assert money_writes(memory, symbols, 123456)[0] == (at, 0x12)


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


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_a_bag_shown_to_its_end_holds_nothing_after():
    # 666,054: the video's bag, scrolled to CANCEL, ends at HM02; the
    # emulator's, the cut's items written first, kept its POKé BALL after.
    from poke.party import bag_writes, items_by_name
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    ids = items_by_name(rom, symbols)
    count, at = symbols["wNumBagItems"][1], symbols["wBagItems"][1]
    memory = np.zeros(0x10000, np.uint8)
    held = [("BICYCLE", 1), ("HM02", 1), ("POKé BALL", 4)]
    memory[count] = len(held)
    for i, (name, q) in enumerate(held):
        memory[at + 2 * i:at + 2 * i + 2] = (ids[name], q)
    memory[at + 2 * len(held)] = 0xFF
    shown = [("BICYCLE", 1), ("HM02", 1), ("CANCEL", 0)]
    for a, v in bag_writes(memory, rom, symbols, shown):
        memory[a] = v
    assert memory[count] == 2
    assert memory[at:at + 5].tolist() == [ids["BICYCLE"], 1, ids["HM02"], 1, 0xFF]
    assert bag_writes(memory, rom, symbols, shown) == []
    # Its end scrolled to, the top not shown: what is above kept.
    memory[count] = len(held)
    for i, (name, q) in enumerate(held):
        memory[at + 2 * i:at + 2 * i + 2] = (ids[name], q)
    memory[at + 2 * len(held)] = 0xFF
    for a, v in bag_writes(memory, rom, symbols, [("HM02", 1), ("CANCEL", 0)]):
        memory[a] = v
    assert memory[count] == 2
    assert memory[at:at + 5].tolist() == [ids["BICYCLE"], 1, ids["HM02"], 1, 0xFF]


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_a_bag_shown_to_its_end_with_an_item_more_keeps_what_is_above():
    # 1,058,953: the video's bag, scrolled to CANCEL, ends MAX POTION, HM03,
    # HM04, RARE CANDY; the emulator's ends at HM04, the RARE CANDY picked up
    # in a cut. What is above MAX POTION is kept, the RARE CANDY after HM04.
    from poke.party import bag_writes, items_by_name
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    ids = items_by_name(rom, symbols)
    count, at = symbols["wNumBagItems"][1], symbols["wBagItems"][1]
    memory = np.zeros(0x10000, np.uint8)
    held = [("BICYCLE", 1), ("POKé BALL", 4), ("MAX POTION", 1), ("HM03", 1), ("HM04", 1)]
    memory[count] = len(held)
    for i, (name, q) in enumerate(held):
        memory[at + 2 * i:at + 2 * i + 2] = (ids[name], q)
    memory[at + 2 * len(held)] = 0xFF
    shown = [("MAX POTION", 1), ("HM03", 1), ("HM04", 1), ("RARE CANDY", 1), ("CANCEL", 0)]
    for a, v in bag_writes(memory, rom, symbols, shown):
        memory[a] = v
    assert memory[count] == 6
    assert memory[at:at + 13].tolist() == [
        ids["BICYCLE"], 1, ids["POKé BALL"], 4, ids["MAX POTION"], 1, ids["HM03"], 1,
        ids["HM04"], 1, ids["RARE CANDY"], 1, 0xFF]
    assert bag_writes(memory, rom, symbols, shown) == []


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_a_bag_shown_scrolled_down_its_list_keeps_the_bags_order():
    # 414,600: the video's bag, scrolled four down, shows HP UP, ESCAPE
    # ROPE, MOON STONE and HELIX FOSSIL -- the emulator's fifth to eighth.
    # Put first, the MOON STONE the player picks at the cursor's slot is
    # a POKé BALL, and the evolution takes a ball instead (415,810).
    from poke.party import bag_writes, items_by_name
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    ids = items_by_name(rom, symbols)
    count, at = symbols["wNumBagItems"][1], symbols["wBagItems"][1]
    names = ["BICYCLE", "TOWN MAP", "POKé BALL", "POTION", "HP UP", "ESCAPE ROPE",
             "MOON STONE", "HELIX FOSSIL"]
    memory = np.zeros(0x10000, np.uint8)
    memory[count] = len(names)
    for i, name in enumerate(names):
        memory[at + 2 * i:at + 2 * i + 2] = (ids[name], 5 if name == "POKé BALL" else 1)
    memory[at + 2 * len(names)] = 0xFF
    shown = [("HP UP", 1), ("ESCAPE ROPE", 1), ("MOON STONE", 1), ("HELIX FOSSIL", 1)]
    assert bag_writes(memory, rom, symbols, shown) == []
    # Shown with a quantity it does not hold, that slot's quantity only.
    assert bag_writes(memory, rom, symbols, [("TOWN MAP", 1), ("POKé BALL", 6)]) == [
        (at + 2 * 2 + 1, 6)]


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_an_item_a_bag_list_skips_between_two_it_shows_was_put_away_in_the_pc():
    # 1,337,740: after a cut (shopping, the PC), the video's bag lists
    # SUPER REPEL then HYPER POTION x31; the emulator's held HM02 between
    # them. Kept and moved below, the bag stayed a kind too full, and TM47
    # found 22,000 frames on had no room (1,359,509). Put away: in the PC's
    # item box, the bag closed up.
    from poke.party import bag_writes, items_by_name
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    ids = items_by_name(rom, symbols)
    count, at = symbols["wNumBagItems"][1], symbols["wBagItems"][1]
    boxed, box = symbols["wNumBoxItems"][1], symbols["wBoxItems"][1]
    memory = np.zeros(0x10000, np.uint8)
    held = [("BICYCLE", 1), ("SUPER POTION", 1), ("GREAT BALL", 7), ("REVIVE", 5),
            ("SUPER REPEL", 2), ("HM02", 1), ("HYPER POTION", 16), ("POKé FLUTE", 1)]
    memory[count] = len(held)
    for i, (name, q) in enumerate(held):
        memory[at + 2 * i:at + 2 * i + 2] = (ids[name], q)
    memory[at + 2 * len(held)] = 0xFF
    memory[boxed] = 1
    memory[box:box + 3] = (ids["POTION"], 3, 0xFF)
    shown = [("BICYCLE", 1), ("SUPER POTION", 1), ("GREAT BALL", 6), ("REVIVE", 11),
             ("SUPER REPEL", 1), ("HYPER POTION", 31)]
    for a, v in bag_writes(memory, rom, symbols, shown):
        memory[a] = v
    assert memory[count] == 7
    assert memory[at:at + 15].tolist() == [
        ids["BICYCLE"], 1, ids["SUPER POTION"], 1, ids["GREAT BALL"], 6, ids["REVIVE"], 11,
        ids["SUPER REPEL"], 1, ids["HYPER POTION"], 31, ids["POKé FLUTE"], 1, 0xFF]
    assert memory[boxed] == 2
    assert memory[box:box + 5].tolist() == [ids["POTION"], 3, ids["HM02"], 1, 0xFF]
    assert bag_writes(memory, rom, symbols, shown) == []


@pytest.mark.skipif(not ROM.exists(), reason="needs the ROM")
def test_an_item_between_two_a_list_shows_the_other_way_round_is_kept():
    # The two shown in the order the emulator does not hold them: the list
    # was reordered (SELECT), so what lies between them may be moved, not
    # put away.
    from poke.party import bag_writes, items_by_name
    from poke.symbols import load

    rom, symbols = ROM.read_bytes(), load()
    ids = items_by_name(rom, symbols)
    count, at = symbols["wNumBagItems"][1], symbols["wBagItems"][1]
    boxed = symbols["wNumBoxItems"][1]
    memory = np.zeros(0x10000, np.uint8)
    held = [("BICYCLE", 1), ("HYPER POTION", 16), ("HM02", 1), ("SUPER REPEL", 2)]
    memory[count] = len(held)
    for i, (name, q) in enumerate(held):
        memory[at + 2 * i:at + 2 * i + 2] = (ids[name], q)
    memory[at + 2 * len(held)] = 0xFF
    for a, v in bag_writes(memory, rom, symbols, [("BICYCLE", 1), ("SUPER REPEL", 2),
                                                   ("HYPER POTION", 16)]):
        memory[a] = v
    assert memory[count] == 4 and memory[boxed] == 0
    assert memory[at + 6] == ids["HM02"]
