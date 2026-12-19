from pathlib import Path

import numpy as np
import pytest

from tests.test_screen_text import CLASSES, _font, _screen

ROM, VIDEO = Path("pokeyellow.gbc"), Path("data/longplay/video.h5")


def test_a_drawn_party_menu_parses():
    from poke.screens import party_screen

    font = _font()
    frame = _screen(font, {(0, 3): "CHARMELEON", (0, 14): "16", (1, 13): "40/ 40",
                           (2, 3): "PIDGEY", (2, 14): "16", (2, 17): "PAR", (3, 13): "41/ 41",
                           (14, 1): "Choose a POK"})
    party = party_screen(frame, CLASSES, font)
    assert party == [{"name": "CHARMELEON", "level": 16, "hp": 40, "max_hp": 40, "status": None},
                     {"name": "PIDGEY", "level": 16, "hp": 41, "max_hp": 41, "status": "PAR"}]


def test_a_battles_party_menu_parses_under_its_two_row_prompt():
    # 128,784: a battle asks "Bring out which" and, a row apart, "POKéMON?".
    from poke.screens import party_screen

    font = _font()
    frame = _screen(font, {(0, 3): "PIKACHU", (0, 14): "15", (1, 13): "35/ 38",
                           (14, 1): "Bring out which", (16, 1): "POK"})
    assert [p["name"] for p in party_screen(frame, CLASSES, font)] == ["PIKACHU"]


def test_a_tm_menu_parses_its_members_without_their_hp():
    # 414,683: a TM's "Use item on which POKéMON?" lists each member with
    # ABLE or NOT ABLE where the party menu has its HP -- the first screen
    # after a cut of grinding to show the levels it left.
    from poke.screens import party_screen

    font = _font()
    frame = _screen(font, {(0, 3): "IVYSAUR", (0, 14): "18", (1, 11): "NOT ABLE",
                           (2, 3): "NIDORINA", (2, 14): "25", (3, 11): "ABLE",
                           (14, 1): "Use item on which"})
    assert party_screen(frame, CLASSES, font) == [
        {"name": "IVYSAUR", "level": 18, "hp": None, "max_hp": None, "status": None},
        {"name": "NIDORINA", "level": 25, "hp": None, "max_hp": None, "status": None}]


def test_the_party_menus_cursor_is_read():
    # 414,683: the TM's menu opens with its cursor on the first member, in
    # column 0 of that member's second row.
    from poke.screens import party_cursor

    font = _font()
    rows = {(0, 3): "IVYSAUR", (0, 14): "18", (1, 11): "NOT ABLE",
            (2, 3): "NIDORINA", (2, 14): "25", (3, 11): "ABLE", (14, 1): "Use item on which"}
    assert party_cursor(_screen(font, {**rows, (1, 0): "▶"}), CLASSES, font) == 0
    assert party_cursor(_screen(font, {**rows, (3, 0): "▶"}), CLASSES, font) == 1
    assert party_cursor(_screen(font, rows), CLASSES, font) is None
    assert party_cursor(_screen(font, {(1, 0): "▶"}), CLASSES, font) is None    # no menu


def test_no_party_menu_without_its_prompt():
    from poke.screens import party_screen

    font = _font()
    frame = _screen(font, {(0, 3): "PIKACHU", (0, 14): "16", (1, 13): "40/ 40"})
    assert party_screen(frame, CLASSES, font) is None


def test_a_bag_list_over_the_start_menu_parses_with_its_quantities():
    # The bag opens over the START menu, whose EXIT stays in sight below it.
    from poke.screens import bag_screen

    font = _font()
    frame = _screen(font, {(4, 6): "BICYCLE", (6, 6): "POTION", (7, 14): "× 3",
                           (8, 6): "CANCEL", (14, 12): "EXIT"})
    assert bag_screen(frame, CLASSES, font) == [("BICYCLE", 1), ("POTION", 3)]


def test_a_bags_end_is_read_where_asked():
    # 666,054: the video's bag ends at HM02, then CANCEL; the emulator's
    # had a POKé BALL after it. Asked, CANCEL ends the list as a marker.
    from poke.screens import bag_screen

    font = _font()
    frame = _screen(font, {(4, 6): "POTION", (5, 14): "× 5", (6, 6): "CANCEL"})
    assert bag_screen(frame, CLASSES, font) == [("POTION", 5)]
    assert bag_screen(frame, CLASSES, font, ended=True) == [("POTION", 5), ("CANCEL", 0)]
    frame = _screen(font, {(4, 6): "POTION", (5, 14): "× 5", (6, 6): "TOWN MAP"})
    assert bag_screen(frame, CLASSES, font, ended=True) == [("POTION", 5), ("TOWN MAP", 1)]


def test_an_item_with_an_e_acute_and_a_space_is_read():
    # 65,192: the bag's POKé BALL x10 was dropped, its name neither all
    # capitals nor one word.
    from poke.screens import bag_screen

    font = _font()
    frame = _screen(font, {(4, 6): "POTION", (5, 14): "× 5", (6, 6): "TOWN MAP",
                           (8, 6): "POKé BALL", (9, 14): "×10", (10, 6): "CANCEL"})
    assert bag_screen(frame, CLASSES, font) == [("POTION", 5), ("TOWN MAP", 1), ("POKé BALL", 10)]


def test_the_start_menu_is_not_a_bag_list():
    from poke.screens import bag_screen

    font = _font()
    frame = _screen(font, {(2, 12): "POKéDEX", (4, 12): "POKéMON", (6, 12): "ITEM",
                           (8, 12): "RED", (10, 12): "SAVE", (12, 12): "OPTION"})
    assert bag_screen(frame, CLASSES, font) is None


def test_a_shop_list_is_not_the_bag():
    from poke.screens import bag_screen

    font = _font()
    frame = _screen(font, {(4, 6): "POTION", (5, 14): "¥300", (6, 6): "CANCEL"})
    assert bag_screen(frame, CLASSES, font) is None


def test_a_drawn_party_submenu_names_its_mon_and_field_moves():
    from poke.screens import party_submenu

    font = _font()
    frame = _screen(font, {(10, 3): "IVYSAUR", (11, 0): "▷", (10, 12): "▶CUT",
                           (12, 13): "STATS", (14, 13): "SWITCH", (16, 13): "CANCEL"})
    assert party_submenu(frame, CLASSES, font) == (5, "IVYSAUR", ["CUT"])
    no_moves = _screen(font, {(0, 3): "PIKACHU", (1, 0): "▷", (12, 13): "STATS",
                              (14, 13): "SWITCH", (16, 13): "CANCEL"})
    assert party_submenu(no_moves, CLASSES, font) == (0, "PIKACHU", [])
    assert party_submenu(_screen(font, {(10, 3): "IVYSAUR"}), CLASSES, font) is None


def test_a_drawn_battle_move_menu_names_the_mon_its_moves_and_pp():
    from poke.screens import battle_moves

    font = _font()
    frame = _screen(font, {(7, 10): "NIDORAN♀", (9, 1): "TYPE/", (11, 5): "35/35",
                           (13, 5): "▶SCRATCH", (14, 6): "TACKLE", (15, 6): "-", (16, 6): "-"})
    assert battle_moves(frame, CLASSES, font) == ("NIDORAN♀", ["SCRATCH", "TACKLE"], 0, 35, 35)
    assert battle_moves(_screen(font, {(13, 5): "▶SCRATCH"}), CLASSES, font) is None


def test_a_drawn_battle_hud_names_the_players_member_its_level_and_hp():
    # 57,250: "Go! PIKACHU!" shows :L9 26/26, where the emulator's is :L6
    # 20/20 -- grinding the video cut out.
    from poke.screens import battle_hud

    font = _font()
    frame = _screen(font, {(0, 1): "NIDORAN♀", (7, 10): "PIKACHU", (8, 15): "9",
                           (10, 12): "26/ 26", (14, 1): "Go! PIKACHU!"})
    assert battle_hud(frame, CLASSES, font) == {"name": "PIKACHU", "level": 9, "hp": 26,
                                                 "max_hp": 26}
    two = _screen(font, {(7, 10): "PIKACHU", (8, 15): "12", (10, 12): "7/ 31"})
    assert battle_hud(two, CLASSES, font)["level"] == 12
    assert battle_hud(_screen(font, {(7, 10): "PIKACHU", (8, 15): "9"}), CLASSES, font) is None
    assert battle_hud(_screen(font, {(14, 1): "Go! PIKACHU!"}), CLASSES, font) is None


def test_a_drawn_level_up_window_reads_its_four_stats():
    # 60,612: "PIKACHU grew to level 10!" over ATTACK 18, DEFENSE 13,
    # SPEED 25, SPECIAL 17.
    from poke.screens import level_up_stats

    font = _font()
    frame = _screen(font, {(3, 11): "ATTACK", (4, 16): "18", (5, 11): "DEFENSE", (6, 16): "13",
                           (7, 11): "SPEED", (8, 15): "125", (9, 11): "SPECIAL", (10, 16): "17",
                           (14, 1): "PIKACHU grew"})
    assert level_up_stats(frame, CLASSES, font) == {"attack": 18, "defense": 13, "speed": 125,
                                                     "special": 17}
    partial = _screen(font, {(7, 11): "SPEED", (8, 16): "25", (9, 11): "SPECIAL", (10, 16): "17"})
    assert level_up_stats(partial, CLASSES, font) is None


def test_a_drawn_level_up_text_names_who_grew_and_to_what_level():
    # 85,850: "NIDORAN♀ grew / to level 3!" under PIKACHU's box: the member
    # that grew is not the one out.
    from poke.screens import level_up_text

    font = _font()
    frame = _screen(font, {(7, 10): "PIKACHU", (14, 1): "NIDORAN♀ grew", (16, 1): "to level 3!"})
    assert level_up_text(frame, CLASSES, font) == ("NIDORAN♀", 3)
    ten = _screen(font, {(14, 1): "PIKACHU grew", (16, 1): "to level 10!"})
    assert level_up_text(ten, CLASSES, font) == ("PIKACHU", 10)
    assert level_up_text(_screen(font, {(14, 1): "NIDORAN♀ grew"}), CLASSES, font) is None
    assert level_up_text(_screen(font, {(14, 1): "Go! PIKACHU!"}), CLASSES, font) is None


def test_a_drawn_money_box_reads_its_amount():
    # 97,541 in Pewter's museum: the box over "It's ¥50 for a child's
    # ticket." shows ¥655, the emulator's ¥3555 -- POKé BALLs a cut bought.
    from poke.screens import money_box

    font = _font()
    assert money_box(_screen(font, {(0, 13): "MONEY", (1, 15): "¥655"}), CLASSES, font) == 655
    assert money_box(_screen(font, {(0, 13): "MONEY", (1, 13): "¥3555"}), CLASSES, font) == 3555
    assert money_box(_screen(font, {(0, 13): "MONEY"}), CLASSES, font) is None
    assert money_box(_screen(font, {(1, 15): "¥655"}), CLASSES, font) is None


@pytest.mark.skipif(not (ROM.exists() and VIDEO.exists()), reason="needs the ROM and the video")
def test_the_videos_battle_hud_parses():
    import h5py

    from poke.screen_text import font
    from poke.screens import battle_hud
    from poke.symbols import load
    from scripts.sync_opening import text_classes, video_frames

    glyphs = font(ROM.read_bytes(), load())
    with h5py.File(VIDEO) as h5:
        classes = text_classes(h5["colours"][:])
        go = video_frames(h5, 57265, 1)[0]
        appeared = video_frames(h5, 57186, 1)[0]
        grew = video_frames(h5, 60612, 1)[0]
    assert battle_hud(go, classes, glyphs) == {"name": "PIKACHU", "level": 9, "hp": 26,
                                                "max_hp": 26}
    assert battle_hud(appeared, classes, glyphs) is None
    from poke.screens import level_up_stats

    assert level_up_stats(grew, classes, glyphs) == {"attack": 18, "defense": 13, "speed": 25,
                                                      "special": 17}
    assert level_up_stats(go, classes, glyphs) is None
    from poke.screens import level_up_text

    with h5py.File(VIDEO) as h5:
        nidoran = video_frames(h5, 85880, 1)[0]
    assert level_up_text(nidoran, classes, glyphs) == ("NIDORAN♀", 3)
    assert level_up_stats(nidoran, classes, glyphs) == {"attack": 8, "defense": 8, "speed": 8,
                                                         "special": 8}
    assert level_up_text(go, classes, glyphs) is None
    from poke.screens import money_box

    with h5py.File(VIDEO) as h5:
        museum = video_frames(h5, 97580, 1)[0]
    assert money_box(museum, classes, glyphs) == 655
    assert money_box(go, classes, glyphs) is None
    from poke.screens import battle_moves

    with h5py.File(VIDEO) as h5:
        gym = video_frames(h5, 107960, 1)[0]
    assert battle_moves(gym, classes, glyphs) == (
        "NIDORAN♀", ["SCRATCH", "TACKLE", "GROWL", "DOUBLE KICK"], 0, 35, 35)


@pytest.mark.skipif(not (ROM.exists() and VIDEO.exists()), reason="needs the ROM and the video")
def test_the_videos_party_and_bag_screens_parse():
    import h5py

    from poke.screen_text import font
    from poke.screens import bag_screen, battle_moves, party_screen, party_submenu
    from poke.symbols import load
    from scripts.sync_opening import text_classes, video_frames

    glyphs = font(ROM.read_bytes(), load())
    with h5py.File(VIDEO) as h5:
        classes = text_classes(h5["colours"][:])
        celadon = video_frames(h5, 659900, 1)[0]
        mtmoon = video_frames(h5, 153300, 1)[0]
        bring_out = video_frames(h5, 128820, 1)[0]
        viridian = video_frames(h5, 1315620, 1)[0]
        bag_over_start = video_frames(h5, 1315600, 1)[0]
        submenu = video_frames(h5, 659922, 1)[0]
        fight, fight_growl = video_frames(h5, 154720, 1)[0], video_frames(h5, 154800, 1)[0]
        tm = video_frames(h5, 414700, 1)[0]
    from poke.screens import party_cursor

    # 414,700: a TM's "Use item on which POKéMON?", ABLE or NOT ABLE for HP.
    assert [(p["name"], p["level"], p["hp"]) for p in party_screen(tm, classes, glyphs)] == [
        ("IVYSAUR", 18, None), ("PIDGEOTTO", 19, None), ("PIKACHU", 23, None),
        ("CHARMELEON", 19, None), ("NIDORINA", 25, None)]
    assert party_cursor(tm, classes, glyphs) == 0
    party = party_screen(celadon, classes, glyphs)
    assert [p["level"] for p in party] == [26, 27, 28, 26, 26, 25]
    assert party[1]["name"] == "PIDGEOTTO" and party[1]["status"] == "PAR"
    assert party[0]["hp"] == 24 and party[0]["max_hp"] == 74
    assert party[2]["name"] == "CHARMELEON"            # ten letters: columns 3-12
    assert [p["name"] for p in party_screen(mtmoon, classes, glyphs)] == [
        "PIKACHU", "PIDGEY", "NIDORAN♀", "MAGIKARP"]
    assert [(p["name"], p["level"], p["max_hp"]) for p in party_screen(bring_out, classes, glyphs)] == [
        ("PIKACHU", 15, 38), ("PIDGEY", 15, 39), ("NIDORAN♀", 15, 46)]
    assert ("BICYCLE", 1) in bag_screen(viridian, classes, glyphs)
    assert bag_screen(bag_over_start, classes, glyphs) == [
        ("BICYCLE", 1), ("SUPER POTION", 1), ("GREAT BALL", 6), ("REVIVE", 11)]
    assert party_submenu(submenu, classes, glyphs) == (5, "IVYSAUR", ["CUT"])
    moves = ["SCRATCH", "TACKLE", "GROWL", "DOUBLE KICK"]
    assert battle_moves(fight, classes, glyphs) == ("NIDORAN♀", moves, 0, 35, 35)
    assert battle_moves(fight_growl, classes, glyphs) == ("NIDORAN♀", moves, 2, 40, 40)
