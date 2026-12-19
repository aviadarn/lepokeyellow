"""Leg plans: phases from a per-frame trace (synthetic traces)."""

import numpy as np

from poke.script.plan import A_BIT, TWO_OPTION_MENU, phases
from poke.script.quiet import TRACE_FIELDS


def trace(n):
    t = {k: np.zeros(n, np.int64) for k in TRACE_FIELDS}
    t["map"][:] = 40
    t["y"][:], t["x"][:] = 5, 5
    t["text_box_id"][:] = 1
    return t


def kinds(ps):
    return [p.kind for p in ps]


def test_walk_then_interact_then_text():
    t, b = trace(60), np.zeros(60, np.uint8)
    for i in range(10, 20):           # walk right one tile per 2 frames
        t["x"][i:] = 5 + (i - 8) // 2
        t["walk_counter"][i] = 1
    t["facing"][20:] = 12
    b[29] = A_BIT
    t["dialog"][30:50] = 1
    ps = phases(t, b, 0, 60)
    assert kinds(ps) == ["idle", "walk", "idle", "interact", "text", "idle"]
    walk = ps[1]
    assert walk.dest == (40, 5, int(t["x"][19]))
    inter = ps[3]
    assert (inter.f0, inter.f1, inter.facing) == (29, 30, 12)
    assert (ps[4].f0, ps[4].f1) == (30, 50)


def test_choice_phase_replays_human_buttons():
    t, b = trace(80), np.zeros(80, np.uint8)
    t["dialog"][10:70] = 1
    t["text_box_id"][30:50] = TWO_OPTION_MENU
    b[35], b[40] = 2, A_BIT           # down, A
    ps = phases(t, b, 0, 80)
    assert kinds(ps) == ["idle", "text", "choice", "text", "idle"]
    ch = ps[2]
    assert (ch.f0, ch.f1) == (30, 50)
    assert ch.buttons == [int(v) for v in b[30:50]]


def test_battle_wins_over_dialog():
    t, b = trace(30), np.zeros(30, np.uint8)
    t["dialog"][:] = 1
    t["battle"][10:20] = 1
    assert kinds(phases(t, b, 0, 30)) == ["text", "battle", "text"]


def test_zero_length_leg_has_no_phases():
    t, b = trace(10), np.zeros(10, np.uint8)
    assert phases(t, b, 4, 4) == []


def test_start_menu_is_replayed_as_choice():
    t, b = trace(60), np.zeros(60, np.uint8)
    b[10] = 1 << 6                    # START
    b[20] = 1 << 5                    # B closes it
    ps = phases(t, b, 0, 60)
    assert kinds(ps) == ["idle", "choice", "idle"]
    assert (ps[1].f0, ps[1].f1) == (10, 21)
    assert ps[1].buttons == [int(v) for v in b[10:21]]


def test_frozen_list_menu_without_dpad_stays_menu():
    t, b = trace(80), np.zeros(80, np.uint8)
    t["text_box_id"][10:50] = 13      # list menu id, 40 frozen frames
    ps = phases(t, b, 0, 80)
    assert kinds(ps) == ["idle", "menu", "idle"]
    assert ps[1].buttons == [0] * 40


def test_dpad_inside_text_becomes_choice():
    t, b = trace(100), np.zeros(100, np.uint8)
    t["dialog"][10:80] = 1
    b[40] = 1                         # up inside a frozen text stretch (naming keyboard)
    ps = phases(t, b, 0, 100)
    assert kinds(ps) == ["idle", "text", "choice", "idle"]
    assert (ps[1].f0, ps[1].f1) == (10, 30)           # first press - 10 frames
    assert (ps[2].f0, ps[2].f1) == (30, 80)
    assert ps[2].buttons == [int(v) for v in b[30:80]]


def test_dpad_in_last_20_frames_of_text_is_ignored():
    t, b = trace(100), np.zeros(100, np.uint8)
    t["dialog"][10:60] = 1
    b[45] = 8                         # the player starts walking as the box closes
    assert kinds(phases(t, b, 0, 100)) == ["idle", "text", "idle"]


def test_dialog_opened_by_a_that_is_a_choice_keeps_interact():
    t, b = trace(100), np.zeros(100, np.uint8)
    t["facing"][:] = 4
    b[29] = A_BIT
    t["dialog"][30:80] = 1
    b[35] = 2                         # down: the stretch is a choice from its first frame
    ps = phases(t, b, 0, 100)
    assert kinds(ps) == ["idle", "interact", "choice", "idle"]
    assert (ps[1].f0, ps[1].f1, ps[1].facing) == (29, 30, 4)
    assert (ps[2].f0, ps[2].f1) == (30, 80)


def test_menu_item_move_in_text_makes_choice():
    t, b = trace(100), np.zeros(100, np.uint8)
    t["dialog"][10:80] = 1
    t["menu_item"][40:] = 1
    b[45] = A_BIT
    ps = phases(t, b, 0, 100)
    assert kinds(ps) == ["idle", "text", "choice", "text", "idle"]
    assert (ps[2].f0, ps[2].f1) == (25, 47)           # 15 before the move .. A press + 2
    assert ps[2].buttons == [int(v) for v in b[25:47]]


def test_interact_lag_boundary():
    for lag, expect in ((8, True), (9, False)):
        t, b = trace(60), np.zeros(60, np.uint8)
        b[30 - lag] = A_BIT
        t["dialog"][30:50] = 1
        ps = phases(t, b, 0, 60)
        assert ("interact" in kinds(ps)) is expect, lag
        if expect:
            assert (ps[1].f0, ps[1].f1) == (22, 30)


def test_leg_starting_after_zero_uses_lookbehind_frame():
    t, b = trace(60), np.zeros(60, np.uint8)
    t["x"][20:] = 6                   # one step lands exactly on the leg's first frame
    ps = phases(t, b, 20, 40)
    assert kinds(ps) == ["walk", "idle"] or kinds(ps) == ["walk"]
    assert ps[0].f0 == 20 and ps[0].dest == (40, 5, 6)
    t2 = trace(60)
    t2["x"][10:] = 6
    assert kinds(phases(t2, b, 20, 40)) == ["idle"]   # the step is before the leg


def test_dpad_while_position_changes_stays_text():
    t, b = trace(60), np.zeros(60, np.uint8)
    t["dialog"][10:50] = 1
    t["x"][30:] = 6
    b[30] = 8
    assert "choice" not in kinds(phases(t, b, 0, 60))
