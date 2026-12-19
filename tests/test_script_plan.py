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


def test_start_menu_holds_buttons_until_position_changes():
    t, b = trace(60), np.zeros(60, np.uint8)
    b[10] = 1 << 6                    # START
    b[20] = 1 << 5                    # B closes it
    ps = phases(t, b, 0, 60)
    assert kinds(ps) == ["idle", "menu", "idle"]
    assert (ps[1].f0, ps[1].f1) == (10, 21)
    assert ps[1].buttons == [int(v) for v in b[10:21]]
