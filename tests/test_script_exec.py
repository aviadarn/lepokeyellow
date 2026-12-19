"""Leg executor and recorder on real PyBoy (poke/script/exec.py, poke/script/record.py).

Slow (each test boots the emulator and plays up to a few thousand frames) but in
the suite. They need the quiet states (states/longplay/yellow_quiet) and, for the
choice test, the leg table, plans, walk graph and human labels; absent -> skip.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from poke.profile import ROM

STATES = Path("states/longplay/yellow_quiet")
LEGS = Path("data/scripted/legs.json")
PLANS = Path("data/scripted/plans")
GRAPH = Path("data/scripted/walkgraph.npz")
LABELS = Path("data/human/labels_yellow.h5")
FIRST = STATES / "s00000_v600.state"            # the first quiet state (title screen)
BEDROOM = STATES / "s00010_v7208.state"         # first quiet state where the player can walk: (38, 3, 0)

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not (Path(ROM).exists() and FIRST.exists()),
                                 reason="needs the ROM and the quiet states")]

UP, DOWN, LEFT, RIGHT, A, B = 1, 2, 4, 8, 16, 32


def _target_at(state, **over) -> dict:
    """target_of the state itself, with some fields replaced."""
    from poke.script.exec import start_env
    from poke.script.legs import target_of

    env = start_env(state)
    try:
        t = target_of(env)
    finally:
        env.close()
    t.update(over)
    return t


def _bedroom_graph(*extra):
    """The real bedroom (map 38) walk graph, plus invented two-way edges."""
    from poke.script.nav import WalkGraph

    g = WalkGraph()
    if GRAPH.exists():
        real = WalkGraph.load(GRAPH)
        for a, bs in real.adj.items():
            for b in bs:
                if a[0] == 38 and b[0] == 38:
                    g.add_edge(a, b)
    else:                                         # the room as the graph has it
        rows = ["########", "###.....", "........", "........",
                "...#....", "...#....", "#.....#.", "#.....#."]
        free = {(y, x) for y, r in enumerate(rows) for x, c in enumerate(r) if c == "."}
        for y, x in free:
            for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                if (y + dy, x + dx) in free:
                    g.add_edge((38, y, x), (38, y + dy, x + dx))
    for a, b in extra:
        g.add_edge(a, b)
        g.add_edge(b, a)
    return g


def test_zero_length_leg_succeeds():
    from poke.dreamer import check
    from poke.script.exec import run_leg
    from poke.script.pace import Pace

    info = {}
    ok, reason, arrays = run_leg(FIRST, [], _target_at(FIRST), Pace(), np.random.default_rng(0),
                                 budget=1800, graph=_bedroom_graph(), info=info)
    assert (ok, reason) == (True, "at_target")
    assert info["frames"] == 0
    assert arrays["actions"].shape == (0,)
    assert arrays["held_masks"].shape == (0, 24)
    assert arrays["obs"].shape == (0, 144, 160, 3)
    check(arrays)


def test_phases_run_before_success_when_start_is_target():
    """The start already meets the target, but the plan walks away and back
    (as a heal or a chat would): every phase runs before success is taken."""
    from poke.script.exec import run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    info = {}
    plan = [Phase("walk", 0, 50, dest=(38, 3, 2)), Phase("idle", 50, 60),
            Phase("walk", 60, 110, dest=(38, 3, 0))]
    ok, reason, arrays = run_leg(BEDROOM, plan, _target_at(BEDROOM),
                                 Pace(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0),
                                 np.random.default_rng(0), budget=1800, graph=_bedroom_graph(),
                                 info=info)
    assert (ok, reason) == (True, "at_target")
    assert info["frames"] >= 4 * 16                 # two tiles out and two back
    assert 2 in arrays["xs"].tolist()               # it got to (3, 2) before coming back
    assert info["phases_done"] == len(plan)


def test_cutscene_success_ignores_the_place():
    """A cutscene leg's target place is a lull the run cannot come back to (leg 15:
    Pallet, while the script carries the run into Oak's lab): once the plan has
    run, the story alone decides -- flags, key items, owned gates, party."""
    from poke.script.exec import run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    elsewhere = _target_at(BEDROOM, map=0, y=0, x=10)  # Pallet's north edge: another map
    plan = [Phase("walk", 0, 50, dest=(38, 3, 2))]
    quiet_pace = Pace(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0)
    info = {}
    ok, reason, _ = run_leg(BEDROOM, plan, elsewhere, quiet_pace, np.random.default_rng(0),
                            budget=1800, graph=_bedroom_graph(), leg_cls="cutscene", info=info)
    assert (ok, reason) == (True, "at_target")
    assert info["frames"] < 100                     # right after the walk, in the bedroom

    flags = bytearray.fromhex(elsewhere["event_flags"])
    at = next(i for i, b in enumerate(flags) if b != 0xFF)
    flags[at] |= 1 << next(k for k in range(8) if not flags[at] >> k & 1)
    ahead = dict(elsewhere, event_flags=flags.hex())   # a flag the run never sets
    ok, reason, _ = run_leg(BEDROOM, plan, ahead, quiet_pace, np.random.default_rng(0),
                            budget=400, graph=_bedroom_graph(), leg_cls="cutscene")
    assert (ok, reason) == (False, "budget")
    ok, reason, _ = run_leg(BEDROOM, plan, elsewhere, quiet_pace, np.random.default_rng(0),
                            budget=400, graph=_bedroom_graph(), leg_cls="play")
    assert not ok                                   # a play leg still needs map and tile


@pytest.mark.skipif(not (LEGS.exists() and PLANS.exists() and GRAPH.exists()),
                    reason="needs the leg table, plans and walk graph")
def test_walk_to_a_mid_warp_frame_is_done_at_the_door():
    """Leg 28: the first walk's dest (0, 11, 5) is the frame leaving Oak's lab, Pallet's
    id over the lab door's tile; the human then stood at (0, 11, 12) and walked north.
    (0, 11, 5) is also a real Pallet tile: the run must not walk over to it and back."""
    from poke.script.exec import run_leg
    from poke.script.nav import WalkGraph
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    leg = next(x for x in json.loads(LEGS.read_text())["legs"] if x["k"] == 28)
    state = STATES / leg["state"]
    phases = [Phase(**p) for p in json.loads((PLANS / "leg_0028.json").read_text())["phases"]]
    assert tuple(phases[0].dest) == (0, 11, 5)
    plan = phases[:5]                               # out of the lab, then to (0, 12, 12)
    info = {}
    ok, reason, arrays = run_leg(state, plan, _target_at(state, map=0, y=12, x=12),
                                 Pace(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0),
                                 np.random.default_rng(0), budget=3000,
                                 graph=WalkGraph.load(GRAPH), info=info)
    assert (ok, reason) == (True, "at_target")
    xs = arrays["xs"][arrays["map_ids"] == 0].astype(int)
    arrived = int(np.argmax(xs >= 11))              # the first probes are the mid-warp frames
    assert xs[arrived] >= 11 and xs[arrived:].min() >= 11  # then never west towards x=5
    assert info["frames"] < 400


def test_a_stuck_plan_walk_gives_up_and_the_next_phase_runs():
    """A plan walk into the TV (a wall the graph calls a tile) is abandoned after
    WALK_CAP frames of walking; the next phase runs and the leg succeeds."""
    from poke.script.exec import WALK_CAP_MIN, run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    g = _bedroom_graph(((38, 3, 3), (38, 4, 3)))
    plan = [Phase("walk", 0, 50, dest=(38, 4, 3)), Phase("walk", 50, 100, dest=(38, 3, 1))]
    info = {}
    ok, reason, _ = run_leg(BEDROOM, plan, _target_at(BEDROOM, x=1),
                            Pace(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0),
                            np.random.default_rng(0), budget=1800, graph=g, info=info)
    assert (ok, reason) == (True, "at_target")
    assert info["walks_failed"] == 1 and info["walk_timeouts"] == 1 and info["phases_done"] == 2
    assert WALK_CAP_MIN <= info["frames"] < WALK_CAP_MIN + 200


def test_a_one_frame_jump_is_the_games_not_a_walk():
    """Leg 17's last walk phase is 1 frame: the warp's arrival, (40, 11, 12) ->
    (40, 11, 5). No human walks a tile in under 8 frames; the game put the
    player there, and by then the script had led the run deeper into the lab.
    Such a phase, its dest more than a tile away, is not walked."""
    from poke.script.exec import run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    quiet_pace = Pace(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0)
    info = {}
    ok, reason, _ = run_leg(BEDROOM, [Phase("walk", 0, 1, dest=(38, 7, 5))], _target_at(BEDROOM),
                            quiet_pace, np.random.default_rng(0), budget=1800,
                            graph=_bedroom_graph(), info=info)
    assert (ok, reason) == (True, "at_target") and info["frames"] < 10
    info = {}
    ok, reason, arrays = run_leg(BEDROOM, [Phase("walk", 0, 1, dest=(38, 3, 1))],
                                 _target_at(BEDROOM, x=1), quiet_pace, np.random.default_rng(0),
                                 budget=1800, graph=_bedroom_graph(), info=info)
    assert (ok, reason) == (True, "at_target")      # one tile off: the end of a step, walked


def test_budget_with_a_catch_owed_is_no_catch():
    from poke.script.exec import run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    target = _target_at(BEDROOM, y=3, x=2)
    target["party"] += 1                             # the leg should have caught something
    plan = [Phase("walk", 0, 50, dest=(38, 3, 2))]
    quiet_pace = Pace(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0)
    ok, reason, _ = run_leg(BEDROOM, plan, target, quiet_pace, np.random.default_rng(0),
                            budget=400, graph=_bedroom_graph(), catch_species=0x24)
    assert (ok, reason) == (False, "no_catch")
    ok, reason, _ = run_leg(BEDROOM, plan, target, quiet_pace, np.random.default_rng(0),
                            budget=400, graph=_bedroom_graph())
    assert (ok, reason) == (False, "budget")        # nothing to catch: an ordinary budget miss


def test_recorder_arrays_shape():
    from poke.dreamer import PASS, check
    from poke.script.exec import start_env
    from poke.script.record import CONTROLLERS, EXTRA, Recorder

    env = start_env(FIRST)
    try:
        rec = Recorder(env.pyboy, env, leg_id=7, attempt_id=2, state_id=0)
        pressed = [A if 3 <= f < 7 else 0 for f in range(24)] + [0] * 24 + [DOWN] * 2
        for f, mask in enumerate(pressed):
            rec.press(mask, "text" if f < 24 else "nav")
        arrays = rec.arrays(success=True)
    finally:
        env.close()
    check(arrays)
    n = 3                                          # 50 frames, padded to 3 whole steps
    assert arrays["actions"].shape == (n,)
    assert arrays["obs"].shape == (n, 144, 160, 3) and arrays["obs"].dtype == np.uint8
    for key, (dtype, shape) in EXTRA.items():
        assert arrays[key].dtype == dtype and arrays[key].shape == (n,) + shape, key
    held = arrays["held_masks"].reshape(-1)
    assert held[:50].tolist() == pressed and not held[50:].any()
    assert arrays["actions"].tolist() == [4, PASS, PASS]   # A, nothing, a 2-frame tap is no step
    assert arrays["controller_ids"].tolist() == [CONTROLLERS.index("text"),   # the step's majority
                                                 CONTROLLERS.index("nav"),
                                                 CONTROLLERS.index("idle")]   # 2 nav + 22 padding
    assert arrays["episode_starts"].tolist() == [True, False, False]
    assert arrays["leg_ids"].tolist() == [7] * n and arrays["attempt_ids"].tolist() == [2] * n
    assert arrays["success"].all()


def test_budget_stops_a_stuck_leg():
    """Walk into the bedroom's TV: (38, 4, 3) is a wall the graph claims is a tile."""
    from poke.script.exec import run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    wall = (38, 4, 3)
    g = _bedroom_graph(((38, 3, 3), wall))
    budget = 600
    info = {}
    plan = [Phase("walk", 0, 100, dest=wall)]
    ok, reason, arrays = run_leg(BEDROOM, plan, _target_at(BEDROOM, y=4, x=3),
                                 Pace(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0),
                                 np.random.default_rng(0), budget=budget, graph=g, info=info)
    assert (ok, reason) == (False, "budget")
    assert info["frames"] == budget
    assert len(arrays["actions"]) == budget // 24
    assert info["stalls"] >= 2                      # it noticed, more than once
    held = arrays["held_masks"].reshape(-1)[:budget]
    assert ((held & DOWN) > 0).sum() < 0.75 * budget   # waits between pushes, never only pushes


def test_walker_replans_around_blocked_tile():
    """The graph's shortest route (5, 2) -> (5, 4) goes through the TV at (5, 3);
    the walker stalls once, blocks it and goes round below."""
    from poke.script.exec import STALL, run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    g = _bedroom_graph(((38, 5, 2), (38, 5, 3)), ((38, 5, 3), (38, 5, 4)))
    info = {}
    plan = [Phase("walk", 0, 100, dest=(38, 5, 2)), Phase("walk", 100, 200, dest=(38, 5, 4))]
    ok, reason, arrays = run_leg(BEDROOM, plan, _target_at(BEDROOM, y=5, x=4),
                                 Pace(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0),
                                 np.random.default_rng(0), budget=1800, graph=g, info=info)
    assert (ok, reason) == (True, "at_target")
    assert info["stalls"] == 1 and info["replans"] >= 1
    assert info["frames"] < 10 * 17 + 2 * STALL     # ~10 tiles of walking and one stall


@pytest.mark.skipif(not (LEGS.exists() and PLANS.exists() and GRAPH.exists() and LABELS.exists()),
                    reason="needs the leg table, plans, walk graph and labels")
def test_choice_phase_replays_human_buttons():
    """Leg 115: a man in Pewter stops the player, "Did you check out the MUSEUM?"
    YES/NO. The human answered DOWN, B (no). The run must press exactly the
    human's slice from the frame the box opened in this run, and never press A,
    B or a direction on its own while the box is up."""
    import h5py

    from poke.profile import addr
    from poke.script.exec import (CURSOR, human_windows, masked_slice, run_leg, start_env)
    from poke.script.nav import WalkGraph
    from poke.script.pace import Pace
    from poke.script.plan import Phase
    from poke.synth import Pad

    leg = next(x for x in json.loads(LEGS.read_text())["legs"] if x["k"] == 115)
    state = STATES / leg["state"]
    phases = [Phase(**p) for p in json.loads((PLANS / "leg_0115.json").read_text())["phases"]]
    choice = next(p for p in phases if p.kind == "choice")
    plan = phases[:phases.index(choice) + 2]        # walk, idle, text, choice, text
    with h5py.File(LABELS) as f:
        buttons = f["buttons_repaired"][:leg["f1"] + 1]
        writes = f["state_writes"][:]
    windows = human_windows(state, plan, buttons, writes=writes)
    w = windows[choice.f0]
    assert w is not None and 0 <= w < 10            # the box was up from the slice's start

    info = {}
    ok, reason, arrays = run_leg(state, plan, leg["target"], Pace(epsilon=0),
                                 np.random.default_rng(1), budget=3000,
                                 graph=WalkGraph.load(GRAPH), windows=windows, info=info)
    spans = [(r["start"], r["start"] + r["frames"]) for r in info["replays"]]
    rep = next(r for r in info["replays"] if r["f0"] == choice.f0)
    held = arrays["held_masks"].reshape(-1)[:info["frames"]].astype(int)
    want = masked_slice(choice.buttons, w)
    assert held[rep["start"]:rep["start"] + len(want)].tolist() == want
    assert any(m & DOWN for m in want) and any(m & B for m in want)

    # Play the recorded frames again and look at the screen: while the YES/NO
    # cursor is up, every new press belongs to the human's replayed slice.
    env = start_env(state)
    try:
        pad, tm = Pad(env.pyboy), addr("wTileMap")
        before, seen = 0, 0
        for f, mask in enumerate(held):
            up = CURSOR in env.pyboy.memory[tm:tm + 360]
            seen += up
            onset = mask & ~before
            if up and onset:
                assert any(a <= f < b for a, b in spans), f"own press {mask} at {f} on the prompt"
            pad.set(int(mask))
            env.pyboy.tick(1, False)
            before = mask
    finally:
        env.close()
    assert seen > 0


def test_run_leg_closes_its_emulator_and_reports_frames_on_any_exception(monkeypatch):
    """A phase that raises (an unknown kind, after a walk) must not leak the
    PyBoy that run_leg made, and the frames played so far reach `info`: the
    driver's error and timeout rows keep the frames used."""
    import poke.env
    from poke.script.exec import run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    target = _target_at(BEDROOM)
    closed = []
    real_close = poke.env.PokeEnv.close

    def spy(self):
        closed.append(True)
        return real_close(self)

    monkeypatch.setattr(poke.env.PokeEnv, "close", spy)
    plan = [Phase("walk", 0, 50, dest=(38, 3, 2)), Phase("bogus", 50, 60)]
    info = {}
    with pytest.raises(AttributeError):
        run_leg(BEDROOM, plan, target, Pace(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0),
                np.random.default_rng(0), budget=1800, graph=_bedroom_graph(), info=info)
    assert closed == [True]
    assert info["frames"] >= 2 * 8                  # the walk's two steps were played


def _bare_leg(env, plan=(), target=None, budget=1800, graph=None, **kw):
    """A _Leg on a started env, for single-phase tests."""
    from poke.script.exec import _Leg
    from poke.script.pace import Pace
    from poke.script.record import Recorder

    rec = Recorder(env.pyboy, env)
    target = target or _target_at(BEDROOM)
    return _Leg(env, rec, list(plan), target, Pace(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0),
                np.random.default_rng(0), budget, graph or _bedroom_graph(), None, None, 0.3, True, **kw)


def test_a_game_move_phase_forgets_the_last_warps_mid_position():
    """phase_walk's 1-frame game-move branch returned before clearing last_mid:
    a later walk whose dest equals that stale mid-warp position would count as
    done without a step."""
    from poke.script.exec import start_env
    from poke.script.plan import Phase

    env = start_env(BEDROOM)
    try:
        leg = _bare_leg(env)
        leg.last_mid = (37, 1, 7)                   # an earlier warp's mid-warp position
        leg.phase_walk(Phase("walk", 0, 1, dest=(38, 7, 5)))
        assert leg.stats["game_moves"] == 1 and leg.last_mid is None
    finally:
        env.close()


def test_same_state_plan_and_seed_play_the_same_frames():
    """B rolls back to a checkpoint and replays from it: an attempt must be a
    pure function of (state, plan, seed). Pace sampled as the driver does, with
    idles, peeks, turns and detours on."""
    from poke.script.exec import run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    plan = [Phase("walk", 0, 60, dest=(38, 3, 2)), Phase("idle", 60, 90),
            Phase("walk", 90, 160, dest=(38, 6, 5)), Phase("walk", 160, 220, dest=(38, 2, 6))]
    target = _target_at(BEDROOM, y=2, x=6)
    graph = _bedroom_graph()

    def attempt(seed):
        rng = np.random.default_rng(seed)
        pace = Pace().sample(rng)
        info = {}
        ok, reason, arrays = run_leg(BEDROOM, plan, target, pace, rng, budget=1800, graph=graph,
                                     info=info)
        return ok, reason, info, arrays

    a, b, c = attempt(7), attempt(7), attempt(8)
    assert a[:2] == b[:2] == (True, "at_target")
    assert a[2]["frames"] == b[2]["frames"] and a[2]["pace"] == b[2]["pace"]
    for key in ("held_masks", "obs", "actions", "controller_ids", "ys", "xs"):
        assert np.array_equal(a[3][key], b[3][key]), key
    assert not np.array_equal(a[3]["held_masks"], c[3]["held_masks"]) or a[2]["pace"] != c[2]["pace"]


def test_success_is_checked_again_at_the_end_of_the_last_step():
    """The recorder keeps whole 24-frame steps, so a leg that meets its target
    mid-step is padded with released frames. B checkpoints on the recorded end
    state: the target is tested again after the padding, and the leg goes on
    if it no longer holds (here forced: the first re-test fails)."""
    import poke.script.exec as ex
    from poke.script.exec import TICKS_PER_ACTION, reached, run_leg, start_env
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    plan = [Phase("walk", 0, 50, dest=(38, 3, 2)), Phase("walk", 50, 100, dest=(38, 3, 1))]
    target = _target_at(BEDROOM, x=1)
    quiet_pace = Pace(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0)
    env = start_env(BEDROOM)
    try:
        info = {}
        ok, reason, _ = run_leg(BEDROOM, plan, target, quiet_pace, np.random.default_rng(0),
                                budget=1800, graph=_bedroom_graph(), env=env, info=info)
        assert (ok, reason) == (True, "at_target")
        assert info["frames"] % TICKS_PER_ACTION == 0   # success taken at a step boundary
        assert reached(env, target)                      # ... on the state that was recorded
    finally:
        env.close()

    calls = []

    def flaky(env, target, place=True):
        calls.append(env.pyboy.memory[ex._X])
        return len(calls) != 2 and reached(env, target, place)   # the re-test after padding fails once

    import pytest as _pytest
    mp = _pytest.MonkeyPatch()
    mp.setattr(ex, "reached", flaky)
    try:
        info = {}
        ok, reason, _ = run_leg(BEDROOM, plan, target, quiet_pace, np.random.default_rng(0),
                                budget=1800, graph=_bedroom_graph(), info=info)
    finally:
        mp.undo()
    assert (ok, reason) == (True, "at_target")
    assert len(calls) >= 3 and info["padding_lost"] == 1


def test_wait_forgets_blocked_npcs_but_not_ledges():
    """When blocked tiles cut every route the walker waits for NPCs to move and
    forgets them; a ledge tile it stalled on stays blocked (v1 cleared it, and
    Route 1's ledge rows came back tile by tile: 12 stalls on leg 58)."""
    from poke.script.exec import start_env

    g = _bedroom_graph()
    S, L, D = (38, 2, 5), (38, 3, 5), (38, 4, 5)        # a pretend ledge in the room
    g.add_ledges([(S, L, D)])
    env = start_env(BEDROOM)
    try:
        leg = _bare_leg(env, graph=g)
        assert leg.forget_blocked({L, (38, 5, 5), (38, 6, 6)}) == {L}
        assert leg.forget_blocked({(38, 5, 5)}) == set()
    finally:
        env.close()


@pytest.mark.skipif(not (LEGS.exists() and LABELS.exists()), reason="needs the leg table and labels")
def test_pregame_leg_replays_the_human_buttons_verbatim():
    """A pregame leg (before the player first has control: title screen, Oak's
    speech, naming) is the human's own buttons, one per frame from the state as
    saved, then judged on its target (no settled test: a menu may be up)."""
    import h5py

    from poke.script.exec import run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    table = json.loads(LEGS.read_text())["legs"]
    leg, nxt = table[1], table[2]
    with h5py.File(LABELS) as f:
        human = [int(b) for b in f["buttons_repaired"][leg["f0"] + 1:leg["f1"] + 1]]
    plan = [Phase("replay", leg["f0"], leg["f1"], buttons=human)]
    info = {}
    ok, reason, arrays = run_leg(STATES / leg["state"], plan, leg["target"], Pace(),
                                 np.random.default_rng(0), budget=10, graph=_bedroom_graph(),
                                 target_state=STATES / nxt["state"], leg_cls="pregame", info=info)
    assert (ok, reason) == (True, "at_target")
    held = arrays["held_masks"].reshape(-1)
    assert held[:len(human)].tolist() == human and not held[len(human):].any()
    assert info["controllers"]["replay"] == len(human) and info["catch_species"] is None


QUIET_PACE = dict(idle_p=0, peek_p=0, grass_p=0, turn_p=0, epsilon=0)


def test_a_planned_trainer_battle_that_never_starts_fails_the_leg():
    """v1 took legs 23, 131, 135 (Brock), 168 and 220 as successes with no
    battle fought: a battle phase waited 60 frames, and trainer battles start
    157-211 frames after the quiet lull before them. A planned battle now waits
    up to BATTLE_WAIT (600) frames; a trainer battle that never starts fails the
    leg (battle_skipped); a wild one that never comes is skipped silently."""
    from poke.script.exec import BATTLE_WAIT, run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    info = {}
    ok, reason, _ = run_leg(BEDROOM, [Phase("battle", 0, 300, foe="trainer")], _target_at(BEDROOM),
                            Pace(**QUIET_PACE), np.random.default_rng(0), budget=1800,
                            graph=_bedroom_graph(), info=info)
    assert (ok, reason) == (False, "battle_skipped")
    assert BATTLE_WAIT == 600 and BATTLE_WAIT <= info["frames"] < BATTLE_WAIT + 200
    info = {}
    ok, reason, _ = run_leg(BEDROOM, [Phase("battle", 0, 300, foe="wild")], _target_at(BEDROOM),
                            Pace(**QUIET_PACE), np.random.default_rng(0), budget=1800,
                            graph=_bedroom_graph(), info=info)
    assert (ok, reason) == (True, "at_target") and info["battle_skipped"] == 1


def test_catch_is_owed_only_after_a_wild_battle_that_grew_the_party():
    """v1 hunted for every species the target party had and the start lacked,
    gifts and purchases too (leg 159's Magikarp, bought). Now only a wild battle
    in the plan after which the human's party grew owes a catch; when only the
    party count is needed (no owned-count gate crossed) any species will do."""
    from poke.script.battle import CATCH_ANY
    from poke.script.exec import catch_target, start_env
    from poke.script.plan import Phase

    target = _target_at(BEDROOM)
    target["party"] += 1
    walk = Phase("walk", 0, 50, dest=(38, 3, 2))
    env = start_env(BEDROOM)
    try:
        assert catch_target([walk], BEDROOM, BEDROOM, target, env) is None
        assert catch_target([walk, Phase("battle", 50, 900, foe="wild", caught=False)],
                            BEDROOM, BEDROOM, target, env) is None
        assert catch_target([walk, Phase("battle", 50, 900, foe="trainer", caught=True)],
                            BEDROOM, BEDROOM, target, env) is None
        assert catch_target([walk, Phase("battle", 50, 900, foe="wild", caught=True)],
                            BEDROOM, BEDROOM, target, env) == CATCH_ANY
    finally:
        env.close()


def _state_on(maps):
    rows = json.loads((STATES / "states.json").read_text())["rows"]
    for r in rows:
        if r.get("map_ids") in maps:
            return STATES / r["file"]
    return None


def test_the_catch_hunt_walks_cave_floors():
    """Mt Moon has no grass tile: every floor square can start a wild battle
    (TryDoWildEncounter: indoor map, not FOREST, wGrassRate). v1 hunted grass
    only, so cave legs 165 and 170 idled ~95% of their frames."""
    from poke.script.battle import CATCH_ANY
    from poke.script.exec import start_env
    from poke.script.nav import WalkGraph

    state = _state_on({59, 60, 61})                 # Mt Moon 1F, B1F, B2F
    if state is None or not GRAPH.exists():
        pytest.skip("needs a Mt Moon quiet state and the walk graph")
    env = start_env(state)
    try:
        target = _target_at(state)
        target["party"] = 6
        leg = _bare_leg(env, target=target, budget=3000, graph=WalkGraph.load(GRAPH))
        leg.catch = CATCH_ANY
        before = leg.rec.frames
        try:
            leg.hunt()
        except Exception as e:                       # the budget may end it: fine
            assert type(e).__name__ == "_Stop", e
        used = leg.rec.frames - before
        tags = leg.rec.controller_frames()
        assert leg.stats["hunts"] == 1 and used > 300
        assert tags["nav"] + tags["battle"] + tags["text"] > 0.6 * used   # walking and fighting, not idling
    finally:
        env.close()


def test_unplanned_battle_frames_are_not_charged_to_the_budget():
    """v1: 40 of the 55 play budget failures (outside pre-game) were legs whose
    human stretch had no battle, 37 of them spending >= 40% of their frames in
    battles. Frames inside a battle the plan does not have are not charged to
    the budget; the leg still stops at BUDGET_CAP budgets of frames in all."""
    from poke.script.exec import BUDGET_CAP, _Stop, start_env

    env = start_env(BEDROOM)
    try:
        leg = _bare_leg(env, budget=50)
        with pytest.raises(_Stop):
            while True:
                leg.press(0, "idle")
        assert leg.rec.frames == 50                  # nothing free: the budget
        leg = _bare_leg(env, budget=50)
        leg.free_from = leg.rec.frames               # an unplanned battle on since the start
        with pytest.raises(_Stop):
            while True:
                leg.press(0, "battle")
        assert leg.rec.frames == BUDGET_CAP * 50 == 200   # the cap
        leg = _bare_leg(env, budget=50)
        leg.free = 30                                # a finished unplanned battle of 30 frames
        with pytest.raises(_Stop):
            while True:
                leg.press(0, "idle")
        assert leg.rec.frames == 80
    finally:
        env.close()


def test_battles_are_claimed_by_the_plan_or_free():
    """A battle is the plan's when a battle phase of its foe is the current one
    or up to LOOKAHEAD phases on, not yet fought; else it is unplanned and its
    frames are free. Walked into on Route 1's grass."""
    from poke.script.nav import WalkGraph
    from poke.script.exec import start_env
    from poke.script.plan import Phase

    state = _state_on({12})                          # Route 1
    if state is None or not GRAPH.exists():
        pytest.skip("needs a Route 1 quiet state and the walk graph")
    graph = WalkGraph.load(GRAPH)
    for planned in (False, True):
        env = start_env(state)
        try:
            plan = [Phase("battle", 0, 10, foe="wild")] if planned else []
            leg = _bare_leg(env, plan=plan, budget=100_000, graph=graph)
            leg.index = 0
            for _ in range(60):
                leg.encounter_walk()
                if leg.battles:
                    break
            assert leg.battles, "no wild battle in 60 grass walks"
            b = leg.battles[0]
            if planned:
                assert b["phase"] == 0 and leg.fought == {0} and leg.free == 0
            else:
                assert b["phase"] is None and leg.free >= b["frames"] > 0
                assert leg.charged() == leg.rec.frames - leg.free
        finally:
            env.close()


def test_losing_the_first_rival_battle_in_oaks_lab_is_no_blackout():
    """HandlePlayerBlackOut (checked in the ROM: cp OPP_RIVAL1, cp OAKS_LAB, ret z)
    lets the player lose the rival battle in Oak's lab: the game goes on, so a
    fainted party there must not stop the leg as a blackout (leg 23 did, once C1
    made it fight)."""
    from poke.profile import addr
    from poke.script.exec import start_env

    env = start_env(BEDROOM)
    try:
        leg = _bare_leg(env)
        m = env.pyboy.memory
        m[addr("wCurOpponent")], m[addr("wCurMap")] = 0xE1, 0x28        # OPP_RIVAL1, OAKS_LAB
        assert leg.loss_allowed()
        m[addr("wCurMap")] = 0x0C                                       # the rival on Route 22
        assert not leg.loss_allowed()
        m[addr("wCurOpponent")], m[addr("wCurMap")] = 0xE2, 0x28        # another opponent in the lab
        assert not leg.loss_allowed()
    finally:
        env.close()


@pytest.mark.skipif(not (LEGS.exists() and PLANS.exists() and GRAPH.exists() and LABELS.exists()),
                    reason="needs the leg table, plans, walk graph and labels")
def test_leg_23_lost_lab_battle_goes_on():
    from scripts.script_legs import context, play

    table = json.loads(LEGS.read_text())["legs"]
    info = {}
    ok, reason, _ = play(table[23], table[24], 0, context(), info=info)
    assert reason != "blackout" and info["battle_log"] and info["battle_log"][0]["kind"] == 2
