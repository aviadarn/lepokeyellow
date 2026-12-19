"""Leg executor: one leg's plan (poke/script/plan.py) played closed-loop on the
emulator, one held-button mask per frame, every frame recorded (record.py).

`run_leg` loads the leg's start state, then runs the plan's phases in order.
Before each decision the game gets its say (`_Leg.service`):

  battle   wIsInBattle != 0, whatever phase is running: reset_battle, then
           choose_battle_input (the attempt's one Generator, run_p, the species
           to catch while a catch is owed) until the battle is over. No timeout
           but the leg budget. The battle is the plan's (`claim_battle`: the
           first battle phase not yet fought, same foe, from the current phase
           up to LOOKAHEAD on) or unplanned: an unplanned battle's frames are
           not charged to the budget (random encounters are variance), but the
           leg stops at BUDGET_CAP budgets of frames in all.
  window   a menu cursor (tile CURSOR in wTileMap) outside a choice/menu
           phase: the next choice/menu phase of the plan (within LOOKAHEAD
           phases) runs now; else B, at text pace (never A).
  dialog   a message box outside a text/choice phase (an NPC or a trainer
           stopped the player): advanced at text pace, then the phase resumes.
  scripted the game moves the player (D-pad ignored, or a simulated joypad
           script running): nothing is pressed until it hands control back.

Phases:
  walk      `nav.path` to `dest`, tile by tile. A position that does not change
            for STALL frames (standing, not mid-step, joypad live) re-plans:
            the tile in the way joins a blocked set kept for the whole phase
            (a warp or map-edge step first tries the other directions). When
            the blocked set cuts every route the walker waits WAIT frames and
            forgets it (NPCs move), except ledge tiles (the graph's one-way
            ledges, poke/script/nav.py: a stall there is not an NPC). path() None with epsilon > 0 is retried
            with epsilon 0; a start or goal missing from the graph snaps to
            the nearest node of its map. Before planning inside a map with a
            LAST_MAP exit the graph has no edge for, the exit gets an edge to
            (wLastMap, that map's warp dest_warp), read live. A new map
            re-plans. A warp sets wCurMap ~36 frames before it moves the
            coordinates off the old map's warp tile: the walker waits that
            out (WARP_WAIT). A plan walk whose dest is the last warp's
            mid-warp position (the plan cut the walk on that frame: 49 dests
            before badge 2, some of them real tiles elsewhere on the map) is
            done once that warp has happened, during the walk or before it.
            A plan walk gives up after max(WALK_CAP_FACTOR x its human
            frames, WALK_CAP_MIN) frames of its own walking and the next
            phase runs (the post-plan walk is bound by the budget only). A
            walk phase shorter than
            MIN_STEP frames (no step is that fast: on the plans before badge
            2, all 1-frame coordinate jumps after wJoyIgnore, i.e. warp
            arrivals and scripted placements) whose dest is more than a tile
            away is the game's move, not walked: the run settles instead.
  interact  face `facing` (a tap of that direction: blocked tiles only turn
            the player) and press A.
  text      wait (<= TEXT_WAIT) for a message box, then A, or B with
            b_for_text_p, held TEXT_HOLD frames with pace.text_gap released
            frames between, until the box closes or a cursor window opens.
            A box that never comes while the game is settled gets one
            `poke_around` (the plan often lacks the human's interact: the
            labels' A lands on the box's first frame, after plan.py's
            INTERACT_LAG look-back): A facing each adjacent NPC sprite, as
            faced, then facing each side the walk graph has no edge to.
  choice,   the human's exact buttons (see `masked_slice`), aligned on the
  menu      window. A slice whose first press is START while the game is
            settled opens its own menu: replayed from its first frame at once.
            Else the phase waits for a cursor window in this run (advancing
            text, fighting battles, <= OPEN_WAIT frames of nothing), then
            replays the slice from `w`, the human's own window-open offset
            (`human_windows`; 0 when unknown): the human's presses before
            their window opened were text presses this run has made its own
            way. A slice with no window in the human run (stray D-pad presses
            in plain text) is advanced as text. Never A through a prompt.
            After the slice, up to REPLAY_TAIL released frames for its window
            to close (the last press acts a frame or two late).
  battle    done if its battle came already; else waits (<= BATTLE_WAIT idle
            frames, serving text and windows; one poke_around for a trainer)
            for it. A planned trainer battle that never starts fails the leg
            (battle_skipped: the beaten flag is set only by the next leg's
            post-battle script, so the target alone would pass it); a wild one
            is skipped. A wild battle owed for a catch (`catch_target`) is
            hunted for at once: encounter square to encounter square
            (grass, cave floors, water while surfing) on the map.
  idle      not replayed: while the game has control, nothing is pressed;
            otherwise skipped.
Between phases, when the game is settled: an idle (idle_p, idle_frames), a
menu peek (peek_p: START, a pause, B), a turn toward a blocked side (turn_p)
and, before a walk, a detour onto a grass tile in view (grass_p).

Success (`reached`): exact map and tile (neither for a `cutscene` leg, whose
target place is a lull inside a scripted sequence the run cannot come back
to: the script carries it on, e.g. from Pallet into Oak's lab), settled
(quiet and no cursor window), event flags a superset of the target's, key items a superset, the Pokedex owned
count at every OWNED_GATES threshold the target has passed, party count at
least the target's. Every phase of the plan runs first: the target misses
heals, shopping and talk that sets no flag, and stopping early would drop
exactly that. Only then is success checked: after the last phase, then on
arriving on the target tile and once a step while on it, as the run walks
to the target tile and keeps serving battles and text (and, in a leg that
must catch, hunting) until the budget runs out. A success found mid-step is
padded with released frames to the end of its 24-frame step and tested again
there (the recorded end state must meet the target: B checkpoints on it); if
it no longer holds, the leg goes on. A plan with no phases is
checked before the first frame. Reasons: REASONS; `no_catch` is a budget
miss with a catch still owed after the plan ran and a hunt was made (the
species not met: luck, kept apart from the toolkit's failures);
`battle_skipped` a planned trainer battle that never started; `diverged` a
pregame leg's verbatim replay that missed its target.
"""

from __future__ import annotations

import random
import re
import time
import weakref
from collections import Counter
from pathlib import Path

import numpy as np

from poke.games import PARTY_MON_BYTES
from poke.profile import HAS_PIKACHU, PROFILE, ROM, addr
from poke.ram import dialog_open, facing
from poke.script.battle import CATCH_ANY, choose_battle_input, reset_battle
from poke.script.legs import target_of
from poke.script.maptiles import encounter_square
from poke.script.nav import LAST_MAP
from poke.script.nav import path as find_path
from poke.script.quiet import quiet
from poke.dreamer import TICKS_PER_ACTION
from poke.script.record import Recorder
from poke.synth import BIT, BUTTONS

REASONS = ("at_target", "budget", "no_catch", "blackout", "no_path", "diverged", "battle_skipped")
#: _Leg.stats counters copied into run_leg's info
STAT_KEYS = ("stalls", "replans", "battles", "unplanned_text", "unplanned_windows",
             "early_choices", "late_choices", "choice_as_text", "choice_no_window",
             "text_skipped", "battle_skipped", "walks_failed", "walk_timeouts", "no_path",
             "live_exits", "game_moves", "poke_around", "hunts", "idles", "peeks", "turns",
             "grass", "padding_lost", "unplanned_battles", "encounter_walks")
UP, DOWN, LEFT, RIGHT = BIT["up"], BIT["down"], BIT["left"], BIT["right"]
A, B, START = BIT["a"], BIT["b"], BIT["start"]
DELTA = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}
FACING_DIR = {0: DOWN, 4: UP, 8: LEFT, 12: RIGHT}        # poke.ram.facing values

STALL = 32           # frames standing still (not mid-step, joypad live) before a re-plan
WAIT = 32            # frames the walker waits when its blocked tiles cut every route
TEXT_WAIT = 30       # frames a text phase waits for its message box
OPEN_WAIT = 90       # frames of nothing a choice/menu phase waits for its window
BATTLE_WAIT = 600    # idle frames a battle phase waits for its battle (trainers: 157-211 seen)
#: Frames inside battles the plan does not have (random encounters, a trainer the
#: human avoided) are not charged to the leg budget, up to this many budgets in all
BUDGET_CAP = 4
HUNT_NEAR = 12       # a hunt walks to an encounter square this many tiles away at most first
LOOKAHEAD = 3        # phases an unplanned window may look ahead for its choice
POKE_WAIT = 20       # frames after each A of `poke_around` for a box to open
REPLAY_TAIL = 30     # released frames a replay's last press gets to close its window
WARP_WAIT = 60       # frames to wait for a warp's new coordinates (~36 measured)
MIN_STEP = 8         # frames of the fastest step (bike); a shorter "walk" is the game's move
#: A plan walk phase gives up after max(WALK_CAP_FACTOR x the human's frames for it,
#: WALK_CAP_MIN) frames of its own walking (battles and text it serves on the way
#: not counted): 4x is past the leg budget's 3x margin, and 600 frames lets the
#: stall / wait cycle (STALL + WAIT = 64 frames) try ~9 times for an NPC to move.
WALK_CAP_FACTOR, WALK_CAP_MIN = 4, 600
HOLD = 3             # frames a deliberate tap is held (a 1-frame press is not always seen)
TEXT_HOLD = 2
RUN_P = 0.3
#: Oak's aides check the Pokedex owned count: HM05 Flash (Route 2 gate), ITEMFINDER
#: (Route 11 gate), AMULET COIN (Route 16 gate), EXP. ALL (Route 15 gate).
OWNED_GATES = (10, 30, 40, 50)
CURSOR = 0xED        # the menu cursor tile; on screen only while a menu is live
NO_GRASS = 0xFF      # wGrassTile of a tileset without grass
DPAD_IGNORED = 0xF0  # wJoyIgnore bits of the four directions (game joypad order)
SCREEN_ROWS, SCREEN_COLS = 18, 20

_MAP, _Y, _X = addr("wCurMap"), addr("wYCoord"), addr("wXCoord")
_WALK, _JOY_IGNORE = addr("wWalkCounter"), addr("wJoyIgnore")
_SIMULATED = addr("wSimulatedJoypadStatesIndex")
_BATTLE, _TILES, _ENEMY = addr("wIsInBattle"), addr("wTileMap"), addr("wEnemyMonSpecies")
_LAST_MAP, _GRASS = addr("wLastMap"), addr("wGrassTile")
_OPPONENT = addr("wCurOpponent")
#: HandlePlayerBlackOut: the rival's first battle (OPP_RIVAL1) in OAKS_LAB may be lost
OPP_RIVAL1, OAKS_LAB = 0xE1, 0x28
_GRASS_RATE, _WATER_RATE, _SURF = addr("wGrassRate"), addr("wWaterRate"), addr("wWalkBikeSurfState")
SURFING = 2          # wWalkBikeSurfState
_PARTY_COUNT, _PARTY_SPECIES, _PARTY_HP = (addr("wPartyCount"), addr("wPartySpecies"),
                                           addr("wPartyMon1HP"))
_SPRITES1, _SPRITES2 = addr("wSpriteStateData1"), addr("wSpriteStateData2")
# pret sprite_state_data structs: 16 sprites of 16 bytes; slot 0 is the player and,
# in Yellow, slot 15 the following Pikachu. Map coordinates are stored + 4.
SPRITES, SPRITE_BYTES, PIKACHU_SLOT = 16, 16, 15
PICTURE_ID, IMAGE_INDEX, MAP_Y, MAP_X, MAP_COORD_BIAS = 0x0, 0x2, 0x4, 0x5, 4
OFFSCREEN = 0xFF


class _Stop(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


# ---- emulator --------------------------------------------------------------

def start_env(state_path, env=None):
    """A PokeEnv (CGB, blank SRAM) at `state_path`: the state loaded, every
    button the state held let go, one frame ticked with nothing held (so the
    screen is drawn; not recorded). `env.memory` is the PyBoy memory, which
    poke.script.battle reads."""
    from poke.env import PokeEnv

    if env is None:
        env = PokeEnv(ROM, str(state_path), color=True)
    env.init_state = str(state_path)
    with open(state_path, "rb") as f:
        env.pyboy.load_state(f)
    for name in BUTTONS:
        env.pyboy.button_release(name)
    env.pyboy.tick(1, True)
    env.memory = env.pyboy.memory
    return env


def window_open(env) -> bool:
    """A menu cursor on screen: YES/NO, lists, the START menu, naming keyboards."""
    return CURSOR in env.pyboy.memory[_TILES:_TILES + SCREEN_ROWS * SCREEN_COLS]


def party_species(env) -> list[int]:
    n = min(int(env.pyboy.memory[_PARTY_COUNT]), 6)
    return [int(env.pyboy.memory[_PARTY_SPECIES + k]) for k in range(n)]


def new_species(start_state, target_state, env=None) -> int | None:
    """The first species of the target state's party that the start state's
    party lacks (what the leg should catch), else None. Leaves `env` at the
    start state."""
    env = start_env(target_state, env)
    want = party_species(env)
    have = set(party_species(start_env(start_state, env)))
    return next((s for s in want if s not in have), None)


def catch_target(plan, start_state, target_state, target: dict, env=None) -> int | None:
    """What the leg's battles try to catch, or None. A catch is owed only when
    the plan has a wild battle after which the human's party grew (plan.py
    `caught`): not for gifts or purchases (v1 leg 159's Magikarp). The species
    is the one the target party has and the start lacks (`new_species`) when
    the target crosses an owned-count gate the start has not (OWNED_GATES: a
    new species is needed); else, or if there is none, CATCH_ANY: only the
    party count is needed. Leaves `env` at the start state."""
    if not any(p.kind == "battle" and p.foe == "wild" and p.caught for p in plan):
        return None
    species = new_species(start_state, target_state, env)
    owned = target_of(env)["owned"] if env is not None else 0
    gate = any(owned < g <= target["owned"] for g in OWNED_GATES)
    return species if (gate and species is not None) else CATCH_ANY


def reached(env, target: dict, place: bool = True, settled: bool = True) -> bool:
    """The success test (module docstring); place False (a cutscene leg): no map
    or tile, the story alone (flags, key items, owned gates, party); settled
    False (a pregame leg): no quiet / no-window test (a menu may be up)."""
    m = env.pyboy.memory
    if place and (m[_MAP], m[_Y], m[_X]) != (target["map"], target["y"], target["x"]):
        return False
    if settled and (not quiet(env) or window_open(env)):
        return False
    live = target_of(env)
    want = bytes.fromhex(target["event_flags"])
    have = bytes.fromhex(live["event_flags"])
    if any(w & ~h for w, h in zip(want, have)):
        return False
    if not set(target["key_items"]) <= set(live["key_items"]):
        return False
    if any(live["owned"] < g for g in OWNED_GATES if target["owned"] >= g):
        return False
    return live["party"] >= target["party"]


def npc_sides(env, here) -> tuple[list[int], list[int]]:
    """(directions to on-screen NPC sprites next to the player, directions to
    those two tiles off in a straight line: across a counter, or a step away)."""
    m = env.pyboy.memory
    near, far = [], []
    for k in range(1, SPRITES):
        if HAS_PIKACHU and k == PIKACHU_SLOT:
            continue
        one, two = _SPRITES1 + k * SPRITE_BYTES, _SPRITES2 + k * SPRITE_BYTES
        if m[one + PICTURE_ID] == 0 or m[one + IMAGE_INDEX] == OFFSCREEN:
            continue
        dy = m[two + MAP_Y] - MAP_COORD_BIAS - here[1]
        dx = m[two + MAP_X] - MAP_COORD_BIAS - here[2]
        for d, (ey, ex) in DELTA.items():
            if (dy, dx) == (ey, ex):
                near.append(d)
            elif (dy, dx) == (2 * ey, 2 * ex):
                far.append(d)
    return near, far


def masked_slice(buttons, w: int = 0, keep: int = 0) -> list[int]:
    """buttons[w:], with every button already down on frame w (except `keep`)
    held back until the human lets go of it. A held button is no new press to
    the game, which acts on edges; pressed from released here it would be one
    (a held A becoming a fresh A on a YES/NO picks the default)."""
    out = [int(b) for b in list(buttons)[w:]]
    carry = (out[0] & ~keep) if out else 0
    for i, b in enumerate(out):
        carry &= b
        if not carry:
            break
        out[i] = b & ~carry
    return out


def _human_replay(state_path, buttons, f0: int, end: int, env=None, writes=None) -> dict[int, tuple]:
    """{video frame v: (window_open, wIsInBattle, wPartyCount)} for f0 <= v < end,
    from the human's buttons (`buttons[v]` = mask of video frame v) replayed
    from the state saved after frame f0, as `human_windows` describes."""
    from poke.synth import Pad

    pokes: dict[int, list] = {}
    if writes is not None:
        rows = np.asarray(writes, np.int64).reshape(-1, 3)
        for v, address, value in rows[(rows[:, 0] > f0) & (rows[:, 0] < end)].tolist():
            if address >= 0:
                pokes.setdefault(v, []).append((address, value))
    own = env is None
    env = start_env(state_path, env)
    m = env.pyboy.memory

    def look():
        return window_open(env), int(m[_BATTLE]), int(m[_PARTY_COUNT])
    try:
        with open(state_path, "rb") as f:             # no released frame: the human's own
            env.pyboy.load_state(f)
        pad = Pad(env.pyboy)
        pad.held = (1 << len(BUTTONS)) - 1
        pad.set(0)
        pad.set(int(buttons[f0]))                     # what the human held as the state was saved
        seen = {f0: look()}
        for v in range(f0 + 1, end):
            pad.set(int(buttons[v]))
            for address, value in pokes.get(v, ()):
                env.pyboy.memory[address] = value
            env.pyboy.tick(1, False)
            seen[v] = look()
    finally:
        if own:
            env.close()
    return seen


def human_windows(state_path, plan, buttons, env=None, writes=None) -> dict[int, int | None]:
    """{choice/menu phase f0: offset in its slice of the first frame the human
    pressed with a cursor window up, or None when none showed}. From the human's
    buttons (`buttons[v]` = mask of video frame v) replayed from the leg's start
    state, which was saved after frame plan[0].f0; the window test is
    `window_open`, the one the executor uses. Cheap (one replay of the leg):
    compute it once per leg.

    writes: labels' `state_writes` rows (video frame, address, value). A row
    of frame v is written just before the tick that draws v, as
    scripts/sync_opening.py's Replayer does; its DRAW (-2) and SHIFT (-1)
    rows are skipped (play legs 0-224 have none: a SHIFT makes a leg `cut`).
    Measured on the 200 play legs before badge 2: 162 replays end on the
    target tile without the writes, 165 with them; the other 35 do not come
    from writes (likely the Replayer's video-offset tracking, which needs the
    video)."""
    slices = [p for p in plan if p.kind in ("choice", "menu")]
    if not slices:
        return {}
    seen = _human_replay(state_path, buttons, plan[0].f0, max(p.f1 for p in slices), env, writes)
    out = {}
    for p in slices:                    # frame v is pressed on the screen tick v - 1 left
        hits = [i for i in range(p.f1 - p.f0)
                if seen.get(p.f0 + i - 1, seen.get(p.f0 + i, (False,)))[0]]
        out[p.f0] = hits[0] if hits else None
    return out


def human_battles(state_path, plan, buttons, env=None, writes=None,
                  party=None) -> dict[int, dict]:
    """{battle phase f0: {"foe": "wild" | "trainer" | None, "caught": bool}}.
    foe: wIsInBattle over the phase's frames in the human replay
    (`_human_replay`; 2 trainer, else 1 wild; None if the replay shows no
    battle there). caught: the human's party grew across the phase -- from
    `party` (the human's per-video-frame party counts, the probes) when given,
    else from the replay."""
    battles = [p for p in plan if p.kind == "battle"]
    if not battles:
        return {}
    end = max(p.f1 for p in battles) + 1
    seen = _human_replay(state_path, buttons, plan[0].f0, end, env, writes)
    out = {}
    for p in battles:
        kinds = {seen[v][1] for v in range(p.f0, p.f1) if v in seen}
        foe = "trainer" if 2 in kinds else "wild" if 1 in kinds else None
        if party is not None:
            grew = int(party[p.f1]) > int(party[p.f0])
        else:
            grew = seen[p.f1][2] > seen[p.f0][2]
        out[p.f0] = {"foe": foe, "caught": bool(grew)}
    return out


def leg_budget(human_frames: int) -> int:
    return max(3 * int(human_frames), 1800)


# ---- the map tables and the walk graph -----------------------------------------

_MAPS: dict | None = None
_BY_MAP: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _maps() -> dict:
    global _MAPS
    if _MAPS is None:
        from poke.warp import read_maps

        _MAPS = read_maps(Path(ROM).read_bytes(), PROFILE.symbols)
    return _MAPS


def _is_warp_tile(map_id: int, y: int, x: int) -> bool:
    info = _maps().get(map_id)
    return info is not None and any((w.y, w.x) == (y, x) for w in info.warps)


def _nodes_of(graph, map_id: int) -> np.ndarray:
    table = _BY_MAP.get(graph)
    if table is None:
        table = {}
        for m, y, x in graph.adj:
            table.setdefault(m, []).append((y, x))
        table = {m: np.array(v, np.int32) for m, v in table.items()}
        _BY_MAP[graph] = table
    return table.get(map_id, np.zeros((0, 2), np.int32))


def _nearest(graph, node):
    yx = _nodes_of(graph, node[0])
    if not len(yx):
        return None
    k = int(np.argmin(np.abs(yx[:, 0] - node[1]) + np.abs(yx[:, 1] - node[2])))
    return (node[0], int(yx[k, 0]), int(yx[k, 1]))


class _Union:
    """A read-only adjacency: the graph's sets plus a few extra edges."""

    def __init__(self, base, extra):
        self.base, self.extra = base, extra

    def __contains__(self, n):
        return n in self.base or n in self.extra

    def __getitem__(self, n):
        more = self.extra.get(n)
        have = self.base.get(n, frozenset())
        return (set(have) | more) if more else have

    def get(self, n, default=None):
        return self[n] if n in self else default


class _Overlay:
    """The walk graph with live LAST_MAP exit edges, for nav.path."""

    def __init__(self, graph, extra: dict):
        self.graph = graph
        self.adj = _Union(graph.adj, extra)
        rev: dict = {}
        for a, bs in extra.items():
            for b in bs:
                rev.setdefault(b, set()).add(a)
        self._rev = _Union(graph.reverse(), rev)

    def reverse(self):
        return self._rev


# ---- the executor ------------------------------------------------------------

class _Leg:
    def __init__(self, env, rec: Recorder, plan, target, pace, rng, budget, graph, windows,
                 catch, run_p, stop_on_blackout, place=True):
        self.env, self.rec, self.plan, self.target = env, rec, list(plan), target
        self.pace, self.rng, self.budget, self.graph = pace, rng, int(budget), graph
        self.windows, self.catch, self.run_p = windows, catch, run_p
        self.stop_on_blackout = stop_on_blackout
        self.mem = env.pyboy.memory
        self.goal = (target["map"], target["y"], target["x"])
        self.place = place
        self.path_rng = random.Random(int(rng.integers(1 << 62)))
        self.stats: Counter = Counter()
        self.replays: list[dict] = []
        self.battles: list[dict] = []
        self.consumed: set[int] = set()
        self.fought: set[int] = set()                     # battle phases whose battle came
        self.free = 0                                     # frames of finished unplanned battles
        self.free_from: int | None = None                 # start of the unplanned battle on now
        self.owed: list[int] = []                         # choice phases whose window never came
        self.index = -1
        self.last_dir = 0
        self.armed = False                                # success is checked once the plan is done
        self.phases_done = 0
        self.prev_pos = None
        self.last_mid = None                              # the last warp's mid-warp position
        self.ledge_tiles = set(getattr(graph, "ledge_tiles", ()))

    # -- frames and reads
    def charged(self) -> int:
        """Frames charged to the budget: all but those inside unplanned battles."""
        now = self.rec.frames - self.free_from if self.free_from is not None else 0
        return self.rec.frames - self.free - now

    def press(self, mask: int, tag: str) -> None:
        if self.charged() >= self.budget or self.rec.frames >= BUDGET_CAP * self.budget:
            raise _Stop("budget")
        self.rec.press(mask, tag)
        m = self.mem
        pos = (m[_MAP], m[_Y], m[_X])
        prev = self.prev_pos
        if prev is not None and pos[0] != prev[0] and _is_warp_tile(prev[0], pos[1], pos[2]):
            self.last_mid = pos                           # the new map's id over the old map's warp tile
        self.prev_pos = pos
        # reached() reads the whole target (flags, bag, dex): on the tile (anywhere,
        # for a cutscene leg), test it on arrival and then once a step
        if (self.armed and self.on_target(pos)
                and (pos != prev or self.rec.frames % TICKS_PER_ACTION == 0)
                and reached(self.env, self.target, self.place)):
            self.succeed()

    def succeed(self) -> None:
        """The target is met: released frames to the end of the step (the
        recorder keeps whole steps), then the target is tested again, so the
        recorded end state meets it (B checkpoints on it). If it no longer
        does (a trainer saw the player, an NPC spoke), the leg goes on."""
        while self.rec.frames % TICKS_PER_ACTION:
            self.rec.press(0, "idle")
        m = self.mem
        self.prev_pos = (m[_MAP], m[_Y], m[_X])
        if reached(self.env, self.target, self.place):
            raise _Stop("at_target")
        self.stats["padding_lost"] += 1

    def on_target(self, pos) -> bool:
        return pos == self.goal or not self.place

    def owes_catch(self) -> bool:
        return self.catch is not None and self.mem[_PARTY_COUNT] < self.target["party"]

    def claim_battle(self, kind: int) -> int | None:
        """The plan's battle phase this battle is: the first not yet fought, of
        the same foe (wild 1, trainer 2; unknown matches any), from the current
        phase up to LOOKAHEAD phases on (a trainer often starts it during the
        text before its phase). None: a battle the plan does not have."""
        foe = {1: "wild", 2: "trainer"}.get(kind)
        lo = max(self.index, 0)
        for k in range(lo, min(lo + LOOKAHEAD + 1, len(self.plan))):
            ph = self.plan[k]
            if ph.kind == "battle" and k not in self.fought and getattr(ph, "foe", None) in (None, foe):
                self.fought.add(k)
                return k
        return None

    def hold(self, mask: int, frames: int, tag: str) -> None:
        for _ in range(frames):
            self.press(mask, tag)

    def here(self):
        m = self.mem
        return (int(m[_MAP]), int(m[_Y]), int(m[_X]))

    def window(self) -> bool:
        return window_open(self.env)

    def dialog(self) -> bool:
        return dialog_open(self.env)

    def scripted(self) -> bool:
        """The game moves the player: the D-pad ignored or a joypad script on."""
        return ((self.mem[_JOY_IGNORE] & DPAD_IGNORED) == DPAD_IGNORED
                or self.mem[_SIMULATED] != 0)

    def settled(self) -> bool:
        return quiet(self.env) and not self.window()

    def loss_allowed(self) -> bool:
        """The game goes on after losing this battle: the rival's first, in Oak's
        lab (HandlePlayerBlackOut returns before the blackout there)."""
        return self.mem[_OPPONENT] == OPP_RIVAL1 and self.mem[_MAP] == OAKS_LAB

    def fainted(self) -> bool:
        n = min(int(self.mem[_PARTY_COUNT]), 6)
        hp = [self.mem[_PARTY_HP + k * PARTY_MON_BYTES] | self.mem[_PARTY_HP + k * PARTY_MON_BYTES + 1]
              for k in range(n)]
        return n > 0 and not any(hp)

    # -- what the game forces
    def service(self) -> bool:
        if self.mem[_BATTLE]:
            self.battle()
        elif self.window():
            self.unplanned_window()
        elif self.dialog():
            self.stats["unplanned_text"] += 1
            self.text_step()
        elif self.scripted():
            self.press(0, "idle")
        else:
            return False
        return True

    def settle(self) -> None:
        while self.service():
            pass

    def battle(self) -> None:
        kind = int(self.mem[_BATTLE])
        phase = self.claim_battle(kind)
        self.stats["battles"] += 1
        self.stats["unplanned_battles"] += phase is None
        start = self.rec.frames
        self.battles.append({"kind": kind, "species": int(self.mem[_ENEMY]), "start": start,
                             "phase": phase})
        if phase is None:
            self.free_from = start                        # not charged to the budget
        reset_battle(self.env)
        try:
            while self.mem[_BATTLE]:
                catch = self.catch if self.owes_catch() else None
                for mask in choose_battle_input(self.env, self.rng, catch, self.run_p):
                    self.press(mask, "battle")
                if (self.stop_on_blackout and self.mem[_BATTLE] and self.fainted()
                        and not self.loss_allowed()):          # the battle's end clears wCurOpponent
                    raise _Stop("blackout")
        finally:
            if phase is None:
                self.free += self.rec.frames - start
                self.free_from = None
        self.battles[-1].update(frames=self.rec.frames - start, party=int(self.mem[_PARTY_COUNT]))

    def text_step(self, tag: str = "text") -> None:
        button = B if self.rng.random() < self.pace.b_for_text_p else A
        self.hold(button, TEXT_HOLD, tag)
        lo, hi = self.pace.text_gap
        self.hold(0, int(self.rng.integers(lo, hi + 1)), tag)

    def unplanned_window(self) -> None:
        """A window no choice phase is waiting for: the oldest owed choice (one
        whose window did not come in its phase, at most LOOKAHEAD phases ago),
        else the next choice within LOOKAHEAD phases, gets it; else B."""
        self.owed = [k for k in self.owed if self.index - k <= LOOKAHEAD]
        if self.owed:
            k = self.owed.pop(0)
            self.stats["late_choices"] += 1
            self.choice(self.plan[k], window_now=True)
            return
        for k in range(self.index + 1, min(self.index + 1 + LOOKAHEAD, len(self.plan))):
            ph = self.plan[k]
            if k in self.consumed or ph.kind not in ("choice", "menu"):
                continue
            if self.windows is not None and self.windows.get(ph.f0, 0) is None:
                continue
            self.consumed.add(k)
            self.stats["early_choices"] += 1
            self.choice(ph, window_now=True)
            return
        self.stats["unplanned_windows"] += 1
        self.hold(B, TEXT_HOLD, "menu")
        lo, hi = self.pace.text_gap
        self.hold(0, int(self.rng.integers(lo, hi + 1)), "menu")

    # -- phases
    def run_phase(self, ph) -> None:
        getattr(self, "phase_" + ph.kind)(ph)

    def phase_walk(self, ph) -> None:
        dest, here = tuple(int(v) for v in ph.dest), self.here()
        try:
            if ph.f1 - ph.f0 < MIN_STEP and (dest[0] != here[0]
                                             or abs(dest[1] - here[1]) + abs(dest[2] - here[2]) > 1):
                self.stats["game_moves"] += 1            # a warp's arrival or a script's placement
                self.settle()
                return
            cap = max(WALK_CAP_FACTOR * (ph.f1 - ph.f0), WALK_CAP_MIN)
            if not self.walk(dest, cap=cap, mid_ok=True):
                self.stats["walks_failed"] += 1
        finally:
            self.last_mid = None                          # a mid-warp dest belongs to this phase only

    def phase_interact(self, ph) -> None:
        self.settle()
        want = FACING_DIR.get(ph.facing)
        if want is not None and facing(self.env) != ph.facing:
            self.hold(want, HOLD, "nav")
            while self.mem[_WALK]:                       # the tile was free: it stepped
                self.press(0, "nav")
        self.hold(A, HOLD, "nav")
        self.hold(0, HOLD, "nav")

    def phase_text(self, ph) -> None:
        seen, waited, poked = False, 0, False
        while True:
            if self.mem[_BATTLE]:
                self.battle()
            elif self.window():
                return                                   # a prompt: a choice phase's, or unplanned
            elif self.dialog():
                seen = True
                self.text_step()
            elif seen:
                return
            elif self.scripted():
                self.press(0, "idle")
            elif waited >= TEXT_WAIT and not poked and self.settled():
                poked = True
                self.poke_around()
            elif waited >= TEXT_WAIT:
                self.stats["text_skipped"] += 1
                return
            else:
                self.press(0, "text")
                waited += 1

    def poke_around(self) -> bool:
        """Open the box the human opened with an A the plan has no interact for
        (the labels' A often lands on the box's first frame, after plan.py's
        INTERACT_LAG look-back): A facing each NPC next to the player (or across
        a counter), then as the player faces, then facing each side the walk
        graph has no edge to (a sign, a PC). Stops at a box, a window or a
        battle (True), or if a turn stepped instead."""
        self.stats["poke_around"] += 1
        here = self.here()
        nbrs = self.graph.adj.get(here, ())
        sides = [d for d, (dy, dx) in DELTA.items()
                 if (here[0], here[1] + dy, here[2] + dx) not in nbrs]
        near, far = npc_sides(self.env, here)
        order: list[tuple[int, bool]] = []                # (direction, step first)
        for d, step in ([(d, False) for d in near] + [(0, False)]
                        + [(d, (here[0], here[1] + DELTA[d][0], here[2] + DELTA[d][1]) in nbrs)
                           for d in far]
                        + [(sides[k], False) for k in self.rng.permutation(len(sides))]):
            if all(d != o for o, _ in order):
                order.append((d, step))
        for d, step in order:
            if d:
                self.hold(d, HOLD, "nav")                 # a turn, or (step) the first of a step
                while self.mem[_WALK]:
                    self.press(0, "nav")
                if self.here() != here and not step:
                    return False
            if self.talk():
                return True
            if self.here() != here:
                return False
        return False

    def talk(self) -> bool:
        """A, then up to POKE_WAIT frames for a box, a window or a battle."""
        self.hold(A, HOLD, "nav")
        for _ in range(POKE_WAIT):
            if self.dialog() or self.window() or self.mem[_BATTLE]:
                return True
            self.press(0, "nav")
        return False

    def phase_choice(self, ph) -> None:
        self.choice(ph)

    phase_menu = phase_choice

    def choice(self, ph, window_now: bool = False) -> None:
        buttons = list(ph.buttons or [])
        if not buttons:
            return
        first = next((b for b in buttons if b), 0)
        if first & START and self.settled():             # the human opens their own menu
            self.replay(ph, masked_slice(buttons, 0, keep=START), 0)
            return
        w = 0 if self.windows is None else self.windows.get(ph.f0, 0)
        if w is None:                                    # no window in the human run: plain text
            self.stats["choice_as_text"] += 1
            self.phase_text(ph)
            return
        if not window_now and self.owed and self.window():
            self.unplanned_window()                      # an older choice's window came first
        seen, waited, poked = False, 0, False
        while not self.window():
            if self.mem[_BATTLE]:
                self.battle()
            elif self.dialog():
                seen = True
                self.text_step()
            elif seen:
                self.stats["choice_no_window"] += 1
                self.owed.append(self.index)
                return
            elif self.scripted():
                self.press(0, "idle")
            elif waited >= TEXT_WAIT and not poked and self.settled():
                poked = True
                self.poke_around()
            elif waited >= OPEN_WAIT:
                self.stats["choice_no_window"] += 1
                self.owed.append(self.index)
                return
            else:
                self.press(0, "replay")
                waited += 1
        if w >= len(buttons):
            return
        self.replay(ph, masked_slice(buttons, w), w)

    def replay(self, ph, frames: list[int], w: int) -> None:
        """The slice, then up to REPLAY_TAIL released frames while its window
        is still up: the human's last press may act a frame or two after the
        slice ends, and a window still open then is not this phase's."""
        self.replays.append({"f0": ph.f0, "w": w, "start": self.rec.frames, "frames": len(frames)})
        for mask in frames:
            self.press(mask, "replay")
        for _ in range(REPLAY_TAIL):
            if not self.window():
                break
            self.press(0, "replay")

    def phase_battle(self, ph) -> None:
        """The plan's battle: it may already have come (`claim_battle`), else it
        is waited for, up to BATTLE_WAIT idle frames (text, windows and the
        game's scripted moves served meanwhile; one `poke_around` for a trainer
        the player must talk to). A wild battle owed for a catch is hunted for
        at once. A trainer battle that never starts fails the leg
        (battle_skipped); a wild one that never comes is skipped."""
        k = self.index
        if k in self.fought:
            return
        foe = getattr(ph, "foe", None)
        if foe == "wild" and self.owes_catch():
            self.hunt()
            return
        waited, poked = 0, False
        while k not in self.fought:
            if self.mem[_BATTLE]:
                self.battle()
                continue
            if self.window():
                self.unplanned_window()
            elif self.dialog():
                self.text_step()
            elif self.scripted():
                self.press(0, "idle")
            elif foe == "trainer" and waited >= TEXT_WAIT and not poked and self.settled():
                poked = True
                self.poke_around()
            elif waited >= BATTLE_WAIT:
                self.stats["battle_skipped"] += 1
                if foe == "trainer":
                    raise _Stop("battle_skipped")
                return
            else:
                self.press(0, "idle")
                waited += 1

    def hunt(self) -> None:
        """The human's catch: walk from encounter square to encounter square
        (`encounter_walk`) until the party has grown to the target's (battles
        are fought by `service`, which throws balls at the species to catch).
        Three misses in a row end it: a walk that fails, or one that plays no
        frame (no zero-frame spin)."""
        self.stats["hunts"] += 1
        misses = 0
        while self.owes_catch() and misses < 3:
            if self.service():
                continue
            before = self.rec.frames
            ok = self.encounter_walk()
            misses = 0 if ok and self.rec.frames > before else misses + 1

    def encounter_walk(self) -> bool:
        """Walk to a random square of this map where a step can start a wild
        battle (poke/script/maptiles.encounter_square: grass, water while
        surfing, a cave floor), one the walk graph knows, preferring those within
        HUNT_NEAR tiles; False if there is none or the walk gave up."""
        here = self.here()
        m = self.mem
        rates = (int(m[_GRASS_RATE]), int(m[_WATER_RATE]), int(m[_SURF]) == SURFING)
        if not (rates[0] or rates[1]):
            return False
        nodes = _nodes_of(self.graph, here[0])
        if not len(nodes):
            return False
        dist = np.abs(nodes[:, 0] - here[1]) + np.abs(nodes[:, 1] - here[2])
        spots = []
        for near in (True, False):
            for (y, x), d in zip(nodes.tolist(), dist.tolist()):
                if d and (d <= HUNT_NEAR) == near and encounter_square(here[0], y, x, *rates):
                    spots.append((here[0], y, x))
            if spots:
                break
        if not spots:
            return False
        self.stats["encounter_walks"] += 1
        return self.walk(spots[int(self.rng.integers(len(spots)))], give_up=2)

    def phase_idle(self, ph) -> None:
        self.settle()

    # -- variation between phases
    def vary(self, ph) -> None:
        p, r = self.pace, self.rng
        rolls = r.random(4)                              # always four draws: seeds stay aligned
        if not self.settled() or self.here() == (0, 0, 0):
            return
        if rolls[0] < p.idle_p:
            self.stats["idles"] += 1
            lo, hi = p.idle_frames
            self.hold(0, int(r.integers(lo, hi + 1)), "idle")
        if rolls[1] < p.peek_p:
            self.peek()
        if rolls[2] < p.turn_p:
            self.turn()
        if ph.kind == "walk" and rolls[3] < p.grass_p:
            self.grass()

    def peek(self) -> None:
        self.stats["peeks"] += 1
        self.hold(START, HOLD, "menu")
        for _ in range(30):
            if self.window():
                break
            self.press(0, "menu")
        self.hold(0, int(self.rng.integers(8, 31)), "menu")
        for _ in range(3):
            if not self.window():
                break
            self.hold(B, HOLD, "menu")
            self.hold(0, 12, "menu")

    def turn(self) -> None:
        here = self.here()
        nbrs = self.graph.adj.get(here, ())
        sides = [d for d, (dy, dx) in DELTA.items() if (here[0], here[1] + dy, here[2] + dx) not in nbrs]
        if not sides:
            return
        self.stats["turns"] += 1
        self.hold(sides[int(self.rng.integers(len(sides)))], HOLD, "nav")
        while self.mem[_WALK]:
            self.press(0, "nav")

    def grass(self) -> bool:
        """Walk to a random grass tile in view (one the walk graph knows); False
        if there is none or the walk gave up."""
        grass = self.mem[_GRASS]
        if grass == NO_GRASS:
            return False
        tiles = self.mem[_TILES:_TILES + SCREEN_ROWS * SCREEN_COLS]
        here = self.here()
        spots = []
        for dy in range(-4, 5):                          # wTileMap (9, 9) is under the player
            for dx in range(-4, 6):
                node = (here[0], here[1] + dy, here[2] + dx)
                if (dy or dx) and tiles[(9 + 2 * dy) * SCREEN_COLS + 9 + 2 * dx] == grass \
                        and node in self.graph.adj:
                    spots.append(node)
        if not spots:
            return False
        self.stats["grass"] += 1
        return self.walk(spots[int(self.rng.integers(len(spots)))], give_up=2)

    # -- walking
    def graph_here(self, map_id: int):
        """The walk graph, with an edge for each LAST_MAP exit of this map the
        graph does not resolve, to where wLastMap says it leads now."""
        info = _maps().get(map_id)
        if info is None:
            return self.graph
        last = int(self.mem[_LAST_MAP])
        outer = _maps().get(last)
        extra = {}
        for w in info.warps:
            if w.dest_map != LAST_MAP:
                continue
            src = (map_id, w.y, w.x)
            if any(b[0] != map_id for b in self.graph.adj.get(src, ())):
                continue
            if outer is not None and w.dest_warp < len(outer.warps):
                ow = outer.warps[w.dest_warp]
                extra[src] = {(last, ow.y, ow.x)}
        if extra:
            self.stats["live_exits"] += len(extra)
            return _Overlay(self.graph, extra)
        return self.graph

    def route(self, here, dest, blocked):
        g = self.graph_here(here[0])
        start = here if here in g.adj else _nearest(self.graph, here)
        goal = dest if dest in g.adj else _nearest(self.graph, dest)
        if start is None or goal is None:
            return None
        self.stats["replans"] += 1
        r = find_path(g, start, goal, self.path_rng, self.pace.epsilon, blocked)
        if r is None and self.pace.epsilon > 0:
            r = find_path(g, start, goal, self.path_rng, 0.0, blocked)
        if r is None:
            return None
        if start != here:
            r = [here] + r
        if goal != dest:
            r = r + [dest]
        return r

    def direction(self, here, nxt, tries: int) -> int:
        if here[0] == nxt[0]:
            dy, dx = nxt[1] - here[1], nxt[2] - here[2]
            if abs(dy) + abs(dx) == 1 or tries == 0:
                if abs(dy) >= abs(dx):
                    return DOWN if dy > 0 else UP
                return RIGHT if dx > 0 else LEFT
        order = []
        info = _maps().get(here[0])
        if info is not None:                              # a map edge leads off that side
            for cond, d in ((here[1] == 0, UP), (here[1] == 2 * info.height - 1, DOWN),
                            (here[2] == 0, LEFT), (here[2] == 2 * info.width - 1, RIGHT)):
                if cond:
                    order.append(d)
        for d in (self.last_dir, DOWN, UP, LEFT, RIGHT):  # a warp: keep going, then the rest
            if d and d not in order:
                order.append(d)
        return order[tries % len(order)]

    def forget_blocked(self, blocked: set) -> set:
        """What a WAIT keeps of the blocked tiles: NPCs move, ledges do not."""
        return {n for n in blocked if n in self.ledge_tiles}

    def warp_wait(self, mid) -> None:
        """A warp sets wCurMap ~36 frames before it moves the coordinates off the
        old map's warp tile: wait them out."""
        for _ in range(WARP_WAIT):
            if self.here() != mid:
                return
            self.press(0, "nav")

    def walk(self, dest, give_up: int | None = None, cap: int | None = None,
             mid_ok: bool = False) -> bool:
        """Walk to `dest`; False if no route exists, a detour gave up (give_up
        stalls) or `cap` frames of walking went by (battles and text served on
        the way not counted). mid_ok: dest == the last warp's mid-warp
        position counts as reached."""
        blocked: set = set()
        route_next: dict = {}
        stall = tries = stalls = served = 0
        start = self.rec.frames
        last = self.here()
        while True:
            if cap is not None and self.rec.frames - start - served >= cap:
                self.stats["walk_timeouts"] += 1
                return False
            before = self.rec.frames
            if self.service():
                served += self.rec.frames - before
                route_next, stall = {}, 0
                last = self.here()
                continue
            here = self.here()
            if here != last:
                if here[0] != last[0]:
                    if _is_warp_tile(last[0], here[1], here[2]):
                        self.warp_wait(here)               # the new map's id over the old map's warp tile
                        here = self.here()
                    route_next = {}                        # new map: its live exits
                stall = tries = 0
                last = here
            if here == dest or (mid_ok and dest == self.last_mid):
                return True
            if here not in route_next:
                r = self.route(here, dest, blocked)
                if r is None:
                    kept = self.forget_blocked(blocked)
                    if kept != blocked and give_up is None:
                        self.hold(0, WAIT, "idle")
                        blocked = kept
                        continue
                    self.stats["no_path"] += 1
                    return False
                route_next = dict(zip(r, r[1:]))
            nxt = route_next[here]
            d = self.direction(here, nxt, tries)
            self.press(d, "nav")
            self.last_dir = d
            if self.here() == here and not self.mem[_WALK] and not self.scripted():
                stall += 1
            if stall < STALL:
                continue
            self.stats["stalls"] += 1
            stalls += 1
            stall = 0
            if give_up is not None and stalls >= give_up:
                return False
            cross = here[0] != nxt[0] or abs(nxt[1] - here[1]) + abs(nxt[2] - here[2]) != 1
            if cross and tries < 3:
                tries += 1                                 # a warp or map edge: another side
                continue
            if nxt == dest and dest not in self.graph.adj:
                return False                               # a snapped goal's last step: close enough
            tries = 0
            blocked.add(nxt)
            route_next = {}

    # -- the leg
    def replay_verbatim(self) -> None:
        """A pregame leg: its `replay` phase's buttons (the human's, one per
        frame from the state as saved), nothing else pressed and no budget
        (they are the human's own frames); then the target -- place and story,
        no settled test, a menu may be up -- at the end of the last step."""
        for ph in self.plan:
            for mask in ph.buttons or []:
                self.rec.press(int(mask), "replay")
        self.phases_done = len(self.plan)
        while self.rec.frames % TICKS_PER_ACTION:
            self.rec.press(0, "idle")
        if reached(self.env, self.target, self.place, settled=False):
            raise _Stop("at_target")
        raise _Stop("diverged")

    def play(self) -> None:
        for k, ph in enumerate(self.plan):
            self.index = k
            if k not in self.consumed:
                self.vary(ph)
                self.run_phase(ph)
            self.phases_done = k + 1
        self.index = len(self.plan)
        self.armed = True
        while True:                                       # until success or the budget
            if self.on_target(self.here()) and reached(self.env, self.target, self.place):
                self.succeed()
            if self.service():
                continue
            if not self.on_target(self.here()):
                if not self.walk(self.goal):
                    raise _Stop("no_path")
            elif self.owes_catch():
                self.hunt()                               # the catch the target needs
                self.hold(0, TICKS_PER_ACTION, "idle")
            else:
                self.hold(0, TICKS_PER_ACTION, "idle")    # on target, the rest not met yet


def _state_index(state_path) -> int:
    hit = re.match(r"s(\d+)_", Path(state_path).name)
    return int(hit.group(1)) if hit else 0


def run_leg(state_path, plan, target: dict, pace, rng, budget: int, graph, *,
            windows: dict | None = None, catch_species: int | None = None,
            target_state=None, run_p: float = RUN_P, leg_id: int = 0, attempt_id: int = 0,
            state_id: int | None = None, stop_on_blackout: bool = True, env=None,
            leg_cls: str = "play", info: dict | None = None):
    """Play every phase of `plan` from `state_path`, then walk to `target` until
    it is reached or `budget` frames are spent. Returns (success, reason,
    arrays): reason in REASONS, arrays in PokeDreamer's schema plus record.EXTRA.

    windows: `human_windows` of the leg (choice/menu alignment; else 0).
    catch_species: the species battles try to catch (battle.CATCH_ANY: any);
    with `target_state` and no catch_species, `catch_target(plan, ...)`.
    stop_on_blackout: a whole party at 0 HP ends the attempt ("blackout"),
    except in the one battle the game lets the player lose (`loss_allowed`).
    leg_cls: the leg's class (legs.json "cls"); "cutscene" drops map and tile
    from the success test (flags, key items, owned gates, party only);
    "pregame" replays the plan's `replay` buttons verbatim from the state as
    saved (`_Leg.replay_verbatim`; reason "diverged" if the target is missed).
    env: a PokeEnv to reuse (else one is made and closed).
    info: filled with frames used (a success's padding to the end of its
    step included: the target holds on the last recorded frame), the pace, run_p, catch_species, controller frame counts, replays, counters
    and CPU seconds."""
    own = env is None
    cpu = time.process_time()
    if own:
        from poke.env import PokeEnv

        env = PokeEnv(ROM, str(state_path), color=True)
    rec = None
    finished = False
    try:
        start_env(state_path, env)
        if leg_cls == "pregame":
            with open(state_path, "rb") as f:            # the state as saved: no released frame
                env.pyboy.load_state(f)
        elif catch_species is None and target_state is not None:
            catch_species = catch_target(plan, state_path, target_state, target, env)  # env at start
        rec = Recorder(env.pyboy, env, leg_id, attempt_id,
                       _state_index(state_path) if state_id is None else state_id)
        leg = _Leg(env, rec, plan, target, pace, rng, budget, graph, windows, catch_species,
                   run_p, stop_on_blackout, place=leg_cls != "cutscene")
        reason = "budget"
        try:
            leg.replay_verbatim() if leg_cls == "pregame" else leg.play()
        except _Stop as stop:
            reason = stop.reason
        if reason == "budget" and leg.armed and leg.stats["hunts"] and leg.owes_catch():
            reason = "no_catch"                           # the plan ran, the hunt found nothing
        frames = rec.frames
        success = reason == "at_target"
        arrays = rec.arrays(success)
        finished = True
    finally:
        if not finished and info is not None and rec is not None:
            info.update(frames=rec.frames, controllers=rec.controller_frames())  # what was played
        if own:
            env.close()
    if info is not None:
        info.update(frames=frames, reason=reason, success=success, budget=int(budget), leg_cls=leg_cls,
                    steps=len(arrays["actions"]), pace=pace.to_dict(), run_p=run_p,
                    catch_species=catch_species, controllers=rec.controller_frames(),
                    phases_done=leg.phases_done, replays=leg.replays,
                    battle_log=leg.battles, free_frames=int(leg.free),
                    cpu_seconds=round(time.process_time() - cpu, 3),
                    **{k: int(leg.stats[k]) for k in STAT_KEYS})
    return success, reason, arrays
