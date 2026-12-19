"""Leg plans: the human's frames of one leg, cut into phases the scripted
player executes (walk to a tile, press A at a facing, replay a choice...).

Frame classes, in priority order: battle > text (dialog box) > menu > walk >
idle. `interact` and `choice` are carved out of idle and text frames; a frozen text or
menu stretch becomes `choice` (exact buttons) from its first D-pad/SELECT/START press
minus 10 frames, ignoring presses in the last 20 frames of a text run.
A leg's frames are the half-open range [f0, f1); a phase's [f0, f1) likewise.

The trace's `window` (hWY) is NOT used: on Yellow it is 0 during ordinary
walking and not a window-shown signal. Menus are detected from evidence:
- the pre-game screens (title, intro, naming): map 0 at (0, 0);
- a START press outside battle/dialog opens a menu that lasts until the
  position or map changes, a dialog or battle starts, a second START, or a B
  with no A pressed inside it (A may open a submenu that a B closes);
- a frozen position (>= MENU_MIN frames) outside dialog and battle with a
  text_box_id that is no plain message box, no YES/NO box and not 0 (list menus,
  money box...); shorter stops carry stale ids between steps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

KINDS = ("walk", "interact", "text", "choice", "menu", "battle", "idle", "replay")
A_BIT, B_BIT, START_BIT = 1 << 4, 1 << 5, 1 << 6
TWO_OPTION_MENU = 20      # pret TWO_OPTION_MENU ($14): the YES/NO box
MESSAGE_BOX = 1           # pret MESSAGE_BOX
INTERACT_LAG = 8          # an A press this many frames before the dialog opens
MENU_MIN = 30             # frames a frozen stop with a menu text_box_id must last
WALK_GAP = 4              # moving frames this close belong to one walk
DPAD_KEYS = 0b1111 | (1 << 6) | (1 << 7)   # up down left right, START, SELECT
CHOICE_MARGIN, TEXT_TAIL = 10, 20
CHOICE_BEFORE, CHOICE_AFTER = 15, 30

(WALK, IDLE, TEXT, CHOICE, MENU, BATTLE, INTERACT) = (0, 1, 2, 3, 4, 5, 6)
_NAMES = {WALK: "walk", IDLE: "idle", TEXT: "text", CHOICE: "choice", MENU: "menu",
          BATTLE: "battle", INTERACT: "interact"}


@dataclass
class Phase:
    kind: str
    f0: int
    f1: int
    dest: tuple[int, int, int] | None = None
    buttons: list[int] | None = None
    facing: int | None = None
    #: battle phases: "wild" or "trainer" (wIsInBattle 1 / 2 in the human replay,
    #: exec.human_battles), and whether the human's party grew across it
    foe: str | None = None
    caught: bool | None = None

    def to_json(self) -> dict:
        d = asdict(self)
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in d.items()
                if v is not None or k in ("kind", "f0", "f1")}


def _edges(bits: np.ndarray) -> np.ndarray:
    prev = np.concatenate([[0], bits[:-1]])
    return (bits == 1) & (prev == 0)


def _menu_open(free, start_e, a_e, b_e, pos, walking, pregame) -> np.ndarray:
    """START-opened menus (see module docstring)."""
    n = len(free)
    out = np.zeros(n, bool)
    is_open, depth, at = False, 0, None
    for i in range(n):
        if is_open and (not free[i] or pos[i] != at):
            is_open = False
        if is_open:
            out[i] = True
            if start_e[i]:
                is_open = False
            elif a_e[i]:
                depth += 1
            elif b_e[i]:
                if depth:
                    depth -= 1
                else:
                    is_open = False
        elif start_e[i] and free[i] and not walking[i] and not pregame[i]:
            is_open, depth, at = True, 0, pos[i]
            out[i] = True
    return out


def _runs(cls: np.ndarray):
    i, n = 0, len(cls)
    while i < n:
        j = i
        while j < n and cls[j] == cls[i]:
            j += 1
        yield int(cls[i]), i, j
        i = j


def phases(trace, buttons, f0: int, f1: int) -> list[Phase]:
    """Cut frames [f0, f1) of the trace into phases. `trace` maps the
    TRACE_FIELDS names to per-frame arrays; `buttons` is one bitmask per frame."""
    if f1 <= f0:
        return []
    lo = max(f0 - 1, 0)                       # one frame of look-behind for motion
    off = f0 - lo
    T = {k: np.asarray(trace[k][lo:f1]).astype(np.int64)
         for k in ("map", "y", "x", "facing", "battle", "dialog", "walk_counter",
                   "menu_item", "text_box_id")}
    bt = np.asarray(buttons[lo:f1]).astype(np.int64)
    pos = T["map"] * 1_000_000 + T["y"] * 1_000 + T["x"]
    n = len(pos)

    battle = T["battle"] == 1
    text = (T["dialog"] == 1) & ~battle
    free = ~battle & ~text
    pregame = (pos == 0) & free
    walking = T["walk_counter"] > 0
    moved = np.concatenate([[False], pos[1:] != pos[:-1]])
    moving = moved | walking
    if lo < f0:
        moving[0] = False                     # look-behind frame only

    a_held, b_held, s_held = (bt & A_BIT) > 0, (bt & B_BIT) > 0, (bt & START_BIT) > 0
    start_e = _edges(s_held.astype(int)) & free
    menu = pregame | _menu_open(free, start_e, _edges(a_held.astype(int)),
                                _edges(b_held.astype(int)), pos, walking, pregame)
    still = np.concatenate([[False], (pos[1:] == pos[:-1]) & ~walking[1:]])
    tb = T["text_box_id"]
    stale = free & still & ~moving & ~np.isin(tb, (0, MESSAGE_BOX, TWO_OPTION_MENU))
    for kind, i, j in _runs(stale.astype(np.int8)):
        if kind and j - i >= MENU_MIN:        # shorter stops are stale ids between steps
            menu[i:j] = True

    # walk: moving frames, a short stop between steps stays inside the walk
    walk = moving.copy()
    gap_start = None
    for i in range(n):
        if moving[i]:
            if gap_start is not None and i - gap_start <= WALK_GAP:
                walk[gap_start:i] = True
            gap_start = None
        elif gap_start is None and i > 0 and moving[:i].any():
            gap_start = i

    cls = np.full(n, IDLE, np.int8)
    cls[walk & free] = WALK
    cls[menu & free] = MENU
    cls[text] = TEXT
    cls[battle] = BATTLE

    # choice: the YES/NO box, and the stretch around a menu_item move in a text phase
    choice = text & (tb == TWO_OPTION_MENU)
    mi_move = np.concatenate([[False], T["menu_item"][1:] != T["menu_item"][:-1]]) & text
    a_e = _edges(a_held.astype(int))
    for c in np.flatnonzero(mi_move):
        after = np.flatnonzero(a_e[c:c + CHOICE_AFTER])
        end = c + (int(after[0]) + 2 if len(after) else CHOICE_AFTER)
        choice[max(c - CHOICE_BEFORE, 0):end] = True
    cls[choice & text] = CHOICE

    # a frozen text or menu stretch with a D-pad, SELECT or START press becomes a
    # choice from the first press minus CHOICE_MARGIN frames; presses in the last
    # TEXT_TAIL frames of a text run (the player walking off as the box closes) do not count
    for kind, i, j in list(_runs(cls)):
        if kind not in (TEXT, MENU) or not (pos[i:j] == pos[i]).all():
            continue
        hits = np.flatnonzero((bt[i:j] & DPAD_KEYS) > 0)
        if kind == TEXT:
            hits = hits[hits < (j - i) - TEXT_TAIL]
        if len(hits):
            cls[max(i, i + int(hits[0]) - CHOICE_MARGIN):j] = CHOICE

    # interact: the A press that opened a text phase while the player stood still
    for kind, i, j in list(_runs(cls)):
        if kind not in (TEXT, CHOICE) or i == 0:
            continue
        for a in range(i - 1, max(i - 1 - INTERACT_LAG, -1), -1):
            if a_held[a]:
                lo_a = a
                while lo_a - 1 >= 0 and a_held[lo_a - 1]:
                    lo_a -= 1
                seg = slice(lo_a, i)
                if (np.isin(cls[seg], (IDLE, WALK)).all()
                        and (pos[seg] == pos[i]).all() and not walking[seg].any()):
                    cls[seg] = INTERACT
                break

    out: list[Phase] = []
    for kind, i, j in _runs(cls):
        i, j = max(i, off), j
        if j <= i:
            continue
        name = _NAMES[kind]
        ph = Phase(name, f0 + i - off, f0 + j - off)
        if kind == WALK:
            ph.dest = (int(T["map"][j - 1]), int(T["y"][j - 1]), int(T["x"][j - 1]))
        elif kind in (MENU, CHOICE):
            ph.buttons = [int(v) for v in bt[i:j]]
        elif kind == INTERACT:
            ph.facing = int(T["facing"][i])
        out.append(ph)
    return out


def pregame_phase(buttons, f0: int, f1: int) -> Phase:
    """A pregame leg's whole plan: the human's buttons verbatim, one per frame
    from the state saved at f0 (the masks of the ticks that draw f0+1 .. f1)."""
    return Phase("replay", f0, f1, buttons=[int(b) for b in buttons[f0 + 1:f1 + 1]])


def write_plans(trace_path="data/human/trace_yellow.h5", labels_path="data/human/labels_yellow.h5",
                legs_path="data/scripted/legs.json", out_dir="data/scripted/plans",
                states_dir="states/longplay/yellow_quiet",
                probes_path="data/human/probes_yellow.h5") -> dict:
    """data/scripted/plans/leg_XXXX.json for every leg before BADGE2_LEG (a
    pregame leg: one `replay` phase, `pregame_phase`). Battle phases get `foe`
    and `caught` (exec.human_battles: the human's buttons replayed from the
    leg's state, the party from the probes). Returns {kind: phase count} and,
    under "battle_foes", {foe: count} and the caught count."""
    import json
    from collections import Counter
    from pathlib import Path

    import h5py

    from poke.script.exec import human_battles, start_env

    meta = json.loads(Path(legs_path).read_text())
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    foes: Counter = Counter()
    env = None
    with h5py.File(trace_path, "r") as t, h5py.File(labels_path, "r") as lab, \
            h5py.File(probes_path, "r") as pr:
        buttons = lab["buttons_repaired"][:]
        writes = lab["state_writes"][:]
        party = pr["party_counts"][:]
        last = max(leg["f1"] for leg in meta["legs"] if leg["k"] < meta["BADGE2_LEG"])
        cols = {k: t[k][:last] for k in t}
        try:
            for leg in meta["legs"]:
                if leg["k"] >= meta["BADGE2_LEG"]:
                    continue
                if leg["cls"] == "pregame":
                    ps = [pregame_phase(buttons, leg["f0"], leg["f1"])]
                else:
                    ps = phases(cols, buttons, leg["f0"], leg["f1"])
                if any(p.kind == "battle" for p in ps):
                    state = Path(states_dir) / leg["state"]
                    if env is None:
                        env = start_env(state)
                    kinds = human_battles(state, ps, buttons, env=env, writes=writes, party=party)
                    for p in ps:
                        if p.kind == "battle":
                            p.foe, p.caught = kinds[p.f0]["foe"], kinds[p.f0]["caught"]
                            foes[str(p.foe)] += 1
                            foes["caught"] += p.caught
                counts.update(p.kind for p in ps)
                (out / f"leg_{leg['k']:04d}.json").write_text(json.dumps(
                    {"k": leg["k"], "f0": leg["f0"], "f1": leg["f1"], "cls": leg["cls"],
                     "phases": [p.to_json() for p in ps]}))
        finally:
            if env is not None:
                env.close()
    return {**counts, "battle_foes": dict(foes)}


if __name__ == "__main__":
    print(write_plans())
