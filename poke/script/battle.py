"""The scripted battle policy: one menu action per call, from RAM and ROM tables.

`choose_battle_input` replaces the A-mashing battle handler. The executor
calls it again and again while a battle is on; each call reads what is on the
screen now and returns the frames of ONE menu action (one cursor step, or one
confirm). Nothing is kept between calls except `_Memo`, below.

Which screen is up is read from the tile map, because Yellow's menu
variables (wCurrentMenuItem, wTopMenuItemY/X, wMenuWatchedKeys, wTextBoxID)
stay set after a menu closes: 1,009 of the 1,128 mid-battle states of the
longplay have a stale "menu" in RAM and plain text on screen. A menu is live
iff the cursor tile (0xED) is on screen, and where it is and what is written
beside it tell the menus apart (hWY is not used):

  YES/NO     cursor, then the text "YES" or "NO" right after it
  party sub  cursor, then "SWITCH", "STATS" or "CANCEL"
  main       cursor at (14|16, 9|15), "FIGHT" written at (14, 10)
  moves      cursor at column 5, rows 13-16  (row - 13 = slot)
  bag        cursor at column 5, rows 4/6/8/10 (slot = wListScrollOffset + (row - 4) / 2)
  party      cursor at column 0, rows 1/3/.../11 (member = (row - 1) / 2)
  anything else (no cursor, or one we do not know): text, press A

What each does is `_plan`, from RAM: potion (HP under a quarter, a POTION in
the bag, and a 50% roll) beats catching (a wild battle against `catch_species`,
or any wild species for CATCH_ANY, with a ball in the bag), which beats running (a wild battle, `run_p`), which
beats fighting. The rolls are drawn once per turn -- when what the turn
depends on changes (HP, PP, the bag, the enemy) -- and kept in `_Memo`, so the
several calls a menu takes all see the same decision.

Not handled: Safari Zone battles (wBattleType 2; badge 2 and earlier never
reach them) and the scripted Old Man / first Pikachu battles (types 1 and 4).
They get a plain A press.
"""

from __future__ import annotations

import weakref
from dataclasses import dataclass, field

from poke.profile import addr, bank_addr
from poke.screen_text import CHARS
from poke.synth import BIT

UP, DOWN, LEFT, RIGHT, A, B = (BIT[k] for k in ("up", "down", "left", "right", "a", "b"))
#: A press: the mask held this many frames, then this many released. The Game
#: Boy's menus act on the edge, and a button still down is seen as no new press.
HOLD, GAP = 4, 4
#: Plain text: A held longer, since a held A or B prints text at full speed,
#: and still released two frames so every ▼ sees a new edge.
TEXT_HOLD, TEXT_GAP = 8, 2

CURSOR = 0xED
TILE_COLS, TILE_ROWS = 20, 18
WILD, TRAINER = 1, 2
#: catch_species meaning "any wild species": the leg needs the party count only
CATCH_ANY = -1
SAFARI_TYPE = 2

# pret's item ids (the ROM's ItemNames, checked in the test and smoke run).
MASTER_BALL, ULTRA_BALL, GREAT_BALL, POKE_BALL, POTION = 1, 2, 3, 4, 20
BALLS = (ULTRA_BALL, GREAT_BALL, POKE_BALL)        # best first; never the MASTER BALL

MAIN_MENU = {"FIGHT": (14, 9), "ITEM": (16, 9), "PKMN": (14, 15), "RUN": (16, 15)}
MOVE_ROWS = range(13, 17)
BAG_ROWS = (4, 6, 8, 10)
PARTY_ROWS = range(1, 12, 2)
LOW_HP = 4                 # HP * 4 < max HP
POTION_ROLL = 0.5


def _frames(mask: int, hold: int = HOLD, gap: int = GAP) -> list[int]:
    return [mask] * hold + [0] * gap


@dataclass
class _Memo:
    """What survives between calls for one env: ROM tables read once, and the
    turn's two rolls (run, potion) with the key of the turn they were drawn for."""

    moves: dict = field(default_factory=dict)       # move id -> (power, type)
    chart: dict | None = None                       # (attack type, defend type) -> x10
    key: tuple | None = None
    rng: object = None
    run_roll: float = 1.0
    potion_roll: float = 1.0


_MEMOS: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()
_MEMOS_BY_ID: dict[int, _Memo] = {}


def _memo(env) -> _Memo:
    try:
        if env not in _MEMOS:
            _MEMOS[env] = _Memo()
        return _MEMOS[env]
    except TypeError:                               # not weak-referenceable
        return _MEMOS_BY_ID.setdefault(id(env), _Memo())


def reset_battle(env) -> None:
    """Forget the turn's rolls. The executor calls this at the start of every
    battle phase, so no battle inherits the previous one's run/potion decision."""
    memo = _memo(env)
    memo.key, memo.rng = None, None


def _byte(env, name: str, off: int = 0) -> int:
    return int(env.memory[addr(name) + off])


def _word(env, name: str, off: int = 0) -> int:
    return _byte(env, name, off) << 8 | _byte(env, name, off + 1)


def _rom(env, symbol: str, off: int) -> int:
    bank, at = bank_addr(symbol, off)
    return int(env.memory[bank, at] if at >= 0x4000 else env.memory[at])


def _move(env, memo: _Memo, move_id: int) -> tuple[int, int]:
    """(power, type) of a move: a Moves entry is id, effect, power, type, accuracy, PP."""
    if move_id not in memo.moves:
        base = (move_id - 1) * 6
        memo.moves[move_id] = (_rom(env, "Moves", base + 2), _rom(env, "Moves", base + 3))
    return memo.moves[move_id]


def _type_chart(env, memo: _Memo) -> dict:
    if memo.chart is None:
        chart, at = {}, 0
        while at < 3 * 256 and _rom(env, "TypeEffects", at) != 0xFF:
            chart[(_rom(env, "TypeEffects", at), _rom(env, "TypeEffects", at + 1))] = \
                _rom(env, "TypeEffects", at + 2)
            at += 3
        memo.chart = chart
    return memo.chart


def move_score(env, memo: _Memo, move_id: int) -> float:
    """power x the type chart's multiplier against the enemy's type(s)."""
    power, kind = _move(env, memo, move_id)
    chart, score = _type_chart(env, memo), float(power)
    for defend in {_byte(env, "wEnemyMonType1"), _byte(env, "wEnemyMonType2")}:
        score *= chart.get((kind, defend), 10) / 10
    return score


def best_move_slot(env, memo: _Memo) -> int:
    """The slot (0-3) of the highest-scoring move that has PP and is not disabled."""
    disabled = _byte(env, "wPlayerDisabledMove") >> 4          # 1-based slot, 0 = none
    best, best_score = 0, -1.0
    for slot in range(4):
        move_id = _byte(env, "wBattleMonMoves", slot)
        if move_id == 0 or _byte(env, "wBattleMonPP", slot) & 0x3F == 0 or disabled == slot + 1:
            continue
        score = move_score(env, memo, move_id)
        if score > best_score:
            best, best_score = slot, score
    return best


# ---- the screen -------------------------------------------------------------

def _tiles(env) -> list[int]:
    base = addr("wTileMap")
    return [int(env.memory[base + k]) for k in range(TILE_ROWS * TILE_COLS)]


def _text(tiles: list[int], row: int, col: int, width: int) -> str:
    at = row * TILE_COLS + col
    return "".join(CHARS.get(t, " ") for t in tiles[at:at + width])


def _prompt(tiles: list[int]) -> str:
    """The lower text box and the rows above it, lower-cased on one line."""
    rows = (_text(tiles, r, 0, TILE_COLS) for r in range(12, TILE_ROWS))
    return " ".join(" ".join(rows).lower().split())


def _screen(env) -> tuple[str, int, int, list[int]]:
    """(kind, cursor row, cursor column, tiles); kind is one of yes_no, party_sub,
    main, moves, bag, party, text."""
    tiles = _tiles(env)
    where = [k for k, t in enumerate(tiles) if t == CURSOR]
    if not where:
        return "text", -1, -1, tiles
    row, col = divmod(where[0], TILE_COLS)
    beside = _text(tiles, row, col + 1, 6)
    if beside.startswith(("YES", "NO")):
        kind = "yes_no"
    elif beside.startswith(("SWITCH", "STATS", "CANCEL")):
        kind = "party_sub"
    elif (row, col) in MAIN_MENU.values() and _text(tiles, 14, 10, 5) == "FIGHT":
        kind = "main"
    elif col == 5 and row in MOVE_ROWS:
        kind = "moves"
    elif col == 5 and row in BAG_ROWS:
        kind = "bag"
    elif col == 0 and row in PARTY_ROWS:
        kind = "party"
    else:
        kind = "text"
    return kind, row, col, tiles


# ---- the plan ---------------------------------------------------------------

def _bag(env) -> list[tuple[int, int]]:
    count = min(_byte(env, "wNumBagItems"), 20)
    return [(_byte(env, "wBagItems", 2 * k), _byte(env, "wBagItems", 2 * k + 1))
            for k in range(count)]


def _best_ball(bag: list[tuple[int, int]]) -> int | None:
    """Bag slot of the best ball (ULTRA > GREAT > POKe), or None."""
    for ball in BALLS:
        for slot, (item, qty) in enumerate(bag):
            if item == ball and qty > 0:
                return slot
    return None


def _potion_slot(bag: list[tuple[int, int]]) -> int | None:
    return next((s for s, (item, qty) in enumerate(bag) if item == POTION and qty > 0), None)


def _turn_key(env, bag) -> tuple:
    return (_byte(env, "wIsInBattle"), _byte(env, "wEnemyMonSpecies"),
            _byte(env, "wEnemyMonLevel"), _word(env, "wEnemyMonDVs"), _word(env, "wEnemyMonHP"),
            _word(env, "wBattleMonHP"), _byte(env, "wPlayerMonNumber"),
            tuple(_byte(env, "wBattleMonPP", k) & 0x3F for k in range(4)), tuple(bag))


def _plan(env, memo: _Memo, rng, catch_species, run_p: float, bag) -> str:
    """potion, catch, run or fight for this turn."""
    key = _turn_key(env, bag)
    if memo.key != key or memo.rng is not rng:
        memo.key, memo.rng = key, rng
        memo.run_roll, memo.potion_roll = float(rng.random()), float(rng.random())
    wild = _byte(env, "wIsInBattle") == WILD
    hp, full = _word(env, "wBattleMonHP"), _word(env, "wBattleMonMaxHP")
    if 0 < hp and hp * LOW_HP < full and _potion_slot(bag) is not None \
            and memo.potion_roll < POTION_ROLL:
        return "potion"
    if wild and catch_species is not None and (catch_species == CATCH_ANY
                                               or _byte(env, "wEnemyMonSpecies") == catch_species):
        return "catch" if _best_ball(bag) is not None else "fight"
    if wild and memo.run_roll < run_p:
        return "run"
    return "fight"


def _answer(prompt: str) -> str:
    """YES for "Use next POKéMON?" and "Abandon learning ...?"; NO for the rest
    (the nickname offer, "Will ... change POKéMON?", "Delete an older move ...?")."""
    return "YES" if "use next" in prompt or "abandon" in prompt else "NO"


def _steer(cur: int, want: int, down: int = DOWN, up: int = UP) -> int:
    """The button that moves a cursor on a one-column list from `cur` toward `want`;
    A when it is there."""
    return A if cur == want else down if want > cur else up


def _first_conscious(env) -> int:
    active = _byte(env, "wPlayerMonNumber")
    count = min(_byte(env, "wPartyCount"), 6)
    for k in range(count):
        if k != active and _word(env, "wPartyMon1HP", 44 * k) > 0:
            return k
    return active


def choose_battle_input(env, rng, catch_species: int | None, run_p: float) -> list[int]:
    """The frames (held-button masks, bit k = poke.synth.BUTTONS[k]) of the next
    menu action of the battle that is on. Never empty."""
    memo = _memo(env)
    if _byte(env, "wBattleType") != 0:
        return _frames(A, TEXT_HOLD, TEXT_GAP)              # Safari and scripted battles
    kind, row, col, tiles = _screen(env)
    if kind == "text":
        return _frames(A, TEXT_HOLD, TEXT_GAP)
    bag = _bag(env)
    plan = _plan(env, memo, rng, catch_species, run_p, bag)

    if kind == "yes_no":
        on = "YES" if _text(tiles, row, col + 1, 3) == "YES" else "NO"
        want = _answer(_prompt(tiles))
        return _frames(A if on == want else DOWN if on == "YES" else UP)

    if kind == "main":
        target = MAIN_MENU[{"fight": "FIGHT", "run": "RUN"}.get(plan, "ITEM")]
        if (row, col) == target:
            return _frames(A)
        return _frames((LEFT if target[1] < col else RIGHT) if target[1] != col
                       else (UP if target[0] < row else DOWN))

    if kind == "moves":
        if plan != "fight":
            return _frames(B)
        return _frames(_steer(row - MOVE_ROWS[0], best_move_slot(env, memo)))

    if kind == "bag":
        want = {"catch": _best_ball, "potion": _potion_slot}.get(plan, lambda _: None)(bag)
        if want is None:
            return _frames(B)
        return _frames(_steer(_byte(env, "wListScrollOffset") + (row - BAG_ROWS[0]) // 2, want))

    if kind == "party_sub":
        return _frames(A if _text(tiles, row, col + 1, 6) == "SWITCH" else UP)

    # the party list: after a faint, or to put a POTION on the active member
    here = (row - PARTY_ROWS[0]) // 2
    if _word(env, "wBattleMonHP") == 0:
        return _frames(_steer(here, _first_conscious(env)))
    if plan == "potion":
        return _frames(_steer(here, _byte(env, "wPlayerMonNumber")))
    return _frames(B)
