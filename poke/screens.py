"""Game state the screen shows: the party menu, its submenu, a battle's move
menu, the player's member's box, who a level-up grew and the stats it
lists, the bag's item list and the money box.

Read with `poke.screen_text`, from a video frame or an emulator frame. A
window of the longplay replayed from a door's save state has that state's
party and bag, not the player's; these are what the video shows of them.
"""

from __future__ import annotations

import re

import numpy as np

from poke.screen_text import read_row

# A battle's "Bring out which" puts "POKéMON?" two rows below (128,784).
PROMPTS = ("Choose a POK", "Move POK", "Use item on", "which POK", "Bring out which")
STATUSES = ("PAR", "SLP", "PSN", "BRN", "FRZ")
START_MENU = ("POKéDEX", "POKéMON", "ITEM", "SAVE", "OPTION", "EXIT")  # a list with these is the START menu
NAME = re.compile(r"^[A-Z][A-Z♀♂.'\- ]*$")
SUBMENU = ("STATS", "SWITCH", "CANCEL")
FIELD_MOVES = ("CUT", "FLY", "SURF", "STRENGTH", "FLASH", "DIG", "TELEPORT", "SOFTBOILED")


def party_screen(frame: np.ndarray, classes: np.ndarray, glyphs: np.ndarray) -> list[dict] | None:
    """[{name, level, hp, max_hp, status}] per member shown, top to bottom,
    or None when the frame is not the party menu (its prompt is missing or
    no member reads). Each member is two tile rows: its icon in columns 1-2,
    the name in 3-12, ":L" and the level from 13, a status in 17-19; then
    the HP -- or, where a TM or HM asks which member to teach (414,683),
    ABLE or NOT ABLE from column 11, and the HP None."""
    prompt = " ".join(read_row(frame, classes, glyphs, r) for r in range(13, 17))
    if not any(p in prompt for p in PROMPTS):
        return None
    party = []
    for slot in range(6):
        top = read_row(frame, classes, glyphs, 2 * slot)
        bottom = read_row(frame, classes, glyphs, 2 * slot + 1)
        name = top[3:13].strip(" ?▶▷")
        level = re.search(r"(\d+)", top[13:17])
        hp = re.search(r"(\d+)/\s*(\d+)", bottom[12:20])
        able = re.fullmatch(r"(NOT )?ABLE", bottom[11:20].strip())
        if not (name and NAME.match(name) and level and (hp or able)):
            break
        status = top[17:20].strip()
        party.append({"name": name, "level": int(level.group(1)),
                      "hp": int(hp.group(1)) if hp else None,
                      "max_hp": int(hp.group(2)) if hp else None,
                      "status": status if status in STATUSES else None})
    return party or None


def party_cursor(frame: np.ndarray, classes: np.ndarray, glyphs: np.ndarray) -> int | None:
    """The slot the party menu's cursor is on, in column 0 of the member's
    second row (2 * slot + 1), or None when the frame is not the party menu
    or no cursor shows."""
    prompt = " ".join(read_row(frame, classes, glyphs, r) for r in range(13, 17))
    if not any(p in prompt for p in PROMPTS):
        return None
    return next((slot for slot in range(6)
                 if read_row(frame, classes, glyphs, 2 * slot + 1)[0] == "▶"), None)


def party_submenu(frame: np.ndarray, classes: np.ndarray, glyphs: np.ndarray
                  ) -> tuple[int, str, list[str]] | None:
    """(slot, name, field moves top to bottom) when the party menu's submenu
    is open, else None. The submenu lists the selected member's field moves,
    then STATS, SWITCH and CANCEL, on every other row; the party's cursor
    marks the member in column 0 of its HP row (2 * slot + 1). `name` is as
    much of the member's name as the box leaves in sight."""
    rows = [read_row(frame, classes, glyphs, r) for r in range(18)]
    last = [(re.findall(r"[A-Z]+", row[9:]) or [""])[-1] for row in rows]
    stats = next((r for r in range(14) if last[r:r + 5:2] == list(SUBMENU)), None)
    cursor = next((r for r in range(1, 12, 2) if rows[r][0] in "▶▷"), None)
    if stats is None or cursor is None:
        return None
    moves = []
    for r in range(stats - 2, -1, -2):
        if last[r] not in FIELD_MOVES:
            break
        moves.insert(0, last[r])
    slot = (cursor - 1) // 2
    return slot, re.match(r"[A-Z0-9♀♂.'\- ]*", rows[2 * slot][3:]).group().strip(), moves


def battle_moves(frame: np.ndarray, classes: np.ndarray, glyphs: np.ndarray
                 ) -> tuple[str, list[str], int, int, int] | None:
    """(the player's member's name, its moves top to bottom, the cursor's
    move, its PP left, its PP max) when a battle's move menu is open, else
    None. The moves fill four rows at the bottom (a dash for none), the
    cursor in column 5; the selected move's type and PP are in the box above,
    under the member's name."""
    rows = [read_row(frame, classes, glyphs, r) for r in range(18)]
    pp = re.search(r"(\d+)/\s*(\d+)", rows[11])
    if "TYPE/" not in rows[9] or not pp:
        return None
    moves, cursor = [], None
    for k, row in enumerate(rows[13:17]):
        if row[5] in "▶▷":
            cursor = k
        name = row[6:19].strip()
        if name and name != "-":
            moves.append(name)
    if cursor is None or cursor >= len(moves):
        return None
    return rows[7][10:].strip(), moves, cursor, int(pp.group(1)), int(pp.group(2))


def battle_hud(frame: np.ndarray, classes: np.ndarray, glyphs: np.ndarray) -> dict | None:
    """{name, level, hp, max_hp} of the player's member in a battle, or None
    when its box is not in sight: the name in row 7 from column 10, the
    level after ":L" from column 15 of row 8, the HP from column 12 of row
    10. The enemy's box above has no HP numbers."""
    name = read_row(frame, classes, glyphs, 7)[10:].strip()
    level = re.match(r"(\d+)", read_row(frame, classes, glyphs, 8)[15:18])
    hp = re.match(r"\s*(\d+)/\s*(\d+)", read_row(frame, classes, glyphs, 10)[11:19])
    if not (name and NAME.match(name) and level and hp):
        return None
    return {"name": name, "level": int(level.group(1)), "hp": int(hp.group(1)),
            "max_hp": int(hp.group(2))}


LEVEL_UP_STATS = ("ATTACK", "DEFENSE", "SPEED", "SPECIAL")


def level_up_stats(frame: np.ndarray, classes: np.ndarray, glyphs: np.ndarray) -> dict | None:
    """{attack, defense, speed, special} the window after "grew to level N!"
    lists, or None until all four are drawn: each name in column 11 of rows
    3, 5, 7 and 9, its value up to column 17 of the row under it."""
    out = {}
    for k, stat in enumerate(LEVEL_UP_STATS):
        name = read_row(frame, classes, glyphs, 3 + 2 * k)[11:19].strip()
        value = re.fullmatch(r"\s*(\d+)\s*", read_row(frame, classes, glyphs, 4 + 2 * k)[12:18])
        if name != stat or not value:
            return None
        out[stat.lower()] = int(value.group(1))
    return out


def level_up_text(frame: np.ndarray, classes: np.ndarray, glyphs: np.ndarray
                  ) -> tuple[str, int] | None:
    """(name, level) of "<name> grew / to level N!" in the text box, rows 14
    and 16 from column 1, or None until both lines are drawn. The member
    that grew need not be the one out (85,850: NIDORAN♀ under PIKACHU)."""
    grew = re.fullmatch(r"(.+) grew\s*", read_row(frame, classes, glyphs, 14)[1:19])
    level = re.fullmatch(r"to level (\d+)!\s*", read_row(frame, classes, glyphs, 16)[1:19])
    if not (grew and level and NAME.match(grew.group(1))):
        return None
    return grew.group(1), int(level.group(1))


def money_box(frame: np.ndarray, classes: np.ndarray, glyphs: np.ndarray) -> int | None:
    """The player's money in the box at the top right (a mart's, a gate's,
    97,541: Pewter's museum), or None out of sight: "MONEY" in its top
    border, "¥" and the amount on the row under."""
    top = read_row(frame, classes, glyphs, 0)
    if "MONEY" not in top:
        return None
    amount = re.search(r"¥\s*(\d+)", read_row(frame, classes, glyphs, 1)[max(top.index("MONEY") - 2, 0):])
    return int(amount.group(1)) if amount else None


def pc_box_prompt(lines: list[str]) -> bool:
    """Whether the text box's lines are the PC's over the items in its box:
    "What do you want to withdraw?", "Withdrew <item>." or "What do you
    want to toss?" -- the list over them is the box's, not the bag's
    (1,177,512). DEPOSIT's prompt lists the bag; a bag's TOSS asks "Is it
    OK to toss <item>?"."""
    text = " ".join(line.strip("? ") for line in lines)
    return re.search(r"want to withdraw|\bWithdrew\b|want to toss", text) is not None


def bag_screen(frame: np.ndarray, classes: np.ndarray, glyphs: np.ndarray,
               ended: bool = False) -> list[tuple[str, int]] | None:
    """(name, quantity) per item listed in the bag's menu, top to bottom down
    to CANCEL, or None when no list item reads, or the list is the START
    menu (whose POKéDEX is an item's name too) or a shop's (a price under
    each name). The list sits in a box on the right: a cursor column, then
    the name; a quantity "×N" on the row under it, none for a key item.
    With `ended`, a CANCEL shown ends the list as ("CANCEL", 0): the bag
    holds nothing after (666,054)."""
    items = []
    rows = [read_row(frame, classes, glyphs, row) for row in range(0, 14)]
    for row in range(1, 13):
        match = re.search(r"[▶▷ ]([A-Z][A-Z0-9é.'\- ]{2,})", rows[row][4:19])
        if not match:
            continue
        name = match.group(1).strip()
        if name in START_MENU or "¥" in rows[row + 1]:
            return None
        if name == "CANCEL":
            if ended and items:
                items.append(("CANCEL", 0))
            break
        if re.fullmatch(r"[A-Z][A-Z0-9é.'\- ]*", name):
            quantity = re.search(r"×\s*(\d+)", rows[row + 1])
            items.append((name, int(quantity.group(1)) if quantity else 1))
    return items or None
