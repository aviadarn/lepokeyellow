"""Write a party and a bag into the game, as a screen showed them.

A window of the longplay replayed from a door's save state carries that
state's party and bag. What the video's own party menu and item list show --
species or nickname, level, HP, status; the moves a battle's menu lists, or
the field moves a member's submenu does, and PP shown; item names and
quantities -- is written as shown.
What no screen shows is guessed and returned, so a report can say which:
DVs (8 each), stat experience (0), the four moves a species starts with,
and the stats those give.
"""

from __future__ import annotations

import itertools

from poke.screen_text import CHARS
from poke.screens import FIELD_MOVES
from poke.warp import _offset

MON_BYTES = 44
BOX_MON_BYTES = 33
MONS_PER_BOX = 20
NAME_BYTES = 11
SPECIES_COUNT = 190
MOVE_COUNT = 165
STATUS = {"SLP": 0x03, "PSN": 0x08, "BRN": 0x10, "FRZ": 0x20, "PAR": 0x40}
DV = 8


def _decode(raw: bytes) -> str:
    return "".join(CHARS.get(c, "#") for c in raw.split(b"\x50", 1)[0])


def _encode(text: str, size: int = NAME_BYTES) -> bytes:
    codes = {ch: code for code, ch in CHARS.items()}
    body = bytes(codes[ch] for ch in text) + b"\x50"
    return body.ljust(size, b"\x50")[:size]


def species_by_name(rom: bytes, symbols) -> dict[str, int]:
    """Species name -> internal species id (1-190), from MonsterNames."""
    start = _offset(*symbols["MonsterNames"])
    names = {}
    for i in range(SPECIES_COUNT):
        name = _decode(rom[start + 10 * i:start + 10 * i + 10])
        if name and "#" not in name and name not in names:
            names[name] = i + 1
    return names


def _names(rom: bytes, start: int, count: int) -> dict[str, int]:
    """Name -> id (from 1) for `count` names one after another."""
    at, out = start, {}
    for i in range(1, count + 1):
        end = rom.index(b"\x50", at)
        out.setdefault(_decode(rom[at:end]), i)
        at = end + 1
    return out


HM01, TM01 = 0xC4, 0xC9      # the machines' item ids: HM01-HM05, then TM01-TM50


def items_by_name(rom: bytes, symbols) -> dict[str, int]:
    """Item name -> item id, from ItemNames; and the machines, which the
    game names by number, not from ItemNames (665,911: HM01, HM05 and TM18
    in a bag's list)."""
    names = _names(rom, _offset(*symbols["ItemNames"]), 97)
    names.update({f"HM{k + 1:02d}": HM01 + k for k in range(5)})
    names.update({f"TM{k + 1:02d}": TM01 + k for k in range(50)})
    return names


def moves_by_name(rom: bytes, symbols) -> dict[str, int]:
    """Move name -> move id, from MoveNames."""
    return _names(rom, _offset(*symbols["MoveNames"]), MOVE_COUNT)


def _pp(rom: bytes, symbols, move: int) -> int:
    return rom[_offset(*symbols["Moves"]) + (move - 1) * 6 + 5] if move else 0


def _base(rom: bytes, symbols, species: int) -> bytes:
    dex = rom[_offset(*symbols["PokedexOrder"]) + species - 1]
    start = _offset(*symbols["BaseStats"]) + (dex - 1) * 28
    return rom[start:start + 28]


def _exp(growth: int, level: int) -> int:
    """Gen 1's experience for a level, per growth rate."""
    n = level
    return {0: n ** 3, 3: max(0, 6 * n ** 3 // 5 - 15 * n * n + 100 * n - 140),
            4: 4 * n ** 3 // 5, 5: 5 * n ** 3 // 4}.get(growth, n ** 3)


def set_party(pyboy, rom: bytes, symbols, party: list[dict]) -> dict:
    """Replace the party with `party` ([{name, level, hp, max_hp, status}],
    as `poke.screens.party_screen` reads it). Names that are species names
    set the species; any other is taken as a nickname of the slot's current
    species. Returns {field: what was guessed}."""
    m = pyboy.memory
    species_ids = species_by_name(rom, symbols)
    count, species_at = symbols["wPartyCount"][1], symbols["wPartySpecies"][1]
    mon_at, ot_at = symbols["wPartyMon1"][1], symbols["wPartyMonOT"][1]
    nick_at = symbols["wPartyMonNicks"][1]
    player = bytes(m[symbols["wPlayerName"][1]:symbols["wPlayerName"][1] + NAME_BYTES])
    player_id = bytes(m[symbols["wPlayerID"][1]:symbols["wPlayerID"][1] + 2])
    for slot, mon in enumerate(party):
        species = species_ids.get(mon["name"]) or m[mon_at + slot * MON_BYTES] or species_ids["PIKACHU"]
        base = _base(rom, symbols, species)
        level = mon["level"]
        struct = bytearray(MON_BYTES)
        struct[0] = species
        struct[1:3] = mon["hp"].to_bytes(2, "big")
        struct[3] = level
        struct[4] = STATUS.get(mon["status"] or "", 0)
        struct[5], struct[6], struct[7] = base[6], base[7], base[8]
        moves = [mv for mv in base[15:19]]
        struct[8:12] = bytes(moves)
        struct[12:14] = player_id
        struct[14:17] = _exp(base[19], level).to_bytes(3, "big")
        struct[27:29] = bytes([DV << 4 | DV, DV << 4 | DV])
        struct[29:33] = bytes(_pp(rom, symbols, mv) for mv in moves)
        struct[33] = level
        struct[34:36] = mon["max_hp"].to_bytes(2, "big")
        for k, stat in enumerate(base[2:6]):
            value = (stat + DV) * 2 * level // 100 + 5
            struct[36 + 2 * k:38 + 2 * k] = value.to_bytes(2, "big")
        for i, byte in enumerate(struct):
            m[mon_at + slot * MON_BYTES + i] = byte
        for i, byte in enumerate(_encode(mon["name"])):
            m[nick_at + slot * NAME_BYTES + i] = byte
        for i, byte in enumerate(player):
            m[ot_at + slot * NAME_BYTES + i] = byte
        m[species_at + slot] = species
    m[count] = len(party)
    m[species_at + len(party)] = 0xFF
    return {"moves": "the species' starting moves", "dvs": DV, "stat_exp": 0,
            "stats": "from base stats, DV 8", "experience": "the level's threshold"}


def set_field_moves(pyboy, rom: bytes, symbols, slot: int, names: list[str]) -> None:
    """Give party member `slot` the field moves its submenu listed, in that
    order, in its first move slots, with full PP. Its other moves fill the
    rest, less any field move the submenu did not list."""
    m = pyboy.memory
    ids = moves_by_name(rom, symbols)
    field = {ids[n] for n in FIELD_MOVES}
    at = symbols["wPartyMon1"][1] + slot * MON_BYTES
    rest = [mv for mv in m[at + 8:at + 12] if mv and mv not in field]
    moves = ([ids[n] for n in names] + rest + [0] * 4)[:4]
    for i, mv in enumerate(moves):
        m[at + 8 + i], m[at + 29 + i] = mv, _pp(rom, symbols, mv)


def set_moves(pyboy, rom: bytes, symbols, slot: int, names: list[str],
              pp: dict[int, int] | None = None) -> None:
    """Give party member `slot` the moves a battle's menu listed, in order;
    PP as shown for the moves in `pp` ({move index: PP left}), full for the
    rest."""
    m = pyboy.memory
    ids = moves_by_name(rom, symbols)
    at = symbols["wPartyMon1"][1] + slot * MON_BYTES
    moves = ([ids[n] for n in names] + [0] * 4)[:4]
    for i, mv in enumerate(moves):
        m[at + 8 + i] = mv
        m[at + 29 + i] = (pp or {}).get(i, _pp(rom, symbols, mv)) if mv else 0


def set_bag(pyboy, rom: bytes, symbols, items: list[tuple[str, int]]) -> None:
    """Put `items` ((name, quantity), as `poke.screens.bag_screen` reads
    them) first in the bag, in order, then whatever else it held."""
    for address, value in bag_writes(pyboy.memory, rom, symbols, items, always=True):
        pyboy.memory[address] = value


def switch_writes(memory, symbols, a: int, b: int) -> list[tuple[int, int]]:
    """[(address, value)] that swap party members `a` and `b` as the party
    menu's SWITCH does: their species, data, OT names and nicknames. Only
    bytes that change."""
    out = []
    for name, size in (("wPartySpecies", 1), ("wPartyMon1", MON_BYTES),
                       ("wPartyMonOT", NAME_BYTES), ("wPartyMonNicks", NAME_BYTES)):
        start = symbols[name][1]
        for i in range(size):
            x, y = start + a * size + i, start + b * size + i
            out += [(x, int(memory[y])), (y, int(memory[x]))]
    return [(address, value) for address, value in out if int(memory[address]) != value]


def deposit_writes(memory, symbols, keep: int) -> list[tuple[int, int]]:
    """[(address, value)] that leave the party its first `keep` members and
    put the others, in order, at the end of the current box as the PC's
    DEPOSIT does (`_MoveMon`): their first 33 bytes with the box level their
    level, their OT names and nicknames. A full box takes no more. Only
    bytes that change."""
    count_at, species_at = symbols["wPartyCount"][1], symbols["wPartySpecies"][1]
    box_at, box_species = symbols["wBoxCount"][1], symbols["wBoxSpecies"][1]
    count, box = min(int(memory[count_at]), 6), int(memory[box_at])
    if keep >= count:
        return []
    out = []
    for k in range(keep, count):
        if box >= MONS_PER_BOX:
            break
        mon, to = symbols["wPartyMon1"][1] + MON_BYTES * k, symbols["wBoxMon1"][1] + BOX_MON_BYTES * box
        out += [(to + i, int(memory[mon + i])) for i in range(BOX_MON_BYTES)]
        out.append((to + 3, int(memory[mon + 33])))
        for party, boxed in (("wPartyMonOT", "wBoxMonOT"), ("wPartyMonNicks", "wBoxMonNicks")):
            out += [(symbols[boxed][1] + NAME_BYTES * box + i,
                     int(memory[symbols[party][1] + NAME_BYTES * k + i])) for i in range(NAME_BYTES)]
        out.append((box_species + box, int(memory[species_at + k])))
        box += 1
    out += [(box_at, box), (box_species + box, 0xFF), (count_at, keep), (species_at + keep, 0xFF)]
    return [(address, value) for address, value in dict(out).items() if int(memory[address]) != value]


def withdraw_writes(memory, rom: bytes, symbols, j: int) -> list[tuple[int, int]]:
    """[(address, value)] that move member `j` of the current box to the
    party's end as the PC's WITHDRAW does (`_MoveMon`): its 33 bytes, its
    level the box level, its max HP and stats from its DVs and stat exp,
    its OT name and nickname; the box closes up behind it. None where the
    party is full or the box has no member `j`. Only bytes that change."""
    count_at, species_at = symbols["wPartyCount"][1], symbols["wPartySpecies"][1]
    box_at, box_species = symbols["wBoxCount"][1], symbols["wBoxSpecies"][1]
    count, box = int(memory[count_at]), min(int(memory[box_at]), MONS_PER_BOX)
    if count >= 6 or j >= box:
        return []
    boxed = symbols["wBoxMon1"][1] + BOX_MON_BYTES * j
    mon = symbols["wPartyMon1"][1] + MON_BYTES * count
    out = [(mon + i, int(memory[boxed + i])) for i in range(BOX_MON_BYTES)]
    level, base = int(memory[boxed + 3]), _base(rom, symbols, int(memory[boxed]))
    word = lambda at: int(memory[at]) << 8 | int(memory[at + 1])     # noqa: E731
    dvs = (int(memory[boxed + 27]) >> 4, int(memory[boxed + 27]) & 15,
           int(memory[boxed + 28]) >> 4, int(memory[boxed + 28]) & 15)
    hp_dv = sum((dv & 1) << (3 - k) for k, dv in enumerate(dvs))
    stats = [_stat(base[1], hp_dv, word(boxed + 17), level, hp=True)]
    stats += [_stat(base[2 + k], dvs[k], word(boxed + 19 + 2 * k), level) for k in range(4)]
    out.append((mon + 33, level))
    for k, value in enumerate(stats):
        out += [(mon + 34 + 2 * k, value >> 8), (mon + 35 + 2 * k, value & 255)]
    for party, boxed_names in (("wPartyMonOT", "wBoxMonOT"), ("wPartyMonNicks", "wBoxMonNicks")):
        out += [(symbols[party][1] + NAME_BYTES * count + i,
                 int(memory[symbols[boxed_names][1] + NAME_BYTES * j + i])) for i in range(NAME_BYTES)]
    out += [(species_at + count, int(memory[box_species + j])), (species_at + count + 1, 0xFF),
            (count_at, count + 1)]
    for k in range(j, box - 1):                     # the box closes up
        for name, size in (("wBoxMon1", BOX_MON_BYTES), ("wBoxMonOT", NAME_BYTES),
                           ("wBoxMonNicks", NAME_BYTES)):
            start = symbols[name][1]
            out += [(start + size * k + i, int(memory[start + size * (k + 1) + i])) for i in range(size)]
        out.append((box_species + k, int(memory[box_species + k + 1])))
    out += [(box_species + box - 1, 0xFF), (box_at, box - 1)]
    return [(address, value) for address, value in dict(out).items() if int(memory[address]) != value]


def bag_writes(memory, rom: bytes, symbols, items: list[tuple[str, int]],
               always: bool = False, box: bool = False) -> list[tuple[int, int]]:
    """[(address, value)] that put `items` ((name, quantity), as
    `poke.screens.bag_screen` reads them) first in the bag, in order, then
    whatever else it held; none where the bag starts with them already
    (unless `always`). Where the bag holds them, in that order, further
    down -- a list scrolled down it (414,600) -- only the quantities that
    differ. Where they end with ("CANCEL", 0), the list's end shown, the
    bag holds nothing after them (666,054): what it held above them, where
    it holds them (or the most of the first of them), kept. With `box`, the
    PC's item box (50 at most) the same way: a list its WITHDRAW shows
    (1,177,512)."""
    ids = items_by_name(rom, symbols)
    if box:
        count, at, room = symbols["wNumBoxItems"][1], symbols["wBoxItems"][1], 50
    else:
        count, at, room = symbols["wNumBagItems"][1], symbols["wBagItems"][1], 20
    held = [(int(memory[at + 2 * i]), int(memory[at + 2 * i + 1]))
            for i in range(min(int(memory[count]), room))]
    ended = bool(items) and items[-1][0] == "CANCEL"
    shown = [(ids[n], q) for n, q in items if n in ids]
    if ended and shown:
        kinds = [item for item, _ in shown]
        # Where it holds them; else where it holds the most of the first of
        # them (1,058,953: the video's ends HM04, RARE CANDY, picked up in a
        # cut; the emulator's ends at HM04 -- all above it kept).
        above = next((held[:k] for j in range(len(shown), 0, -1)
                      for k in range(len(held) - j + 1)
                      if [item for item, _ in held[k:k + j]] == kinds[:j]), [])
        bag = (above + shown)[:room]
        if bag == held and not always:
            return []
        out = [(at + 2 * i + k, value) for i, pair in enumerate(bag) for k, value in enumerate(pair)]
        return out + [(at + 2 * len(bag), 0xFF), (count, len(bag))]
    if not always and held[:len(shown)] == shown:
        return []
    kinds = [item for item, _ in shown]
    for k in range(len(held) - len(shown) + 1) if shown and not always else ():
        if [item for item, _ in held[k:k + len(shown)]] == kinds:
            return [(at + 2 * (k + j) + 1, q) for j, (_, q) in enumerate(shown)
                    if held[k + j][1] != q]
    # What it holds between two the list shows next to each other, held in
    # that order, was put away in a cut (1,337,740: HM02 between SUPER REPEL
    # and HYPER POTION, the video's list goes from one to the other): into
    # the PC's item box, not moved below (1,359,509: a kind too many, no
    # room for TM47). Where it holds any two of them the other way round,
    # the list was reordered: nothing put away.
    where = {item: k for k, (item, _) in enumerate(held)}
    order = [where[item] for item in kinds if item in where]
    away = []
    if not box and order == sorted(order):
        for (first, _), (then, _) in zip(shown, shown[1:]):
            if first in where and then in where and where[first] < where[then]:
                away += [pair for pair in held[where[first] + 1:where[then]]
                         if pair[0] not in kinds and pair not in away]
    rest = [(item, q) for item, q in held if item not in {i for i, _ in shown} and (item, q) not in away]
    bag = (shown + rest)[:room]
    out = [(at + 2 * i + k, value) for i, pair in enumerate(bag) for k, value in enumerate(pair)]
    out += [(at + 2 * len(bag), 0xFF), (count, len(bag))]
    if away:
        out += _put_away(memory, symbols, away)
    return out


def _put_away(memory, symbols, items: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """[(address, value)] that add `items` ((id, quantity)) to the PC's item
    box (50 kinds at most), each onto its stack where it holds one."""
    count, at = symbols["wNumBoxItems"][1], symbols["wBoxItems"][1]
    stored = [[int(memory[at + 2 * i]), int(memory[at + 2 * i + 1])]
              for i in range(min(int(memory[count]), 50))]
    for item, q in items:
        same = next((pair for pair in stored if pair[0] == item), None)
        if same is not None:
            same[1] = min(same[1] + q, 99)
        elif len(stored) < 50:
            stored.append([item, q])
    out = [(at + 2 * i + k, value) for i, pair in enumerate(stored) for k, value in enumerate(pair)]
    return out + [(at + 2 * len(stored), 0xFF), (count, len(stored))]


def moves_writes(memory, rom: bytes, symbols, slot: int, names: list[str]
                 ) -> list[tuple[int, int]]:
    """[(address, value)] that give party member `slot` the moves a battle's
    menu lists, in its order: each with the PP it has, full PP for a move
    it does not know; in a battle with it out, the battle's copy too. []
    where they are so already (107,946: the video's NIDORAN♀ lists
    SCRATCH first, where a cut's write put it in an empty slot)."""
    ids = moves_by_name(rom, symbols)
    mon = symbols["wPartyMon1"][1] + slot * MON_BYTES
    moves = ([ids[n] for n in names] + [0] * 4)[:4]
    known = {int(memory[mon + 8 + k]): int(memory[mon + 29 + k]) for k in range(4)}
    if [int(memory[mon + 8 + k]) for k in range(4)] == moves:
        return []
    pp = [known.get(mv, _pp(rom, symbols, mv)) if mv else 0 for mv in moves]
    out = [(mon + 8 + k, mv) for k, mv in enumerate(moves)]
    out += [(mon + 29 + k, p) for k, p in enumerate(pp)]
    if memory[symbols["wIsInBattle"][1]] and memory[symbols["wPlayerMonNumber"][1]] == slot:
        out += [(symbols["wBattleMonMoves"][1] + k, mv) for k, mv in enumerate(moves)]
        out += [(symbols["wBattleMonPP"][1] + k, p) for k, p in enumerate(pp)]
    return out


def money_writes(memory, symbols, money: int) -> list[tuple[int, int]]:
    """[(address, value)] that make the player's money (wPlayerMoney, three
    bytes of BCD) `money`; [] where it is that already. What a cut bought
    the video's player is not paid for by the writes that add it
    (97,541: ¥655 in the video, the emulator's ¥3555)."""
    at = symbols["wPlayerMoney"][1]
    digits = f"{money:06d}"
    bcd = [int(digits[2 * k]) << 4 | int(digits[2 * k + 1]) for k in range(3)]
    if [int(memory[at + k]) for k in range(3)] == bcd:
        return []
    return [(at + k, value) for k, value in enumerate(bcd)]


def learnset(rom: bytes, symbols, species: int) -> list[tuple[int, int]]:
    """[(level, move)] the species learns by levelling up, from
    EvosMovesPointerTable: its evolutions first (EVOLVE_ITEM entries are four
    bytes, the others three), up to a 0; then (level, move) pairs up to a 0."""
    bank, table = symbols["EvosMovesPointerTable"]
    at = _offset(bank, table) + 2 * (species - 1)
    at = _offset(bank, rom[at] | rom[at + 1] << 8)
    while rom[at]:
        at += 4 if rom[at] == 2 else 3
    at += 1
    out = []
    while rom[at]:
        out.append((rom[at], rom[at + 1]))
        at += 2
    return out


def evolutions(rom: bytes, symbols, species: int) -> list[int]:
    """The species `species` evolves to, by level, stone or trade, and on
    from them: EvosMovesPointerTable's entries (EVOLVE_ITEM four bytes, the
    others three, the species last)."""
    bank, table = symbols["EvosMovesPointerTable"]
    out, todo = [], [species]
    while todo:
        at = _offset(bank, table) + 2 * (todo.pop() - 1)
        at = _offset(bank, rom[at] | rom[at + 1] << 8)
        while rom[at]:
            size = 4 if rom[at] == 2 else 3
            into = rom[at + size - 1]
            if into not in out:
                out.append(into)
                todo.append(into)
            at += size
    return out


def species_name(rom: bytes, symbols, species: int) -> str:
    start = _offset(*symbols["MonsterNames"]) + 10 * (species - 1)
    return _decode(rom[start:start + 10])


def evolve_writes(memory, rom: bytes, symbols, slot: int, species: int) -> list[tuple[int, int]]:
    """[(address, value)] that evolve party member `slot` to `species`, as
    the game's evolution does where a cut in the video hid it: the species
    in the party list and the member's data, its types, its name where it
    was its species' name, and the POKéDEX's seen and owned. Its level and
    stats are left to `level_writes`."""
    mon = symbols["wPartyMon1"][1] + slot * MON_BYTES
    nick = symbols["wPartyMonNicks"][1] + slot * NAME_BYTES
    base = _base(rom, symbols, species)
    out = [(symbols["wPartySpecies"][1] + slot, species), (mon, species),
           (mon + 5, base[6]), (mon + 6, base[7])]
    if _decode(bytes(int(memory[nick + i]) for i in range(NAME_BYTES))) == species_name(
            rom, symbols, int(memory[mon])):
        out += [(nick + i, byte) for i, byte in enumerate(_encode(species_name(rom, symbols, species)))]
    dex = base[0] - 1
    for name in ("wPokedexSeen", "wPokedexOwned"):
        at = symbols[name][1] + dex // 8
        out.append((at, int(memory[at]) | 1 << dex % 8))
    return out


def _stat(base: int, dv: int, stat_exp: int, level: int, hp: bool = False) -> int:
    """Gen 1's CalcStat: ((base + DV) * 2 + ceil(sqrt(stat exp)) / 4) * level
    / 100, plus 5, or the level plus 10 for HP."""
    root = 0
    while root * root < stat_exp and root < 255:
        root += 1
    return ((base + dv) * 2 + root // 4) * level // 100 + (level + 10 if hp else 5)


def level_writes(memory, rom: bytes, symbols, slot: int, level: int, hp: int | None,
                 max_hp: int | None) -> list[tuple[int, int]]:
    """[(address, value)] that bring party member `slot` to `level`, with
    the HP a screen shows: what a cut in the video left of grinding. Its
    DVs and stat experience are kept; its other stats follow from them,
    its EXP is moved into the level's range, and moves the species learns
    on the way go into empty slots with full PP -- as the game's level-ups
    would have done. In a battle, the battle's copy of the member too.
    Where no HP is shown (None: a TM's menu, 414,683), the max HP follows
    the HP DV and stat exp too, and the HP gains what it gained."""
    mon = symbols["wPartyMon1"][1] + slot * MON_BYTES
    old, base = int(memory[mon + 33]), _base(rom, symbols, int(memory[mon]))
    word = lambda at: int(memory[at]) << 8 | int(memory[at + 1])     # noqa: E731
    dvs = (int(memory[mon + 27]) >> 4, int(memory[mon + 27]) & 15,
           int(memory[mon + 28]) >> 4, int(memory[mon + 28]) & 15)
    stats = [_stat(base[2 + k], dvs[k], word(mon + 19 + 2 * k), level) for k in range(4)]
    if max_hp is None:
        hp_dv = sum((dv & 1) << (3 - k) for k, dv in enumerate(dvs))
        max_hp = _stat(base[1], hp_dv, word(mon + 17), level, hp=True)
    if hp is None:
        hp = min(max(word(mon + 1) + max_hp - word(mon + 34), 0), max_hp)
    exp = int(memory[mon + 14]) << 16 | word(mon + 15)
    exp = min(max(exp, _exp(base[19], level)), _exp(base[19], level + 1) - 1)
    out = [(mon + 1, hp >> 8), (mon + 2, hp & 255), (mon + 3, level), (mon + 33, level),
           (mon + 34, max_hp >> 8), (mon + 35, max_hp & 255),
           (mon + 14, exp >> 16), (mon + 15, exp >> 8 & 255), (mon + 16, exp & 255)]
    for k, value in enumerate(stats):
        out += [(mon + 36 + 2 * k, value >> 8), (mon + 37 + 2 * k, value & 255)]
    moves = [int(memory[mon + 8 + k]) for k in range(4)]
    learned = []
    for at_level, move in learnset(rom, symbols, int(memory[mon])):
        if old < at_level <= level and move not in moves and 0 in moves:
            k = moves.index(0)
            moves[k] = move
            learned.append(k)
            out += [(mon + 8 + k, move), (mon + 29 + k, _pp(rom, symbols, move))]
    if memory[symbols["wIsInBattle"][1]] and memory[symbols["wPlayerMonNumber"][1]] == slot:
        party = dict(out)
        for offset, name, size in ((1, "wBattleMonHP", 2), (33, "wBattleMonLevel", 1),
                                   (34, "wBattleMonMaxHP", 2), (36, "wBattleMonAttack", 8)):
            out += [(symbols[name][1] + i, party[mon + offset + i]) for i in range(size)]
        for k in learned:
            out += [(symbols["wBattleMonMoves"][1] + k, moves[k]),
                    (symbols["wBattleMonPP"][1] + k, _pp(rom, symbols, moves[k]))]
    return out


def _least_stat_exp(base: int, dv: int, stat_exp: int, level: int, shown: int,
                    hp: bool = False) -> int | None:
    """The least stat experience, no less than `stat_exp`, that gives the
    stat `shown` at `level`; None if none does (another DV, say)."""
    root = 0
    while root * root < stat_exp and root < 255:
        root += 1
    for r in range(root, 256):
        value = _stat(base, dv, max(stat_exp, (r - 1) ** 2 + 1 if r else 0), level, hp)
        if value == shown:
            return max(stat_exp, (r - 1) ** 2 + 1 if r else 0)
        if value > shown:
            return None
    return None


def levelup_writes(memory, rom: bytes, symbols, slot: int, level: int, max_hp: int | None,
                   stats: dict | None = None) -> list[tuple[int, int]]:
    """[(address, value)] for a level-up the video shows and the emulator's
    member would not make: what a cut in the video took of grinding. EXP is
    raised to the level's least, if below it; each stat shown (max HP in the
    box after it, `None` where none shows it, the others in the window
    "grew to level N!" lists) gets
    the least stat experience, no less than the member's, that gives it with
    its DVs -- or, where no stat experience gives every stat shown with
    them, with the fewest DVs changed that let it, then the least stat
    experience added, then the nearest (141,844: PIDGEY's HP DV of 15, a
    switch's write, makes 44 at :L16 where the video's shows 41); in a
    battle, the battle's copy of the DVs too. The game's own level-up then
    makes the stats, HP and moves."""
    mon = symbols["wPartyMon1"][1] + slot * MON_BYTES
    base = _base(rom, symbols, int(memory[mon]))
    word = lambda at: int(memory[at]) << 8 | int(memory[at + 1])     # noqa: E731
    old = (int(memory[mon + 27]) >> 4, int(memory[mon + 27]) & 15,
           int(memory[mon + 28]) >> 4, int(memory[mon + 28]) & 15)
    out = []
    exp = int(memory[mon + 14]) << 16 | word(mon + 15)
    least = _exp(base[19], level)
    if exp < least:
        out += [(mon + 14, least >> 16), (mon + 15, least >> 8 & 255), (mon + 16, least & 255)]
    shown = {**({} if max_hp is None else {"hp": max_hp}), **(stats or {})}
    names = ("hp", "attack", "defense", "speed", "special")
    have = [word(mon + 17 + 2 * k) for k in range(5)]
    # The stat exp each stat needs with each DV: its own where not shown.
    needs = [[_least_stat_exp(base[1 + k], d, have[k], level, shown[name], k == 0)
              if name in shown else have[k] for d in range(16)] for k, name in enumerate(names)]

    def plan(d):
        hp = (d[0] & 1) << 3 | (d[1] & 1) << 2 | (d[2] & 1) << 1 | d[3] & 1
        return [needs[0][hp]] + [needs[1 + k][d[k]] for k in range(4)]

    dvs = old
    if None in plan(old):
        fits = [d for d in itertools.product(range(16), repeat=4) if None not in plan(d)]
        if fits:
            dvs = min(fits, key=lambda d: (sum(a != b for a, b in zip(d, old)),
                                           sum(n - h for n, h in zip(plan(d), have)),
                                           sum(abs(a - b) for a, b in zip(d, old))))
    if dvs != old:
        pair = (dvs[0] << 4 | dvs[1], dvs[2] << 4 | dvs[3])
        out += [(mon + 27, pair[0]), (mon + 28, pair[1])]
        if memory[symbols["wIsInBattle"][1]] and memory[symbols["wPlayerMonNumber"][1]] == slot:
            out += [(symbols["wBattleMonDVs"][1] + i, pair[i]) for i in range(2)]
    for k, need in enumerate(plan(dvs)):
        if need is not None and need != have[k]:
            at = mon + 17 + 2 * k
            out += [(at, need >> 8), (at + 1, need & 255)]
    return out


def window_writes(memory, rom: bytes, symbols, slot: int, stats: dict) -> list[tuple[int, int]]:
    """[(address, value)] for a level-up window ("grew to level N!") whose
    stats the emulator's member, at that level already, does not have: its
    DVs, random when it was caught, are not the video's (85,864: NIDORAN♀'s
    SPECIAL 8, the emulator's 7). Each stat shown gets a DV that gives it
    with the member's stat experience: of those, the fewest changed and
    nearest its own that keep its max HP (the HP DV is the others' low
    bits), else that change it -- unless the least stat experience more
    than its own gives them with its DVs, then that (878,483).
    The DVs (or stat experience) and the stats shown are written, max HP and HP where they move;
    in a battle, the battle's copy of the member too. [] where the member
    has them already, or no DV gives one."""
    mon = symbols["wPartyMon1"][1] + slot * MON_BYTES
    base, level = _base(rom, symbols, int(memory[mon])), int(memory[mon + 33])
    word = lambda at: int(memory[at]) << 8 | int(memory[at + 1])     # noqa: E731
    names = ("attack", "defense", "speed", "special")
    dvs = (int(memory[mon + 27]) >> 4, int(memory[mon + 27]) & 15,
           int(memory[mon + 28]) >> 4, int(memory[mon + 28]) & 15)
    if all(word(mon + 36 + 2 * k) == stats[name] for k, name in enumerate(names) if name in stats):
        return []
    max_hp = lambda d: _stat(base[1], (d[0] & 1) << 3 | (d[1] & 1) << 2 | (d[2] & 1) << 1  # noqa: E731
                             | d[3] & 1, word(mon + 17), level, hp=True)
    choices = []
    for k, name in enumerate(names):
        choices.append([d for d in range(16) if name not in stats and d == dvs[k] or name in stats
                        and _stat(base[2 + k], d, word(mon + 19 + 2 * k), level) == stats[name]])
    new = min(itertools.product(*choices), key=lambda d: (
        max_hp(d) != word(mon + 34), sum(a != b for a, b in zip(d, dvs)),
        sum(abs(a - b) for a, b in zip(d, dvs))), default=None)
    # Where no DVs show them with its max HP, the least stat exp more that
    # does with its own, if any: the video's member fought more (878,483:
    # WARTORTLE's DEFENSE 68 and SPECIAL 62 at :L35, the emulator's 66 and
    # 61; a SPECIAL DV that shows 62 makes max HP 100, the video's 99).
    exps = [_least_stat_exp(base[2 + k], dvs[k], word(mon + 19 + 2 * k), level, stats[name])
            if name in stats else word(mon + 19 + 2 * k) for k, name in enumerate(names)]
    if (new is None or max_hp(new) != word(mon + 34)) and None not in exps:
        new, out = dvs, []
        for k, need in enumerate(exps):
            if need != word(mon + 19 + 2 * k):
                out += [(mon + 19 + 2 * k, need >> 8), (mon + 20 + 2 * k, need & 255)]
    elif new is None:
        return []
    else:
        out = [(mon + 27, new[0] << 4 | new[1]), (mon + 28, new[2] << 4 | new[3])]
    for k, name in enumerate(names):
        if name in stats:
            out += [(mon + 36 + 2 * k, stats[name] >> 8), (mon + 37 + 2 * k, stats[name] & 255)]
    copies = [(27, "wBattleMonDVs", 2), (36, "wBattleMonAttack", 8)]
    if max_hp(new) != word(mon + 34):
        hp = max(word(mon + 1) + max_hp(new) - word(mon + 34), 0)
        out += [(mon + 34, max_hp(new) >> 8), (mon + 35, max_hp(new) & 255),
                (mon + 1, hp >> 8), (mon + 2, hp & 255)]
        copies += [(1, "wBattleMonHP", 2), (34, "wBattleMonMaxHP", 2)]
    if memory[symbols["wIsInBattle"][1]] and memory[symbols["wPlayerMonNumber"][1]] == slot:
        party = dict(out)
        for offset, name, size in copies:
            out += [(symbols[name][1] + i, party.get(mon + offset + i, int(memory[mon + offset + i])))
                    for i in range(size)]
    return out
