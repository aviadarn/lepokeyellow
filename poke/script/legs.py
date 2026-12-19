"""Legs of the scripted player: the stretch between two consecutive quiet
states, with the state it ends in (target) and what kind of stretch it is."""

from __future__ import annotations

from poke.profile import addr
from poke.symbols import load as load_symbols

# pret item_constants (Yellow = Red ids); poke.symbols.constants() carries no
# item constants, so these are written out. OAKS_PARCEL = 0x46 matches poke.flags.
ITEM_IDS = {"TOWN_MAP": 0x05, "BICYCLE": 0x06, "OLD_AMBER": 0x1F, "DOME_FOSSIL": 0x29,
            "HELIX_FOSSIL": 0x2A, "SECRET_KEY": 0x2B, "BIKE_VOUCHER": 0x2D, "CARD_KEY": 0x30,
            "S_S_TICKET": 0x3F, "GOLD_TEETH": 0x40, "COIN_CASE": 0x45, "OAKS_PARCEL": 0x46,
            "SILPH_SCOPE": 0x48, "POKE_FLUTE": 0x49, "LIFT_KEY": 0x4A,
            "HM01": 0xC4, "HM02": 0xC5, "HM03": 0xC6, "HM04": 0xC7, "HM05": 0xC8}
KEY_ITEMS = frozenset(ITEM_IDS.values())
BAG_CAPACITY = 20


def _next_symbol(name: str) -> int:
    """Address of the first symbol after `name` (a block's end)."""
    start = addr(name)
    return min(a for bank, a in load_symbols().values() if bank == 0 and a > start)


EVENT_FLAG_BYTES = _next_symbol("wEventFlags") - addr("wEventFlags")


def _span(first: str, end: int) -> range:
    return range(addr(first), end)


def _watched() -> frozenset[int]:
    """Addresses a write to which changes party, bag or position."""
    spans = [_span("wPartyCount", addr("wPartyMonNicksEnd")),
             _span("wNumBagItems", _next_symbol("wBagItems")),
             _span("wCurMap", addr("wCurMap") + 1),
             _span("wCurrentTileBlockMapViewPointer", addr("wCurrentTileBlockMapViewPointer") + 2),
             _span("wYCoord", addr("wXBlockCoord") + 1)]
    return frozenset(a for s in spans for a in s)


def leg_class(writes, hp_trace) -> str:
    """"cut": a write to party, bag or position, or any shift (address < 0 but
    the draw marker -2 is no state change either way: only -1 shifts); the
    script cannot reproduce it. "blackout": every party member at 0 HP on
    some frame. Else "play" (RNG bytes, battle stats...).

    writes: (frame, address, value) rows of the interval. hp_trace:
    (party_counts (n,), party_hps (n, 6)) over the interval's frames."""
    import numpy as np

    watched = _watched()
    for _, address, _ in writes:
        if address == -1 or address in watched:
            return "cut"
    counts, hps = (np.asarray(a) for a in hp_trace)
    if len(counts):
        slots = np.arange(hps.shape[1])[None, :] < counts[:, None]
        if np.any((counts > 0) & ~np.any((hps > 0) & slots, axis=1)):
            return "blackout"
    return "play"


def target_of(env) -> dict:
    """The state a leg ends in, as the script will compare against."""
    flags = bytes(env.read_ram_range(addr("wEventFlags"), addr("wEventFlags") + EVENT_FLAG_BYTES))
    base = addr("wNumBagItems")
    count = env.read_ram(base) or 0
    count = count if count <= BAG_CAPACITY else 0
    items = [env.read_ram(base + 1 + 2 * s) or 0 for s in range(count)]
    owned = bytes(env.read_ram_range(addr("wPokedexOwned"), _next_symbol("wPokedexOwned")))
    return {"map": env.read_ram(addr("wCurMap")) or 0, "y": env.read_ram(addr("wYCoord")) or 0,
            "x": env.read_ram(addr("wXCoord")) or 0, "facing": _facing(env),
            "event_flags": flags.hex(),
            "key_items": sorted({i for i in items if i in KEY_ITEMS}),
            "owned": sum(b.bit_count() for b in owned),
            "party": env.read_ram(addr("wPartyCount")) or 0}


def _facing(env) -> int:
    from poke.ram import facing
    try:
        return facing(env)
    except AttributeError:      # a fake env without .game
        return 0


def leg_writes(frames, writes, f0: int, f1: int):
    """The state_writes rows belonging to the leg f0 -> f1."""
    import numpy as np

    lo, hi = np.searchsorted(frames, [f0, f1], side="right")     # (f0, f1]
    return writes[lo:hi]
