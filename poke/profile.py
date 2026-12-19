"""The game the label-repair pipeline runs on, and its addresses.

Red's WRAM above $CF1A sits one byte above Yellow's, and some HRAM moved too
(hUILayoutFlags: Yellow $FFFA, Red $FFF6), so no address is written into the
pipeline as a literal: each comes from pret's symbol file for the game named
by POKE_GAME ("yellow", the default, or "red"). Worker processes inherit the
variable, so module-level constants built from `addr` hold in them too.

    RANDOM = ((addr("hRandomAdd"), range(256)), ...)
    DAMAGE = addr("wDamage", 1)          # wDamage's low byte

A symbol the active game lacks raises at import, naming it. What is not a
symbol (the ROM's file name, whether a Pikachu follows the player) is in
`_GAMES`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from poke.symbols import load

SYM_DIR = Path(__file__).resolve().parent.parent / "data" / "sym"

_GAMES = {
    "yellow": {
        "sym": "pokeyellow.sym",
        "rom": "pokeyellow.gbc",
        "has_pikachu": True,
        # VBlank's `call Random` returns here, VBlank + this (0x1E2B).
        "vblank_random_return": 0x46,
    },
    "red": {
        "sym": "pokered.sym",
        "rom": "pokered.gb",
        "has_pikachu": False,
        # 0x2061: read off the ROM (`call Random` at VBlank + 0x3A).
        "vblank_random_return": 0x3D,
    },
}


def game_from_env() -> str:
    return os.environ.get("POKE_GAME", "yellow")


@dataclass
class Profile:
    game: str
    sym_path: Path
    rom: str
    has_pikachu: bool
    vblank_random_return: int
    symbols: dict[str, tuple[int, int]]
    #: Every symbol looked up, in order: what scripts/check_profile.py prints.
    used: dict[str, tuple[int, int]] = field(default_factory=dict)

    def bank_addr(self, name: str, offset: int = 0) -> tuple[int, int]:
        """(bank, address + offset) of `name`; a ROM routine's bank matters."""
        try:
            bank, address = self.symbols[name]
        except KeyError:
            raise KeyError(f"symbol {name!r} is not in {self.sym_path.name} "
                           f"(POKE_GAME={self.game})") from None
        self.used.setdefault(name, (bank, address))
        return bank, address + offset

    def addr(self, name: str, offset: int = 0) -> int:
        """`name`'s address, plus `offset` for a byte inside it."""
        return self.bank_addr(name, offset)[1]


def load_profile(game: str) -> Profile:
    if game not in _GAMES:
        raise ValueError(f"unknown POKE_GAME {game!r}; known: {', '.join(sorted(_GAMES))}")
    spec = _GAMES[game]
    path = SYM_DIR / spec["sym"]
    return Profile(game=game, sym_path=path, rom=spec["rom"], has_pikachu=spec["has_pikachu"],
                   vblank_random_return=spec["vblank_random_return"], symbols=load(path))


GAME = game_from_env()
PROFILE = load_profile(GAME)
SYM_PATH = PROFILE.sym_path
ROM = PROFILE.rom
HAS_PIKACHU = PROFILE.has_pikachu
VBLANK_RANDOM_RETURN_OFFSET = PROFILE.vblank_random_return
addr = PROFILE.addr
bank_addr = PROFILE.bank_addr
