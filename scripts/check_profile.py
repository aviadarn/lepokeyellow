"""Check the active game profile (POKE_GAME, see poke/profile.py).

Prints every symbol the label-repair pipeline looks up with its address,
checks the routine addresses the replayer hooks land on the code they expect,
and boots the profile's ROM in PyBoy for a few hundred frames with no input.

  POKE_GAME=red uv run python -m scripts.check_profile
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from poke import profile

ROOT = Path(__file__).resolve().parent.parent


def _rom_offset(bank: int, address: int) -> int:
    return address if address < 0x4000 else bank * 0x4000 + (address - 0x4000)


def check_hooks(rom: bytes) -> list[str]:
    """Problems with the routine addresses sync_opening hooks, [] if none."""
    from scripts import sync_opening as so

    add, sub = profile.addr("hRandomAdd"), profile.addr("hRandomSub")
    bank, random_ = profile.bank_addr("Random_")
    at = lambda b, a, n: rom[_rom_offset(b, a):_rom_offset(b, a) + n]   # noqa: E731
    expect = {
        # adc b / ldh [hRandomAdd], a ; sbc b / ldh [hRandomSub], a
        "RANDOM_WINDOWS[hRandomAdd]": (at(bank, so.RANDOM_WINDOWS[add][0], 3), bytes([0x88, 0xE0, add & 0xFF])),
        "RANDOM_WINDOWS[hRandomSub]": (at(bank, so.RANDOM_WINDOWS[sub][0], 3), bytes([0x98, 0xE0, sub & 0xFF])),
        # Random's farcall returns onto ldh a, [hRandomAdd]
        "RANDOM_RESUME": (at(*so.RANDOM_RESUME, 2), bytes([0xF0, add & 0xFF])),
        # the VBlank handler's call Random
        "VBLANK_RANDOM_RETURN": (at(0, so.VBLANK_RANDOM_RETURN - 3, 3),
                                 bytes([0xCD, so.RANDOM_ENTRY[1] & 0xFF, so.RANDOM_ENTRY[1] >> 8])),
        # TryDoWildEncounter.CanEncounter + 1: ldh a, [hRandomAdd]
        "ENCOUNTER_READ": (at(*so.ENCOUNTER_READ, 2), bytes([0xF0, add & 0xFF])),
    }
    assert so.RANDOM_BANK == bank and random_
    return [f"{name}: ROM has {got.hex()}, expected {want.hex()}"
            for name, (got, want) in expect.items() if got != want]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frames", type=int, default=600)
    args = parser.parse_args()

    # Importing the pipeline resolves every address it uses.
    import poke.ram  # noqa: F401
    import scripts.repair_labels  # noqa: F401
    import scripts.rng_sync  # noqa: F401
    import scripts.sync_opening  # noqa: F401

    print(f"POKE_GAME={profile.GAME}  sym={profile.SYM_PATH}  rom={profile.ROM}  "
          f"has_pikachu={profile.HAS_PIKACHU}")
    for name, (bank, address) in sorted(profile.PROFILE.used.items(), key=lambda kv: kv[1]):
        print(f"  {bank:02X}:{address:04X}  {name}")
    print(f"{len(profile.PROFILE.used)} symbols")

    rom_path = ROOT / profile.ROM
    if not rom_path.exists():
        print(f"no ROM at {rom_path}: hooks and boot not checked")
        return 1
    from poke.games import resolve

    resolve(rom_path, profile.GAME)       # refuses another version's ROM
    problems = check_hooks(rom_path.read_bytes())
    for problem in problems:
        print("HOOK", problem)
    if not problems:
        print("hooks: every routine address lands on the code it expects")

    import io

    from pyboy import PyBoy

    from poke.env import SRAM_BYTES

    pyboy = PyBoy(str(rom_path), window="null", ram_file=io.BytesIO(bytes(SRAM_BYTES)))
    try:
        for _ in range(args.frames):
            pyboy.tick(1, False)
        print(f"booted {rom_path.name}: {args.frames} frames, "
              f"PC {pyboy.register_file.PC:04X}, hLoadedROMBank "
              f"{pyboy.memory[profile.addr('hLoadedROMBank')]:02X}")
    finally:
        pyboy.stop(save=False)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
