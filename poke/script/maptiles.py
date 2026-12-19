"""Map squares read from the ROM: map headers, the tile each square shows,
ledges and wild-encounter squares.

A square is one step of the player, (map, y, x): 2x2 tiles, a quarter of a
4x4-tile block. The game tests a square by its lower-left tile: the player's
own square is hlcoord 8, 9 (wTileMap + 9 * 20 + 8), the one in front
GetTileAndCoordsInFrontOfPlayer's 8, 11 / 8, 7 / 6, 9 / 10, 9 (down, up,
left, right). Everything comes out of the ROM through pret's symbols
(poke.profile), checked against the cartridge in tests/test_script_maptiles.py:

  header     MapHeaderBanks / MapHeaderPointers: the 10 bytes LoadMapHeader
             copies to wCurMapTileset..: tileset, height, width (blocks), block
             data, text, script pointers, connection flags.
  tileset    Tilesets: 12-byte entries -- bank, blocks, gfx and collision
             pointers, 3 counter tiles, grass tile, animations.
  ledges     LedgeTiles: rows of (facing, tile stood on, tile in front, D-pad
             input), 0xFF-terminated. HandleLedges (OVERWORLD tileset only)
             jumps the player over the square in front onto the one beyond.
             Ledge tiles are not in Overworld_Coll: no other way crosses them.
  encounters TryDoWildEncounter (Yellow): the square's lower-left tile is the
             tileset's grass tile (wGrassRate) or water $14 (wWaterRate); else
             any square of a map >= FIRST_INDOOR_MAP whose tileset is not
             FOREST (wGrassRate): cave floors.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

import numpy as np

HEADER_BYTES = 10
TILESET_BYTES = 12
BLOCK_TILES = 4                      # a block is 4x4 tiles, 2x2 squares
OVERWORLD, FOREST = 0, 3             # tileset ids
FIRST_INDOOR_MAP = 0x25              # TryDoWildEncounter: cp $25
WATER_TILE = 0x14
NUM_MAPS = 0xF8
#: pret SPRITE_FACING_* -> (dy, dx); the ledge rows use these facings
FACING_DELTA = {0x0: (1, 0), 0x4: (-1, 0), 0x8: (0, -1), 0xC: (0, 1)}


def _offset(bank: int, address: int) -> int:
    return address if address < 0x4000 else bank * 0x4000 + (address - 0x4000)


def _word(rom: bytes, at: int) -> int:
    return rom[at] | rom[at + 1] << 8


@cache
def _rom() -> bytes:
    from poke.profile import ROM

    return Path(ROM).read_bytes()


def _symbol(name: str) -> int:
    from poke.profile import PROFILE

    return _offset(*PROFILE.bank_addr(name))


def rom_available() -> bool:
    from poke.profile import ROM

    return Path(ROM).is_file()


@cache
def header(map_id: int) -> bytes | None:
    """The map's 10 fixed header bytes, None for an id with no real map."""
    rom = _rom()
    bank = rom[_symbol("MapHeaderBanks") + map_id]
    address = _word(rom, _symbol("MapHeaderPointers") + 2 * map_id)
    if not 0 <= map_id < NUM_MAPS or not 0x4000 <= address < 0x8000:
        return None
    at = _offset(bank, address)
    out = bytes(rom[at:at + HEADER_BYTES])
    if not (0 < out[1] < 128 and 0 < out[2] < 128):
        return None
    return out


def map_bank(map_id: int) -> int:
    return _rom()[_symbol("MapHeaderBanks") + map_id]


@cache
def tileset_entry(tileset: int) -> bytes:
    at = _symbol("Tilesets") + TILESET_BYTES * tileset
    return bytes(_rom()[at:at + TILESET_BYTES])


def grass_tile(tileset: int) -> int:
    return tileset_entry(tileset)[10]


@cache
def square_tiles(map_id: int) -> np.ndarray | None:
    """(2 * height, 2 * width) uint8: the lower-left tile id of every square."""
    h = header(map_id)
    if h is None:
        return None
    rom = _rom()
    tileset, height, width = h[0], h[1], h[2]
    blocks_at = _offset(map_bank(map_id), _word(h, 3))
    blocks = np.frombuffer(rom[blocks_at:blocks_at + height * width], np.uint8).reshape(height, width)
    entry = tileset_entry(tileset)
    blockset_at = _offset(entry[0], _word(entry, 1))
    n = int(blocks.max()) + 1
    blockset = np.frombuffer(rom[blockset_at:blockset_at + 16 * n], np.uint8).reshape(n, 4, 4)
    tiles = blockset[blocks]                                   # (h, w, 4, 4)
    tiles = tiles.transpose(0, 2, 1, 3).reshape(height * 4, width * 4)
    return tiles[1::2, 0::2].copy()                            # each square's lower-left tile


@cache
def ledge_rows() -> tuple[tuple[int, int, int, int], ...]:
    """LedgeTiles: (facing, tile stood on, tile in front, D-pad input) rows."""
    rom, at, rows = _rom(), _symbol("LedgeTiles"), []
    while rom[at] != 0xFF:
        rows.append(tuple(rom[at:at + 4]))
        at += 4
    return tuple(rows)


def ledges(map_id: int) -> list[tuple[tuple[int, int, int], tuple[int, int, int], tuple[int, int, int]]]:
    """Every ledge jump of an OVERWORLD-tileset map: (from, ledge, landing) squares."""
    h = header(map_id)
    if h is None or h[0] != OVERWORLD:
        return []
    tiles = square_tiles(map_id)
    rows, cols = tiles.shape
    out = []
    for facing, stood, front, _ in ledge_rows():
        dy, dx = FACING_DELTA[facing]
        ys, xs = np.nonzero(tiles == stood)
        for y, x in zip(ys.tolist(), xs.tolist()):
            ly, lx, ty, tx = y + dy, x + dx, y + 2 * dy, x + 2 * dx
            if 0 <= ly < rows and 0 <= lx < cols and tiles[ly, lx] == front \
                    and 0 <= ty < rows and 0 <= tx < cols:
                out.append(((map_id, y, x), (map_id, ly, lx), (map_id, ty, tx)))
    return out


def encounter_square(map_id: int, y: int, x: int, grass_rate: int, water_rate: int,
                     surfing: bool = False) -> bool:
    """Whether a step onto this square can start a wild battle (module
    docstring), given the live map's rates. Water counts only while surfing."""
    h = header(map_id)
    tiles = square_tiles(map_id)
    if h is None or not (0 <= y < tiles.shape[0] and 0 <= x < tiles.shape[1]):
        return False
    tile = int(tiles[y, x])
    if tile == grass_tile(h[0]):
        return grass_rate > 0
    if tile == WATER_TILE:
        return surfing and water_rate > 0
    return map_id >= FIRST_INDOOR_MAP and h[0] != FOREST and grass_rate > 0
