"""Do the labels reproduce the video? Replay them in the emulator and see.

The only check on the real footage that needs no human: boot PyBoy in colour
with blank cartridge RAM, line its frames up with the longplay's, then press
exactly what the IDM read off each video frame and watch for the first frame
the emulator draws differently from the video.

  1. Align. The intro (copyright, Game Freak, Pikachu) needs no input, so the
     offset between emulator frame e and video frame e + offset is found by
     matching it, and the number of intro frames that then agree exactly says
     whether one video frame really is one game frame.
  2. Replay. From power-on, before each tick, hold the buttons the labels
     give for the video frame that tick will be compared to.
  3. Score. A frame is in sync if at least SYNC_SHARE of its pixels match
     and no 8x8 patch of text differs (`text_mismatch_near`). Both sides go
     through the same path (Gambatte correction, snap), so an off-palette
     screen like the title compares like with like.

It cannot run far: the first random event (the rival battle's damage rolls,
NPCs that wander) depends on exact timing since power-on, including a boot
ROM that differs between PyBoy and the capture emulator. How far it gets,
and what it got through, is the result.

  uv run python -m scripts.sync_opening --frames 12000
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path

import h5py
import numpy as np
from pyboy import PyBoy

from poke.env import SRAM_BYTES
from poke.profile import HAS_PIKACHU, ROM, SYM_PATH, VBLANK_RANDOM_RETURN_OFFSET, addr, bank_addr
from poke.synth import Pad
from poke.video import Snapper, correct

SYNC_SHARE = 0.98
# A video frame with more of its pixels far from every palette colour than
# the judge forgives is not judged: the first wild battle's flash and wipe
# (23,952) starved the encoder, up to 39 % of a frame.
SNAP_BAD_MAX = 1 - SYNC_SHARE
# ... unless it is one of a run of LONG_UNJUDGED or more: a screen of the
# game's colours the palette lacks, not the capture's flash or wipe (a few
# frames), judged on the emulator's pixels the palette has. 671,743: the
# Game Corner's slot machine, its yellow and reds 8.5 % of the frame,
# unjudged for 780 frames while the emulator, a few frames behind on the
# bet, spun other reels -- and a B that left the machine at once played on
# unjudged. From OFF_PALETTE_FROM: the frames before were verified without
# (the title screen's, 1,891 to 3,082).
OFF_PALETTE_DISTANCE = 40      # as video_ingest's BAD_DISTANCE: L1, corrected
LONG_UNJUDGED = 120
OFF_PALETTE_FROM = 660_000
# Colours of the table this close (largest channel difference) are one
# colour to the judge: the video's colour correction and codec put the same
# pixel either side of a step (the Town Map at 44,414: the emulator's
# (8, 8, 8) against the video's (0, 0, 0)); and a shade of two maps'
# palettes differs by up to 32 (Route 2's grass (128, 248, 32), Viridian's
# (152, 248, 0)), which PyBoy changes at once where a map ends and the
# video's emulator tile row by tile row as it is redrawn (71,127). The
# judge's shapes are left to tell a difference; the offset tracker and the
# text check keep exact colours.
SAME_COLOUR = 32
# The share alone passed a player named K where the video says RED: a name,
# a menu cursor or one word is under 2 % of the screen. So text is judged on
# its own, in 8x8 patches (one font tile) that are all paper and ink in both
# frames -- sprites, the title's Pikachu and wandering NPCs are never all
# paper and ink, and are left to the share.
TEXT_PATCH = 8
TEXT_LIMIT = 6        # pixels of one patch that differ: a different letter or cursor
TEXT_SLACK = 12       # frames: text printed a few frames early or late is timing
# A state write to SHIFT is no address: the video's game took that many
# frames longer than PyBoy's before the frame it is on, and the replay moves
# as many video frames on there, the frames between writing and pressing
# nothing. A negative one: the capture dropped that many frames, and PyBoy
# ticks as many more before the frame, the buttons held as they are. The
# offset tracker moves 2 at a time, on frames that match.
SHIFT = -1
# ... nor is a write to DRAW: the number the game's next draw from that frame
# on reads (Random's, where it reads hRandomAdd back; or the wild encounter
# check's), however many frames on a press puts it. A write of hRandomAdd is
# stirred by every frame's VBlank and the rDIV the draw adds (219,161: the
# paralysis rolled at the A on "It's super effective!", the video's A 38
# frames before the labels').
DRAW = -2
# A battle's HP bars, the enemy's and the player's: (the ink border's row
# above the fill, the fill's first and last column). The fill is coloured,
# so text passes it over, and a few pixels are under 1 % of the screen:
# at 127,826 WEEDLE's stopped at 8 pixels in the video and 13 in PyBoy (24
# damage against 21), and 600 frames on the video's fainted at a hit
# PyBoy's lived through. A bar filled otherwise, with no video frame within
# TEXT_SLACK filled the same, counts as text from HP_BARS_FROM on: before
# it the replay holds bars a pixel or a few off for hundreds of frames
# (59,680, 82,051, ONIX from 117,768), verified under the share alone.
HP_BARS = ((18, 32, 79), (74, 96, 143))
HP_BARS_FROM = 120_000
# STRENGTH's boulders: a map sprite (1..BOULDER_SPRITES) whose movement
# byte 2 in wMapSpriteData is BOULDER, drawn 16x16 at its screen pixel y, x
# (wSpriteStateData1: picture +0, image +2 -- 0xFF hidden --, y +4, x +6).
# A box is 1.1 % of the screen, under the share's slack: at 1,338,872 in
# Victory Road the labels let go of UP before the video's second push, and
# the emulator's boulder a tile short of the video's played "in sync"
# 1,450 frames, to 1,340,329, where no fix near the loss could reach it. A
# shown boulder (at least BOULDER_SEEN of its pixels on screen) that no
# video frame within BOULDER_SLACK matches in BOULDER_SHARE of its box
# counts as text from BOULDERS_FROM on (verified before it on the share
# alone). There a wrong box matched 0.15-0.6, a right one 1.0 but for a
# text box opening over it (a few frames).
BOULDER, MAP_SPRITE_DATA, SPRITE_STATE = 0x10, addr("wMapSpriteData"), addr("wSpriteStateData1")
# Yellow's sprite 15 is Pikachu (PIKACHU_SPRITE_INDEX); Red's maps can use it.
BOULDER_SPRITES = 14 if HAS_PIKACHU else 15
BOULDER_SEEN, BOULDER_SLACK, BOULDER_SHARE = 128, 2, 0.8
BOULDERS_FROM = 1_338_000


def boot() -> PyBoy:
    return PyBoy(ROM, window="null", ram_file=io.BytesIO(bytes(SRAM_BYTES)))


def emulator_index(pyboy, snapper: Snapper) -> np.ndarray:
    rgb = np.asarray(pyboy.screen.ndarray[:, :, :3])
    return snapper.index(correct(rgb)[None])[0][0]


def video_frames(h5, first: int, count: int) -> np.ndarray:
    refs = h5["frame_ref"][first:first + count]
    block = h5["uframes"][int(refs.min()):int(refs.max()) + 1]
    return block[refs - refs.min()]


class VideoWindow:
    """Video frames [first, first + count), indexed by absolute video frame:
    an anchored run hours into the video reads only its own frames (from 0
    it would hold the whole prefix, ~30 GB at 6 h)."""

    def __init__(self, h5, first: int, count: int):
        self.first = first
        # Each distinct frame once, and which each frame is: from power-on to
        # 300,000 the frames are 6.9 GB, the 100,593 distinct ones 2.3 GB.
        refs = np.asarray(h5["frame_ref"][first:first + count])
        low = int(refs.min())
        self.unique = h5["uframes"][low:int(refs.max()) + 1]
        self.refs = (refs - low).astype(np.int32)
        self.bad = (np.asarray(h5["snap_bad"][first:first + len(self.refs)], np.float32)
                    if "snap_bad" in h5 else np.zeros(len(self.refs), np.float32))
        self.long = _long_unjudged(h5, first, len(self.refs))

    def unjudged(self, v: int) -> bool:
        """Whether video frame `v` snapped too badly to judge (`SNAP_BAD_MAX`)."""
        return bool(self.bad[v - self.first] > SNAP_BAD_MAX)

    def off_palette(self, v: int) -> bool:
        """Whether unjudged video frame `v` is one of a run of LONG_UNJUDGED,
        from OFF_PALETTE_FROM: judged on the emulator's palette pixels."""
        return bool(self.long[v - self.first])

    def rebased(self, first: int, last: int) -> "VideoWindow":
        """Frames [first, last) as a window of their own, from frame 0: what a
        sweep's workers are sent."""
        out = VideoWindow.__new__(VideoWindow)
        out.first, out.unique = 0, self[first:last]
        out.refs = np.arange(len(out.unique), dtype=np.int32)
        out.bad = self.bad[first - self.first:last - self.first]
        out.long = self.long[first - self.first:last - self.first]
        return out

    def __len__(self) -> int:
        return self.first + len(self.refs)

    def __getitem__(self, v):
        if isinstance(v, slice):
            start, stop, _ = v.indices(len(self))
            if start < self.first:
                raise IndexError(f"video frame {start} is before the window ({self.first})")
            return self.unique[self.refs[start - self.first:stop - self.first]]
        if not self.first <= v < len(self):
            raise IndexError(f"video frame {v} is outside the window")
        return self.unique[self.refs[v - self.first]]


def match(a: np.ndarray, b: np.ndarray) -> float:
    return float((a == b).mean())


# A battle's frame that fails the share is judged again row by row, each row
# at its own best sideways shift of up to WAVE pixels: a wavy screen scrolls
# each line its own way, timed by the CPU, not the game (959,587: PSYWAVE's
# wave ran ~100 frames longer in the video than in PyBoy, the HP drain after
# 13 frames apart). Text is not judged on such a frame.
WAVE = 8
# Yellow's wIsInBattle (Red's is 0xD057, Yellow's wPartyGainExpFlags, set on
# the overworld after a battle: 978,349's Cycling Road was judged as a wave,
# the emulator's walk 4 px behind the video's in sync for 15 frames).
IN_BATTLE_AT = addr("wIsInBattle")


def rows_shifted(a: np.ndarray, b: np.ndarray, most: int) -> float:
    """The share of pixels that match, each row at the sideways shift of up
    to `most` that matches it best (over the columns both cover)."""
    width, best = a.shape[1], np.zeros(a.shape[0])
    for dx in range(-most, most + 1):
        if dx >= 0:
            same = (a[:, dx:] == b[:, :width - dx]).mean(1)
        else:
            same = (a[:, :width + dx] == b[:, -dx:]).mean(1)
        best = np.maximum(best, same)
    return float(best.mean())


def colour_classes(colours: np.ndarray) -> np.ndarray:
    """(256,) per colour index: the lowest index of the colours linked to it
    by steps of at most SAME_COLOUR; indices past the table are their own."""
    colours = np.asarray(colours, np.int32)
    same = np.arange(256)
    for i in range(len(colours)):
        for j in range(i):
            if np.abs(colours[i] - colours[j]).max() <= SAME_COLOUR:
                same[same == same[i]] = same[j]
    return same.astype(np.uint8)


def text_classes(colours: np.ndarray) -> np.ndarray:
    """(256,) int8 per colour index: 0 paper (white), 1 ink (black or the
    near-blacks codec noise snaps it to), 2 anything else, 255 included."""
    colours = np.asarray(colours, np.int32)
    classes = np.full(256, 2, np.int8)
    classes[:len(colours)][colours.sum(1) >= 720] = 0
    classes[:len(colours)][(colours.max(1) <= 40) & (np.ptp(colours, 1) <= 16)] = 1
    return classes


def _patch_sums(mask: np.ndarray) -> np.ndarray:
    total = np.pad(mask.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    k = TEXT_PATCH
    return total[k:, k:] - total[:-k, k:] - total[k:, :-k] + total[:-k, :-k]


def _tile_sums(mask: np.ndarray) -> np.ndarray:
    """Per 8x8 tile of the screen's own grid (text is drawn on it)."""
    h, w = mask.shape
    k = TEXT_PATCH
    return mask.reshape(h // k, k, w // k, k).sum((1, 3), dtype=np.int32)


def text_mismatch(a: np.ndarray, b: np.ndarray, classes: np.ndarray) -> int:
    """Most pixels that differ in any 8x8 patch made only of paper and ink
    in both frames (any position, so scrolled text is covered too). Below
    TEXT_LIMIT it may return any smaller count: when fewer paper/ink pixels
    differ in the whole frame than that, no patch can reach it."""
    ca, cb = classes[a], classes[b]
    differ = (ca != cb) & (ca != 2) & (cb != 2)
    total = int(np.count_nonzero(differ))
    if total < TEXT_LIMIT:
        return total
    judged = _patch_sums((ca == 2) | (cb == 2)) == 0
    if not judged.any():
        return 0
    return int(_patch_sums(ca != cb)[judged].max())


def unsprited(frame: np.ndarray, memory) -> np.ndarray:
    """`frame` with each object (sprite) the game shows drawn as colour 255
    -- not paper nor ink -- over its whole 8x8 or 8x16 box: the text check
    leaves sprites to the share. 383,251: the Game Corner's gamblers are
    white and black, paper and ink, and one the random bytes turned the
    other way in the video was a wrong "letter"."""
    lcdc = int(memory[0xFF40])
    if not lcdc & 0x02:
        return frame
    tall = 16 if lcdc & 0x04 else 8
    try:
        oam = bytes(memory[0xFE00:0xFEA0])
    except (TypeError, KeyError):         # a plain mapping, not PyBoy's memory
        get = getattr(memory, "get", None)
        oam = bytes(int(get(0xFE00 + i, 0) if get else memory[0xFE00 + i]) for i in range(160))
    out = None
    for i in range(40):
        y, x = oam[4 * i] - 16, oam[4 * i + 1] - 8
        if y <= -tall or y >= 144 or x <= -8 or x >= 160:
            continue
        if out is None:
            out = frame.copy()
        out[max(y, 0):y + tall, max(x, 0):x + 8] = 255
    return frame if out is None else out


def tile_aligned(pyboy) -> bool:
    """The background sits on the screen's 8x8 grid (SCX, SCY multiples of
    8), or the window covers the whole screen at its origin (WX 7, WY 0):
    text drawn into what shows is on the tiles `text_mismatch_near`
    compares. 133,346: LEER's shake leaves the background at SCX 2 under a
    window that shows the battle."""
    m = pyboy.memory
    if m[0xFF40] & 0x20 and m[0xFF4A] == 0 and m[0xFF4B] == 7:
        return True
    return m[0xFF43] % TEXT_PATCH == 0 and m[0xFF42] % TEXT_PATCH == 0


def text_mismatch_near(frame: np.ndarray, video, v: int, classes: np.ndarray,
                       slack: int = TEXT_SLACK, tiled: bool = True) -> int:
    """`text_mismatch` against video frame v, or, when that is TEXT_LIMIT or
    more, tile by tile: each 8x8 tile of the screen's grid that is paper and
    ink takes the fewest differing pixels against that tile in any video
    frame within `slack` where it is paper and ink too, and the worst tile
    is returned (tiles, not sliding patches: a patch straddling two letters
    printed in different batches matches no frame). Only `tiled`: with the
    screen scrolled off the grid a wrong letter splits across tiles, each
    under the limit, so there it is the least whole-frame mismatch.

    Patch by patch because the game copies its tile map to the screen a
    third at a time: at 2:32 the capture emulator shows a line of text in
    batches one letter apart from PyBoy's, so no single neighbour frame
    matches though every letter does. A wrong letter matches no frame.
    Neighbours are read nearest first, and the search ends once every patch
    has a match under TEXT_LIMIT (it may then return less than the true
    worst, never TEXT_LIMIT or more).
    """
    worst = text_mismatch(frame, video[v], classes)
    if worst < TEXT_LIMIT:
        return worst
    order = sorted(range(max(v - slack, 0), min(v + slack + 1, len(video))),
                   key=lambda u: (abs(u - v), u))
    if not tiled:
        for u in order:
            worst = min(worst, text_mismatch(frame, video[u], classes))
            if worst < TEXT_LIMIT:
                break
        return worst
    ce = classes[frame]
    mine = _tile_sums(ce == 2) == 0
    best = np.full(mine.shape, np.iinfo(np.int32).max, np.int64)
    for u in order:
        cu = classes[video[u]]
        both = mine & (_tile_sums(cu == 2) == 0)
        best = np.where(both, np.minimum(best, _tile_sums(ce != cu)), best)
        judged = best[mine & (best < np.iinfo(np.int32).max)]
        if judged.size and judged.max() < TEXT_LIMIT and (best[mine] < TEXT_LIMIT).all():
            return int(judged.max())
    judged = best[mine & (best < np.iinfo(np.int32).max)]
    return int(judged.max()) if judged.size else 0


def hp_bars(frame: np.ndarray, classes: np.ndarray) -> tuple:
    """The fill of each of `HP_BARS` the frame shows, in pixels (0 to 48),
    None where it shows none: ink border rows above and below the fill's
    row, ink end caps either side."""
    out = []
    for top, first, last in HP_BARS:
        c = classes[frame[top:top + 4, first - 1:last + 2]]
        shown = ((c[0, 1:-1] == 1).all() and (c[3, 1:-1] == 1).all()
                 and (c[1:3, 0] == 1).all() and (c[1:3, -1] == 1).all())
        out.append(int((c[1, 1:-1] != 0).sum()) if shown else None)
    return tuple(out)


def hp_bar_mismatch(frame: np.ndarray, video, v: int, classes: np.ndarray,
                    slack: int = TEXT_SLACK) -> bool:
    """True when a bar both `frame` and video frame v show is filled
    otherwise, outside the fills the video shows it with within `slack`:
    HP the game holds otherwise, not a drain's timing (the two emulators
    skip different fills as a bar drains)."""
    mine, theirs = hp_bars(frame, classes), hp_bars(video[v], classes)
    differ = [k for k, (a, b) in enumerate(zip(mine, theirs))
              if a is not None and b is not None and a != b]
    if not differ:
        return False
    unjudged = getattr(video, "unjudged", lambda u: False)
    shown: list[tuple] = [theirs]
    for u in range(max(v - slack, 0), min(v + slack + 1, len(video))):
        try:
            if u != v and not unjudged(u):
                shown.append(hp_bars(video[u], classes))
        except IndexError:                # before the window the run judges
            continue
    for k in differ:
        fills = [bars[k] for bars in shown if bars[k] is not None]
        if not min(fills) <= mine[k] <= max(fills):
            return True
    return False


def boulders(memory) -> list[tuple[int, int]]:
    """Screen (y, x) of each boulder the map shows (see BOULDER); none when
    `memory` has no such bytes (a test's)."""
    out = []
    try:
        for k in range(1, BOULDER_SPRITES + 1):
            if int(memory[MAP_SPRITE_DATA + 2 * (k - 1)]) != BOULDER:
                continue
            at = SPRITE_STATE + 16 * k
            if int(memory[at]) == 0 or int(memory[at + 2]) == 0xFF:
                continue
            y, x = int(memory[at + 4]), int(memory[at + 6])
            out.append((y - 256 if y >= 200 else y, x - 256 if x >= 200 else x))
    except KeyError:
        return []
    return out


def boulder_mismatch(mine: np.ndarray, theirs, v: int, memory,
                     slack: int = BOULDER_SLACK) -> bool:
    """True when a boulder the emulator shows (`boulders`) matches no video
    frame within `slack` of v in BOULDER_SHARE of its box: `mine` the
    emulator's frame, `theirs(u)` video frame u, both in the same classes."""
    for y, x in boulders(memory):
        y0, y1, x0, x1 = max(y, 0), min(y + 16, 144), max(x, 0), min(x + 16, 160)
        if (y1 - y0) * (x1 - x0) < BOULDER_SEEN:
            continue
        box, best = mine[y0:y1, x0:x1], 0.0
        for u in range(v - slack, v + slack + 1):
            try:
                best = max(best, float((box == theirs(u)[y0:y1, x0:x1]).mean()))
            except IndexError:            # outside the window the run judges
                continue
        if best < BOULDER_SHARE:
            return True
    return False


def in_sync(share: float, text: int | None) -> bool:
    """`text` is None when the share already failed and text was not judged."""
    return share >= SYNC_SHARE and text is not None and text < TEXT_LIMIT


def align(h5, snapper, span: int = 2400, search: int = 900) -> tuple[int, list[float]]:
    """Offset such that emulator frame e matches video frame e + offset.

    The emulator runs the intro with no input; each video frame of the
    intro is matched against the emulator frames within `search` of it, on
    frames that are not blank (a blank frame matches every blank frame).
    """
    pyboy = boot()
    emulated = []
    for _ in range(span + search):
        pyboy.tick(1, True)
        emulated.append(emulator_index(pyboy, snapper))
    pyboy.stop(save=False)
    emulated = np.stack(emulated)
    video = video_frames(h5, 0, span)
    informative = [v for v in range(span) if len(np.unique(video[v])) > 2]
    best, best_offset = -1.0, 0
    for offset in range(-search, search):
        pairs = [(v - offset, v) for v in informative[::8] if 0 <= v - offset < len(emulated)]
        if len(pairs) < 20:
            continue
        score = np.mean([match(emulated[e], video[v]) for e, v in pairs])
        if score > best:
            best, best_offset = score, offset
    per_frame = [match(emulated[v - best_offset], video[v])
                 for v in informative if 0 <= v - best_offset < len(emulated)]
    return best_offset, per_frame


def anchored(state: str):
    """A colour save state dressed as the longplay: RED / BLUE, TEXT FAST."""
    from poke.env import PokeEnv
    from poke.symbols import load
    from poke.warp import TEXT_FAST, set_names, set_text_speed

    env = PokeEnv(ROM, state, color=True)
    env.reset()
    symbols = load(SYM_PATH)
    set_names(env, symbols)
    set_text_speed(env, symbols, TEXT_FAST)
    return env


def find_anchor(env, h5, snapper, first: int, last: int) -> tuple[int, float]:
    """The video frame in [first, last) that best matches the state's screen."""
    frame = emulator_index(env.pyboy, snapper)
    video = video_frames(h5, first, last - first)
    shares = [match(frame, v) for v in video]
    best = int(np.argmax(shares))
    return first + best, float(shares[best])


def release_carried(masks: np.ndarray, start: int) -> np.ndarray:
    """Masks with every press already under way at `start` released until
    the labels release it.

    A replay from a save state begins at video frame `start`; a press that
    began before it happened before the state existed, and pressing it now
    would be a new press the player never made. (v3 tapped A at 6,783, one
    frame before the bedroom state's 6,784; re-pressed, it broke the replay
    within 5 frames.)
    """
    out = masks.copy()
    for k in range(8):
        t = start
        while t < len(masks) and masks[t] >> k & 1 and masks[t - 1] >> k & 1:
            out[t] &= ~(1 << k)
            t += 1
    return out


def emulator_lut(snapper: Snapper) -> np.ndarray:
    """15-bit PyBoy colour key -> snapped colour index, for every colour at
    once: `emulator_index` as one table lookup per pixel."""
    five = np.stack(np.meshgrid(*[np.arange(32)] * 3, indexing="ij"), -1).reshape(-1, 3)
    corrected = correct((five * 8).astype(np.uint8)).astype(np.int32) >> 3
    return snapper.table[(corrected[:, 0] << 10) | (corrected[:, 1] << 5) | corrected[:, 2]].astype(np.uint8)


def _long_unjudged(h5, first: int, count: int) -> np.ndarray:
    """(count,) per video frame from `first`: one of a run of LONG_UNJUDGED
    or more unjudged frames, at or after OFF_PALETTE_FROM -- the run measured
    past the window's ends."""
    if "snap_bad" not in h5:
        return np.zeros(count, bool)
    total = len(h5["snap_bad"])
    lo, hi = max(first - LONG_UNJUDGED, 0), min(first + count + LONG_UNJUDGED, total)
    bad = np.asarray(h5["snap_bad"][lo:hi], np.float32) > SNAP_BAD_MAX
    edges = np.diff(np.concatenate([[0], bad.astype(np.int8), [0]]))
    long = np.zeros(len(bad), bool)
    for s, e in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)):
        if e - s >= LONG_UNJUDGED:
            long[s:e] = True
    long[:max(OFF_PALETTE_FROM - lo, 0)] = False
    out = long[first - lo:first - lo + count]
    return np.concatenate([out, np.zeros(count - len(out), bool)])


def emulator_off_palette(snapper: Snapper) -> np.ndarray:
    """15-bit PyBoy colour key -> whether its corrected colour is further
    than OFF_PALETTE_DISTANCE from every palette colour."""
    five = np.stack(np.meshgrid(*[np.arange(32)] * 3, indexing="ij"), -1).reshape(-1, 3)
    corrected = correct((five * 8).astype(np.uint8)).astype(np.int32) >> 3
    keys = (corrected[:, 0] << 10) | (corrected[:, 1] << 5) | corrected[:, 2]
    return snapper.table_distance[keys] > OFF_PALETTE_DISTANCE


def writes_from_rows(rows: np.ndarray) -> dict:
    """State writes as stored ((M, 3): video frame, address, value) -> the
    Replayer's {video frame: ((address, value), ...)}."""
    out: dict[int, tuple] = {}
    for frame, address, value in np.asarray(rows, np.int64).reshape(-1, 3):
        out[int(frame)] = out.get(int(frame), ()) + ((int(address), int(value)),)
    return out


def rows_from_writes(writes: dict) -> np.ndarray:
    rows = [(frame, address, value) for frame, pairs in sorted(writes.items())
            for address, value in pairs]
    return np.array(rows, np.int32).reshape(-1, 3)


# Random_ (bank 3D) stirs hRandomAdd, then hRandomSub: each is loaded, added
# to rDIV and stored back. PyBoy's frames end at a fixed point of the
# hardware's frame, and in a battle's waits mostly inside the VBlank
# handler's call to it (61,663: 371 of 400 frames); a write made between
# frames while Random_ holds the old byte is stored over. Where a frame ended
# between the load and the store (PC as listed), the byte is written again
# where Random_ returns into Random.
RANDOM_BANK, LOADED_BANK = bank_addr("Random_")[0], addr("hLoadedROMBank")
# Random_ + 5 / + 13: `adc b` / `sbc b`, then the store (Yellow 0x67E1 ...).
RANDOM_WINDOWS = {addr("hRandomAdd"): (addr("Random_", 5), addr("Random_", 6)),
                  addr("hRandomSub"): (addr("Random_", 13), addr("Random_", 14))}
RANDOM_RESUME = bank_addr("Random", 0x0B)        # Random, after its farcall
# Random's entry, and where the VBlank handler's call to it returns: any other
# call draws a number the game decides with (61,663: an accuracy check).
RANDOM_ENTRY = bank_addr("Random")
VBLANK_RANDOM_RETURN = addr("VBlank", VBLANK_RANDOM_RETURN_OFFSET)
# The wild-encounter check reads hRandomAdd itself, calling no Random: its
# read (TryDoWildEncounter.CanEncounter + 1) is a draw too (80,644).
ENCOUNTER_READ = bank_addr("TryDoWildEncounter.CanEncounter", 1)
RANDOM_ADD = addr("hRandomAdd")                  # what a draw reads


class Replayer:
    """Labelled buttons pressed into the emulator a frame at a time and
    compared with the video, tracking the frame offset (see `replay`).

    `save` / `load` capture the emulator AND the tracker, so a repair can
    rewind to just before a frame, change the buttons and play on.
    """

    def __init__(self, pyboy, snapper: Snapper, video: np.ndarray, masks: np.ndarray,
                 offset: int, slack: int = 2, patience: int = 3):
        self.pyboy, self.video, self.masks, self.snapper = pyboy, video, masks, snapper
        self.lut = emulator_lut(snapper)
        self.off_palette = emulator_off_palette(snapper)
        # The judge's colours (`colour_classes`); the offset tracker keeps to
        # exact ones, which the labels were repaired along.
        self.same = colour_classes(snapper.colours)
        self._seen: dict[int, np.ndarray] = {}
        self.classes = text_classes(snapper.colours)
        self.pad = Pad(pyboy)
        self.slack, self.patience = slack, patience
        self.e, self.offset, self.streak, self.pending = 0, offset, 0, 0
        self.bars_from = HP_BARS_FROM
        self.boulders_from = BOULDERS_FROM
        # The last frame judged was in sync on the text check's slack alone.
        self.slacked = False
        # Hidden state the video's emulator had and PyBoy did not (tile
        # animation counters, random bytes), written just before the tick
        # that draws that video frame: {video frame: ((address, value), ...)}.
        self.writes: dict[int, tuple] = {}
        self._again: tuple = ()
        # Video frames on which the game drew a random number, as played.
        self.drawn: list[int] = []
        # ... and those the wild-encounter check drew on (`ENCOUNTER_READ`).
        self.checked: list[int] = []
        # The number the game's next draw reads (a write to DRAW), and whether
        # the Random running now is the game's (not the VBlank handler's).
        self.drawing: int | None = None
        self._game_draw = False
        # ... and what each draw read: (video frame, number).
        self.reads: list[tuple[int, int]] = []
        if hasattr(pyboy, "hook_register"):
            # The newest replayer of an emulator takes its hooks over.
            for at, callback in ((RANDOM_RESUME, self._write_again), (RANDOM_ENTRY, self._drew),
                                 (ENCOUNTER_READ, self._encounter)):
                try:
                    pyboy.hook_deregister(*at)
                except (ValueError, AttributeError):
                    pass
                pyboy.hook_register(*at, callback, None)

    def _encounter(self, _context) -> None:
        self.drawn.append(self.e + self.offset)
        self.checked.append(self.e + self.offset)
        self._read_drawing()

    def _drew(self, _context) -> None:
        sp = self.pyboy.register_file.SP
        if int(self.pyboy.memory[sp]) | int(self.pyboy.memory[sp + 1]) << 8 != VBLANK_RANDOM_RETURN:
            self.drawn.append(self.e + self.offset)
            self._game_draw = True

    def _write_again(self, _context) -> None:
        for address, value in self._again:
            self.pyboy.memory[address] = value
        self._again = ()
        if self._game_draw:
            self._game_draw = False
            self._read_drawing()

    def _read_drawing(self) -> None:
        if self.drawing is not None:
            self.pyboy.memory[RANDOM_ADD] = self.drawing
            self.drawing = None
        self.reads.append((self.e + self.offset, int(self.pyboy.memory[RANDOM_ADD])))

    def _lost(self, address: int) -> bool:
        """Whether a write to `address` now would be stored over (see
        RANDOM_WINDOWS)."""
        window = RANDOM_WINDOWS.get(address)
        registers = getattr(self.pyboy, "register_file", None)
        return bool(window and registers is not None
                    and self.pyboy.memory[LOADED_BANK] == RANDOM_BANK
                    and registers.PC in window)

    def frame(self) -> np.ndarray:
        q = np.asarray(self.pyboy.screen.ndarray[:, :, :3]).astype(np.int32) >> 3
        return self.lut[(q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]]

    def step(self):
        """Tick one frame: (video frame, match share and `text_mismatch_near`
        at the tracked offset -- None when the share already failed; both
        None when the video frame is not judged), or None when that frame
        has no video neighbours to compare with."""
        v = self.e + self.offset
        shift = sum(value for address, value in self.writes.get(v, ()) if address == SHIFT)
        if shift > 0:
            self.offset += shift
            v += shift
        for _ in range(-shift):
            self.pyboy.tick(1, True)
            self.e += 1
            self.offset -= 1
        self.pad.set(int(self.masks[v]) if 0 <= v < len(self.masks) else 0)
        for address, value in self.writes.get(v, ()):
            if address == DRAW:
                self.drawing = value
        writes = tuple(w for w in self.writes.get(v, ()) if w[0] not in (SHIFT, DRAW))
        for address, value in writes:
            self.pyboy.memory[address] = value
        self._again = tuple((a, value) for a, value in writes if self._lost(a))
        self.pyboy.tick(1, True)
        self._again = ()
        self.e += 1
        if not self.slack <= v < len(self.video) - self.slack:
            return None
        keep = None
        if hasattr(self.video, "unjudged") and self.video.unjudged(v):
            if not (hasattr(self.video, "off_palette") and self.video.off_palette(v)):
                return v, None, None
            keep = ~self._off_palette()
        frame = self.frame()
        scores = {j: match(frame, self.video[v + j]) for j in range(-self.slack, self.slack + 1)}
        best = max(scores, key=lambda j: (scores[j], -abs(j)))
        if best != 0 and scores[best] > scores[0] and scores[best] >= SYNC_SHARE:
            self.streak = self.streak + 1 if best == self.pending else 1
            self.pending = best
            if self.streak >= self.patience:
                self.offset += best
                self.streak = 0
        else:
            self.streak = 0
        self.slacked = False
        share = (match(self.same[frame], self._classes(v)) if keep is None
                 else float((self.same[frame] == self._classes(v))[keep].mean()))
        if share < SYNC_SHARE:
            if keep is None and self._in_battle():
                rowed = rows_shifted(self.same[frame], self._classes(v), WAVE)
                if rowed >= SYNC_SHARE:
                    return v, rowed, 0
            return v, share, None
        shown = unsprited(frame, self.pyboy.memory)
        text = text_mismatch(shown, self.video[v], self.classes)
        if text >= TEXT_LIMIT:
            # In sync on the slack alone (`slacked`): text the video showed
            # before or after this frame, not on it. 429,431: the move menu's
            # cursor left on MEGA PUNCH where the video's player pressed UP
            # to EMBER, its tiles the video's from before the UP until the A.
            text = text_mismatch_near(shown, self.video, v, self.classes,
                                      tiled=tile_aligned(self.pyboy))
            self.slacked = text < TEXT_LIMIT
        if (text < TEXT_LIMIT and v >= self.bars_from
                and hp_bar_mismatch(frame, self.video, v, self.classes)):
            text = TEXT_LIMIT
        if (text < TEXT_LIMIT and keep is None and v >= self.boulders_from
                and boulder_mismatch(self.same[frame], self._classes, v, self.pyboy.memory)):
            text = TEXT_LIMIT
        return v, share, text

    def _in_battle(self) -> bool:
        memory = getattr(self.pyboy, "memory", None)
        try:
            return bool(memory is not None and memory[IN_BATTLE_AT])
        except KeyError:            # a test's memory without the byte
            return False

    def _off_palette(self) -> np.ndarray:
        """(144, 160) whether each of the emulator's pixels is far from every
        palette colour."""
        q = np.asarray(self.pyboy.screen.ndarray[:, :, :3]).astype(np.int32) >> 3
        return self.off_palette[(q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]]

    def _classes(self, v: int) -> np.ndarray:
        frame = self._seen.get(v)
        if frame is None:
            frame = self._seen[v] = self.same[self.video[v]]
            if len(self._seen) > 64:
                for old in sorted(self._seen)[:32]:
                    del self._seen[old]
        return frame

    def state_key(self) -> bytes:
        """A digest of what decides the frames to come: VRAM, WRAM, OAM,
        HRAM, the held buttons and the offset tracker. Banked memory is seen
        through its current bank only, so two equal keys are near-certain,
        not proven, equal states -- a search may prune on it, a verdict may
        not."""
        m = self.pyboy.memory
        tracker = bytes([self.offset & 0xFF, self.streak & 0xFF, self.pending & 0xFF, self.pad.held,
                         256 - 1 if self.drawing is None else self.drawing, self.drawing is None])
        return hashlib.blake2b(bytes(m[0x8000:0xA000]) + bytes(m[0xC000:0xE000])
                               + bytes(m[0xFE00:0xFEA0]) + bytes(m[0xFF80:0xFFFF]) + tracker,
                               digest_size=16).digest()

    def save(self) -> tuple:
        buffer = io.BytesIO()
        self.pyboy.save_state(buffer)
        return buffer.getvalue(), (self.e, self.offset, self.streak, self.pending, self.pad.held,
                                   self.drawing)

    def load(self, snapshot: tuple) -> None:
        blob, (self.e, self.offset, self.streak, self.pending, held, *drawing) = snapshot
        self.drawing, self._game_draw = (drawing or [None])[0], False
        self.pyboy.load_state(io.BytesIO(blob))
        # The save state does not carry PyBoy's input latch: re-press what
        # was held going into this frame before the next tick.
        self.pad.reset()
        self.pad.set(held)


def replay(h5, labels, snapper, offset: int, frames: int, slack: int = 2,
           patience: int = 3, pyboy=None, writes: dict | None = None):
    """Replay labelled buttons from power-on, tracking the frame offset.

    The intro showed the offset is not fixed: with no input at all, 8 % of
    intro frames match the emulator frame one before or after the linear
    mapping, in runs, as if the two emulators disagree on lag frames during
    heavy animation. So after every tick the emulator frame is compared with
    video frames v-slack..v+slack, and the offset moves when a neighbour
    has matched strictly better for `patience` frames in a row.

    Returns per compared frame: (match share at the tracked offset, offset
    used, video frame, text mismatch).
    """
    own = pyboy is None
    pyboy = boot() if own else pyboy
    if "buttons" in labels:
        masks = labels["buttons"][:].astype(np.int64)
    else:
        held = labels["held_p"][:].astype(np.float32) > 0.5
        masks = (held * (1 << np.arange(8))).sum(1).astype(np.int64)
    video = video_frames(h5, 0, frames + abs(offset) + slack + 1)
    if 0 < offset < len(masks):
        masks = release_carried(masks, offset)
    replayer = Replayer(pyboy, snapper, video, masks, offset, slack, patience)
    replayer.writes = writes or {}
    shares, offsets, seen, texts = [], [], [], []
    for _ in range(frames):
        before = replayer.offset
        out = replayer.step()
        if out is None:
            continue
        shares.append(out[1])
        offsets.append(before)
        seen.append(out[0])
        texts.append(-1 if out[2] is None else out[2])
    if own:
        pyboy.stop(save=False)
    # Text not judged (the share failed) is -1.
    return np.array(shares), np.array(offsets), np.array(seen), np.array(texts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default="data/longplay/video.h5")
    parser.add_argument("--labels", default="data/longplay/labels.h5")
    parser.add_argument("--frames", type=int, default=12_000)
    parser.add_argument("--buttons", default="buttons",
                        help="labels dataset to replay, e.g. buttons_repaired")
    parser.add_argument("--out", default="results/sync_opening.json")
    parser.add_argument("--anchor-state", default=None,
                        help="start from this colour state instead of power-on, e.g. "
                             "states/cgb/bedroom.state (skips the intro, which the IDM "
                             "has never seen)")
    parser.add_argument("--anchor-search", type=int, nargs=2, default=(6000, 7600),
                        help="video frames to look for the anchor state's screen in")
    args = parser.parse_args()

    with h5py.File(args.video) as h5:
        snapper = Snapper(h5["colours"][:])
        offset, intro = align(h5, snapper)
        intro = np.array(intro)
        print(f"offset {offset}: emulator frame e = video frame e + {offset}; "
              f"{(intro >= SYNC_SHARE).sum()}/{len(intro)} informative intro frames match "
              f"(median share {np.median(intro):.4f})", flush=True)
        report = {"offset": offset, "intro_frames": int(len(intro)),
                  "intro_in_sync": int((intro >= SYNC_SHARE).sum()),
                  "intro_median_share": float(np.median(intro))}
        if Path(args.labels).exists():
            env = None
            if args.anchor_state:
                env = anchored(args.anchor_state)
                anchor, share = find_anchor(env, h5, snapper, *args.anchor_search)
                # Emulator frame 0 (the state) is video frame `anchor`.
                offset = anchor + 1
                report.update(anchor_state=args.anchor_state, anchor_video_frame=anchor,
                              anchor_share=share)
                print(f"anchor: {args.anchor_state} matches video frame {anchor} "
                      f"({share:.4f})", flush=True)
            with h5py.File(args.labels) as labels:
                writes = (writes_from_rows(labels["state_writes"][:])
                          if "state_writes" in labels else {})
                labels = {"buttons": labels[args.buttons][:]}
                shares, offsets, seen, texts = replay(h5, labels, snapper, offset, args.frames,
                                                      pyboy=env.pyboy if env else None,
                                                      writes=writes)
            report["state_writes"] = int(sum(len(p) for p in writes.values()))
            if env:
                env.close()
            synced = (shares >= SYNC_SHARE) & (texts < TEXT_LIMIT)
            # Lost = out of sync for a full second; a single unmatched frame is
            # usually the offset catching up.
            lost = np.convolve(~synced, np.ones(60), "valid") >= 60
            first_lost = int(np.argmax(lost)) if lost.any() else len(shares)
            report.update(replayed=int(len(shares)), in_sync_share=float(synced.mean()),
                          pixel_share_only=float((shares >= SYNC_SHARE).mean()),
                          text_mismatch_frames=int(((shares >= SYNC_SHARE)
                                                    & (texts >= TEXT_LIMIT)).sum()),
                          frames_before_lost=first_lost,
                          lost_at_video_frame=int(seen[min(first_lost, len(seen) - 1)]),
                          offset_moves=int((np.diff(offsets) != 0).sum()),
                          final_offset=int(offsets[-1]))
            print(f"replay: {synced.mean():.3f} of {len(shares)} frames in sync; lost for "
                  f"good (60 frames off) after {first_lost} frames, at video frame "
                  f"{report['lost_at_video_frame']}; offset moved "
                  f"{report['offset_moves']} times, ended {offsets[-1]}", flush=True)
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
