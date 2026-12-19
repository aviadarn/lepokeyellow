"""Match the game's random numbers to the video's.

Gen 1 keeps its random state in two bytes of HRAM, `hRandomAdd` and
`hRandomSub`; the VBlank handler stirs them every frame with the hardware
timer. NPC steps, wild encounters and battle rolls all draw on them, so once
the two emulators disagree on them nothing a button can do makes their
screens agree again. `find_rng` writes candidate values at a snapshot and
keeps those that replay the next frames as the video shows them.

A sprite in the wrong place is about 1 % of the screen, inside what the
pixel share forgives (`SYNC_SHARE`), so the search holds every frame to a
stricter share as well as the text check.
"""

from __future__ import annotations

import io
import itertools
import os
import time
from multiprocessing import get_context

import numpy as np
from pyboy import PyBoy

from poke.env import SRAM_BYTES
from poke.profile import addr
from poke.video import Snapper
from scripts.sync_opening import BOULDERS_FROM, HP_BARS_FROM, ROM, TEXT_LIMIT, TEXT_SLACK, Replayer, in_sync

RANDOM_ADD = addr("hRandomAdd")
RANDOM_SUB = addr("hRandomSub")
STRICT_SHARE = 0.995


def set_rng(pyboy, add: int, sub: int) -> None:
    pyboy.memory[RANDOM_ADD] = add
    pyboy.memory[RANDOM_SUB] = sub


def _window(video, first: int, last: int):
    """Video frames [first, last) for the workers, from frame 0, with which of
    them are not judged when `video` is a window that knows."""
    return video.rebased(first, last) if hasattr(video, "rebased") else video[first:last]


def _worker(colours, video, masks, tracker, slack: int, patience: int, first: int):
    """A worker's emulator and replayer, on video frames counted from
    `first`: what the judge holds from an absolute frame (the HP bars, from
    HP_BARS_FROM, the boulders from BOULDERS_FROM) is counted from it
    too (137,691)."""
    pyboy = PyBoy(ROM, window="null", ram_file=io.BytesIO(bytes(SRAM_BYTES)))
    replayer = Replayer(pyboy, Snapper(colours), video, masks, tracker[1], slack, patience)
    replayer.bars_from = HP_BARS_FROM - first
    replayer.boulders_from = BOULDERS_FROM - first
    return pyboy, replayer


def _matching(job) -> list[tuple[int, int]]:
    blob, tracker, video, masks, colours, slack, patience, horizon, share, values, first = job
    os.nice(19)
    pyboy, replayer = _worker(colours, video, masks, tracker, slack, patience, first)
    out = []
    for add, sub in values:
        replayer.load((blob, tracker))
        set_rng(pyboy, add, sub)
        for _ in range(horizon):
            step = replayer.step()
            if step is None:
                continue
            _, frame_share, text = step
            if frame_share is None:
                continue
            if frame_share < share or text is None or text >= TEXT_LIMIT:
                break
        else:
            out.append((int(add), int(sub)))
    pyboy.stop(save=False)
    return out


def find_rng(replayer: Replayer, snapshot: tuple, horizon: int, values=None,
             workers: int = 4, share: float = STRICT_SHARE) -> list[tuple[int, int]]:
    """Every (add, sub) that, written at `snapshot`, keeps all of the next
    `horizon` frames matching the video: share >= `share` and the text check
    passed. `values` defaults to all 65,536; they are split over `workers`
    processes at nice 19, each with its own emulator."""
    if values is None:
        values = [(a, s) for a in range(256) for s in range(256)]
    blob, (e, offset, streak, pending, held, *drawing) = snapshot
    # Only the video and labels the horizon reads, re-indexed from `first`.
    first = max(e + offset - replayer.slack - TEXT_SLACK, 0)
    last = e + offset + horizon + replayer.slack + TEXT_SLACK + 1
    video, masks = _window(replayer.video, first, last), replayer.masks[first:last]
    tracker = (e, offset - first, streak, pending, held, *drawing)
    chunks = [values[i::workers] for i in range(workers)]
    jobs = [(blob, tracker, video, masks, replayer.snapper.colours, replayer.slack,
             replayer.patience, horizon, share, chunk, first) for chunk in chunks if chunk]
    with get_context("spawn").Pool(len(jobs)) as pool:
        found = [v for part in pool.map(_matching, jobs) for v in part]
    return sorted(found)


def _pairs(addresses, combo) -> tuple:
    """(address, value) to write for each register: a joint register (a
    tuple of addresses, its value a tuple) to each of its addresses."""
    out = []
    for address, value in zip(addresses, combo):
        out += zip(address, value) if isinstance(address, tuple) else [(address, value)]
    return tuple((int(a), int(x)) for a, x in out)


def _plain(combo) -> tuple:
    """`combo` in plain ints, a joint register's value a tuple of them."""
    return tuple(tuple(int(y) for y in x) if isinstance(x, tuple) else int(x) for x in combo)


def _reaches(job) -> list[tuple[int, tuple]]:
    (blob, tracker, video, masks, colours, slack, patience, writes, at, addresses, combos,
     stop, judge_from, run, first, carried) = job
    os.nice(19)
    pyboy, replayer = _worker(colours, video, masks, tracker, slack, patience, first)
    out = []
    for combo in combos:
        replayer.load((blob, tracker))
        replayer.writes = dict(writes)
        replayer.writes[at] = replayer.writes.get(at, ()) + _pairs(addresses, combo)
        (bad, first_bad), reach = carried, stop
        while True:
            step = replayer.step()
            if step is None:
                if replayer.e + replayer.offset >= stop:
                    break
                continue
            v, share, text = step
            if v >= stop:
                break
            if share is None:                 # a video frame that did not snap
                continue
            if not in_sync(share, text) and v >= judge_from:
                bad += 1
                first_bad = v if first_bad is None else first_bad
                if bad >= run:
                    reach = first_bad
                    break
            else:
                bad, first_bad = 0, None
        out.append((reach + first, _plain(combo)))
    pyboy.stop(save=False)
    return out


def find_state(replayer: Replayer, snapshot: tuple, cap: int, registers, workers: int = 4,
               writes: dict | None = None, at: int | None = None, judge_from: int = 0,
               run: int = 20, deadline: float | None = None,
               carried: tuple[int, int | None] = (0, None)) -> list[tuple[int, tuple]]:
    """Every combination of `registers` ((address, values), ...) written at
    video frame `at` (default: the snapshot's), ranked by how far it plays in
    sync (first of `run` frames out of sync, or `cap`): [(reach, values)],
    furthest first. `writes` are the state writes already made. Split over
    `workers` processes at nice 19, each with its own emulator, in small
    chunks; past `deadline` (`time.monotonic`, which stops while the Mac
    sleeps) no more chunks are taken, and the values tried so far are
    ranked. `carried` is the run of frames out of sync the snapshot is in
    (how many, the first), counted on from."""
    blob, (e, offset, streak, pending, held, *drawing) = snapshot
    at = e + offset if at is None else at
    first = max(e + offset - replayer.slack - TEXT_SLACK, 0)
    last = cap + replayer.slack + TEXT_SLACK + 1
    video, masks = _window(replayer.video, first, last), replayer.masks[first:last]
    tracker = (e, offset - first, streak, pending, held, *drawing)
    shifted = {f - first: pairs for f, pairs in (writes or {}).items() if first <= f < last}
    addresses = tuple(a for a, _ in registers)
    combos = list(itertools.product(*[list(values) for _, values in registers]))
    size = max(1, min(256, -(-len(combos) // workers)))
    chunks = [combos[i:i + size] for i in range(0, len(combos), size)]
    jobs = [(blob, tracker, video, masks, replayer.snapper.colours, replayer.slack,
             replayer.patience, shifted, at - first, addresses, chunk, cap - first,
             judge_from - first, run, first,
             (carried[0], None if carried[1] is None else carried[1] - first))
            for chunk in chunks]
    ranked: list[tuple[int, tuple]] = []
    if deadline is not None and time.monotonic() > deadline:
        return ranked
    with get_context("spawn").Pool(min(workers, len(jobs))) as pool:
        for part in pool.imap_unordered(_reaches, jobs):
            ranked.extend(part)
            if deadline is not None and time.monotonic() > deadline:
                pool.terminate()
                break
    return sorted(ranked, key=lambda r: (-r[0], r[1]))
