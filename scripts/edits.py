"""Edits to labelled buttons: one grammar for every button and every kind
of miss, ranked by how plausible the IDM finds each.

A label is a run of frames with one button held -- a press. An edit adds a
press, removes one, moves its start or its end (by up to 256 frames either
way, so a hold the model read as 157 frames can become the tap it was),
sets its length, splits it in two, or turns it into another button; or
every press that starts in a span goes at once (a burst the model read where
the player pressed nothing). Nothing
here knows about walking, menus or text: the emulator judges every edit
(scripts/repair_labels.py), and the IDM only decides which to try first.

A Candidate keeps its edit as a few interval writes on a shared base, so a
search over thousands of them never holds thousands of label arrays.
"""

from __future__ import annotations

import numpy as np

from poke.synth import BUTTONS
from scripts.label_video import TAP_FRAMES

# ... and 3: the game's text runs on a 3-frame beat, and an A that closes a
# box can matter by the beat it lands on (604,845: the video's 3 frames
# sooner; 2 or 4 sooner close it on another).
OFFSETS = (1, 2, 3, 4, 8, 16, 32, 64, 128, 256)
PAD = tuple(BUTTONS.index(b) for b in ("up", "down", "left", "right"))
LENGTHS = (TAP_FRAMES, 20, 60)
# Prime to 2 and 3: a tap's start can matter by its phase in a 3-frame
# beat (132,762: a B on two frames in three answers "Will RED change
# POKéMON?"), and a grid of 6 put every add on the same phase.
GRID = 5
PEAKS = 6
SPLITS = 3
# Frames either side of an onset peak a split may cut at: the IDM's top can
# be flat (351,501: 351,271-351,275, the peak at 351,273, the video's
# player's UP again at 351,275).
CUT_SLACK = 2
FLOOR = 0.01
QUIET = (8, 16, 32, 64, 128, 256)   # spans whose presses all go at once
# A direction tapped in a rhythm: every PERIOD frames for a SPAN (474,881:
# the bag's cursor up a row every 16-26 frames).
TAP_PERIODS = (16, 20, 24)
TAP_SPANS = (64, 128)
FLIP_PIECES = 3   # pieces of a direction at least, flipped whole: two the beam pairs swaps for
OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}
BRIDGE = 32   # frames between two holds of a direction held through as one
# A turn and an A after it, where the player stands: talking to what is
# beside them (536,717: the video's player turns LEFT to a POKéMON and
# talks to it). TALK_BEFORE frames before the loss at most; the A
# TALK_GAPS frames after the tap.
TALK_BEFORE = 60
TALK_GAPS = (8, 16)


class Candidate:
    """An edit: `what` it is, the first frame it changes, the IDM's prior,
    and how far it plays in sync once judged (`reach`). Its masks are the
    base with `ops` -- (button, lo, hi, on) writes -- applied, built on
    demand; or given outright (`masks=`)."""

    def __init__(self, what: str, masks: np.ndarray | None = None, first: int = 0,
                 prior: float = 0.0, reach: int = -1, *, base: np.ndarray | None = None,
                 ops: tuple = ()):
        self.what, self.first, self.prior, self.reach = what, first, prior, reach
        self.cost = 0.0
        self.writes: dict | None = None    # state writes it brings, all of them (resync)
        self.kin = None    # a split's (button, press, onset peak) its cut is near
        self._masks, self.base, self.ops = masks, base, ops

    @property
    def masks(self) -> np.ndarray:
        if self._masks is not None:
            return self._masks
        out = self.base.copy()
        for k, lo, hi, on in self.ops:
            out = _write(out, k, lo, hi, on)
        return out

    def __repr__(self) -> str:
        return f"Candidate({self.what!r}, first={self.first}, prior={self.prior:.3f}, reach={self.reach})"


def runs(masks: np.ndarray, k: int) -> list[tuple[int, int]]:
    """[start, stop) of every run with bit k held."""
    held = ((masks >> k) & 1).astype(bool)
    edges = np.flatnonzero(np.diff(np.r_[0, held.astype(np.int8), 0]))
    return list(zip(edges[::2].tolist(), edges[1::2].tolist()))


def _write(out: np.ndarray, k: int, lo: int, hi: int, on: bool) -> np.ndarray:
    lo, hi = max(lo, 0), min(hi, len(out))
    if on:
        out[lo:hi] |= 1 << k
    else:
        out[lo:hi] &= ~(1 << k)
    return out


def _set(masks: np.ndarray, k: int, lo: int, hi: int, on: bool) -> np.ndarray:
    return _write(masks.copy(), k, lo, hi, on)


def _peaks(p: np.ndarray, lo: int, hi: int, floor: float, top: int, nms: int = 3) -> list[int]:
    lo, hi = max(lo, 0), min(hi, len(p))
    out = []
    for t in np.argsort(-p[lo:hi]) + lo:
        if p[t] < floor or len(out) >= top:
            break
        if all(abs(t - u) > nms for u in out):
            out.append(int(t))
    return out


def _log_q(held_p: np.ndarray, lo: int, hi: int, k: int, on: bool) -> np.ndarray:
    p = np.clip(held_p[lo:hi, k].astype(np.float64), FLOOR, 1 - FLOOR)
    return np.log(p if on else 1 - p)


def prior(masks: np.ndarray, edited: np.ndarray, held_p: np.ndarray, lo: int, hi: int) -> float:
    """Log-likelihood gain of `edited` over `masks` on frames [lo, hi) under
    the IDM's per-frame held probabilities (clipped to 0.01..0.99)."""
    total = 0.0
    for k in range(8):
        old = (masks[lo:hi] >> k & 1).astype(bool)
        new = (edited[lo:hi] >> k & 1).astype(bool)
        changed = np.flatnonzero(old != new)
        if changed.size:
            p = np.clip(held_p[lo + changed, k].astype(np.float64), FLOOR, 1 - FLOOR)
            total += float(np.sum(np.where(new[changed], np.log(p), np.log(1 - p))
                                  - np.where(old[changed], np.log(p), np.log(1 - p))))
    return total


def _op_prior(masks: np.ndarray, held_p: np.ndarray, ops: tuple) -> float:
    """`prior` of applying `ops`, computed on the frames they touch only.
    The ops of one edit never touch the same (frame, button) twice."""
    total = 0.0
    for k, lo, hi, on in ops:
        lo, hi = max(lo, 0), min(hi, len(masks))
        if hi <= lo:
            continue
        was = (masks[lo:hi] >> k & 1).astype(bool)
        flips = was != on
        if flips.any():
            total += float(np.sum((_log_q(held_p, lo, hi, k, on) - _log_q(held_p, lo, hi, k, not on))[flips]))
    return total


def candidates(masks: np.ndarray, held_p: np.ndarray, onset_p: np.ndarray, lost: int,
               window: int, also: tuple[int, int] | None = None) -> list[Candidate]:
    """Every edit touching frames [lost - window, lost + 5), and, given
    `also` (lo, hi), every edit touching [lo, hi) too."""
    n = len(masks)
    spans = [(max(lost - window, 0), min(lost + 5, n))]
    if also is not None:
        spans.append((max(also[0], 0), min(also[1], n)))
    out: list[Candidate] = []
    seen: set[str] = set()

    def add(what: str, first: int, ops: tuple, kin=None) -> None:
        if what in seen:
            return
        seen.add(what)
        out.append(Candidate(what, first=max(first, 0), prior=_op_prior(masks, held_p, ops),
                             base=masks, ops=ops))
        out[-1].kin = kin

    for lo, hi in spans:
        for k, name in enumerate(BUTTONS):
            starts = set(range(lo + (-lo) % GRID, hi, GRID)) | set(_peaks(onset_p[:, k], lo, hi, 0.0, PEAKS))
            for t in sorted(starts):
                if masks[t] >> k & 1:
                    continue
                for length in LENGTHS:
                    what = f"add {name} {t}" + ("" if length == TAP_FRAMES else f"x{length}")
                    add(what, t, ((k, t, t + length, True),))
            for s, e in runs(masks, k):
                if e <= lo or s >= hi:
                    continue
                add(f"drop {name} {s}-{e}", s, ((k, s, e, False),))
                for d in OFFSETS:
                    for s2 in (s - d, s + d):
                        if 0 <= s2 < e and s2 != s:
                            ops = ((k, s2, s, True),) if s2 < s else ((k, s, s2, False),)
                            add(f"start {name} {s}->{s2}", min(s, s2), ops)
                    for e2 in (e - d, e + d):
                        if s < e2 <= n and e2 != e:
                            ops = ((k, e2, e, False),) if e2 < e else ((k, e, e2, True),)
                            add(f"end {name} {e}->{e2}", min(e, e2), ops)
                for length in LENGTHS:
                    e2 = min(s + length, n)
                    if e2 != e:
                        ops = ((k, e2, e, False),) if e2 < e else ((k, e, e2, True),)
                        add(f"length {name} {s}-{e}->{length}", min(e, e2), ops)
                if e - s >= 6:
                    for peak in _peaks(onset_p[:, k], s + 3, e - 2, 0.0, SPLITS):
                        for t in range(max(peak - CUT_SLACK, s + 3), min(peak + CUT_SLACK + 1, e - 2)):
                            add(f"split {name} {s}-{e}@{t}", t - 2, ((k, t - 2, t, False),),
                                (k, s, peak))
                    t = (s + e) // 2
                    add(f"split {name} {s}-{e}@{t}", t - 2, ((k, t - 2, t, False),))
                for j, other in enumerate(BUTTONS):
                    if j != k:
                        add(f"swap {name}->{other} {s}-{e}", s, ((k, s, e, False), (j, s, e, True)))
                        # A press shorter than a tap the game may not read:
                        # also the other button's tap (137,123: the IDM's
                        # 1-frame UP where the cursor goes down).
                        # A direction read for another, the other held
                        # from later in the run (448,048: the bag's UP
                        # from 448,000, the video's DOWN from 448,016 --
                        # the whole swap moves the cursor too soon).
                        if k in PAD and j in PAD:
                            for d in OFFSETS:
                                if s + d < e:
                                    add(f"late {name}->{other} {s}-{e}@{s + d}", s,
                                        ((k, s, e, False), (j, s + d, e, True)))
                        if e - s < TAP_FRAMES:
                            add(f"swap {name}->{other} {s}-{e}x{TAP_FRAMES}", s,
                                ((k, s, e, False), (j, s, min(s + TAP_FRAMES, n), True)))
        # A gap between two holds of a direction, held through, the other
        # directions in it released (478,516: walking up the Underground
        # Path, the labels' UP broke off for 22 frames, a DOWN in the gap;
        # the floor repeats, and the tile the emulator lost showed only at
        # the stairs 220 frames on).
        for k in PAD:
            held = runs(masks, k)
            for (_, e1), (s2, _) in zip(held, held[1:]):
                if 0 < s2 - e1 <= BRIDGE and e1 < hi and s2 > lo:
                    ops = [(k, e1, s2, True)] + [(j, e1, s2, False) for j in PAD
                                                 if j != k and (masks[e1:s2] >> j & 1).any()]
                    add(f"bridge {BUTTONS[k]} {e1}-{s2}", e1, tuple(ops))
        # A press the labels broke in pieces, BRIDGE frames apart at most,
        # every piece dropped at once (1,115,312: the party menu's B held
        # with the DOWN in two pieces 4 frames apart, either cancelling the
        # menu, so neither dropped alone played on).
        for k, name in enumerate(BUTTONS):
            held = runs(masks, k)
            i = 0
            while i < len(held):
                j = i
                while j + 1 < len(held) and held[j + 1][0] - held[j][1] <= BRIDGE:
                    j += 1
                if j > i and held[j][1] > lo and held[i][0] < hi:
                    s, e = held[i][0], held[j][1]
                    add(f"drop pieces {name} {s}-{e}", s,
                        tuple((k, ps, pe, False) for ps, pe in held[i:j + 1]))
                    # Its first pieces alone, or its last: presses the video
                    # made too may lie BRIDGE frames on (1,127,675: the B
                    # read under the party menu's DOWN in two pieces, the
                    # video's own Bs closing the SURF menu 30 and 50 frames
                    # on). Not every inner run: few edits, each kept.
                    for a, z in ([(i, m) for m in range(i + 1, j)] + [(m, j) for m in range(i + 1, j)]):
                        if held[z][1] > lo and held[a][0] < hi:
                            add(f"drop pieces {name} {held[a][0]}-{held[z][1]}", held[a][0],
                                tuple((k, ps, pe, False) for ps, pe in held[a:z + 1]))
                    # A direction's pieces read for its opposite, every one
                    # turned (1,117,372: the bag's cursor seven items down,
                    # the labels' UP in six pieces, LEFTs between).
                    if name in OPPOSITE and j - i + 1 >= FLIP_PIECES:
                        o = BUTTONS.index(OPPOSITE[name])
                        add(f"flip {name} {s}-{e}", s,
                            tuple(op for ps, pe in held[i:j + 1]
                                  for op in ((k, ps, pe, False), (o, ps, pe, True))))
                i = j + 1
        # A direction the IDM reads held where the labels mostly do not:
        # a menu's cursor moved by taps, which the IDM reads as a hold
        # (474,881: the bag's UP at 0.8-0.97 for 200 frames, the labels
        # holding DOWN, LEFT and SELECT). Everything released and the
        # direction tapped every PERIOD frames, from each grid frame up to
        # BANDS[1] before the loss.
        for k in PAD:
            name = BUTTONS[k]
            for t in range(max(lo, lost - BANDS[1]), min(hi, lost)):
                if t % GRID:
                    continue
                for span in TAP_SPANS:
                    e = min(t + span, n)
                    # Read held, likelier than not, where the train starts
                    # (its first TAP_SPANS[0] frames: 0.61 from 474,835).
                    if (held_p[t:min(t + TAP_SPANS[0], n), k].mean() <= 0.5
                            or (masks[t:e] >> k & 1).mean() >= 0.5):
                        continue
                    for period in TAP_PERIODS:
                        taps = list(range(t, e, period))
                        ops = [(j, t, e, False) for j in range(8)
                               if j != k and (masks[t:e] >> j & 1).any()]
                        for i, x in enumerate(taps):
                            stop = taps[i + 1] if i + 1 < len(taps) else e
                            ops.append((k, x, min(x + TAP_FRAMES, stop), True))
                            if x + TAP_FRAMES < stop:
                                ops.append((k, x + TAP_FRAMES, stop, False))
                        add(f"taps {name} {t}x{span}/{period}", t, tuple(ops))
        # A tap of a direction and an A after it, as one edit, where no
        # direction is held from there to the loss: the turn alone changes
        # a sprite, the A alone talks to nothing (536,717). An A held there
        # is let go first (663,672: DOWN to IVYSAUR and A on it in the party
        # menu, where the edit before held A on through the loss). So is a
        # direction held the same from 2 frames before the tap through the
        # loss, from there (856,975: DOWN read held on through USE/TOSS
        # opening, where the video's player tapped DOWN to TOSS and A).
        pad = 0
        for k in PAD:
            pad |= 1 << k
        a = BUTTONS.index("a")
        for k in PAD:
            for t in range(max(lo, lost - TALK_BEFORE), min(hi, lost)):
                if t % GRID:
                    continue
                held = masks[max(t - 2, 0):min(lost + 1, n)] & pad
                if held.any() and not (held[0] and (held == held[0]).all()):
                    continue
                held_a = (masks[t:lost] >> a & 1).any()
                for gap in TALK_GAPS:
                    if t + gap >= lost:
                        continue
                    # (The ops of an edit touch a frame's button once.)
                    let_go = ((a, t, t + gap, False),
                              (a, t + gap + TAP_FRAMES, lost, False)) if held_a else ()
                    for j in PAD:
                        if held.any() and held[0] >> j & 1:
                            let_go += (((j, t - 2, t, False), (j, t + TAP_FRAMES, lost, False))
                                       if j == k else ((j, t - 2, lost, False),))
                    ops = let_go + ((k, t, min(t + TAP_FRAMES, n), True),
                                    (a, t + gap, min(t + gap + TAP_FRAMES, n), True))
                    add(f"talk {BUTTONS[k]} {t}/{gap}", t, ops)
        # Every press starting in a span, of any button: 181,914 in Mt.
        # Moon, after the Super Nerd's battle, the IDM read A and START at
        # 0.8 for 100 frames, and 3 UPs and 5 STARTs the video's player
        # never pressed each played a few frames on alone.
        presses = sorted((s, e, k) for k in range(8) for s, e in runs(masks, k))
        dropped: set[tuple] = set()
        for t in sorted({s for s, _, _ in presses if lo <= s < hi}):
            for span in QUIET:
                ops = tuple((k, s, e, False) for s, e, k in presses if t <= s < t + span)
                if len(ops) >= 2 and ops not in dropped:
                    dropped.add(ops)
                    add(f"quiet all {t}x{span}", t, ops)
    return out


def screened(masks: np.ndarray, held_p: np.ndarray, onset_p: np.ndarray, lost: int,
             window: int, also: tuple[int, int] | None, cap: int,
             went_off: int | None = None) -> list[Candidate]:
    """The `screen`ed `candidates` of the window and, given `also`, those of
    the window and `also` together on top: the edits where a difference
    began come in addition to the window's, never in their place (263,750:
    the A on DOUBLE KICK's "It's super effective!" 125 frames before the
    loss, crowded out by 800 likelier edits where the difference began, 850
    frames back). And, given `went_off` -- where the replay went out of
    sync in a run the judge forgave before the loss -- every move of each
    start and end up to BANDS[0] frames from it, either side: what the
    replay played there first differed (474,053:
    "IVYSAUR hacked away with CUT!" stays 17 frames past the A that closes
    it; the A 16 frames sooner, 66 frames before the loss, was screened
    out). Likelier first."""
    every = candidates(masks, held_p, onset_p, lost, window)
    kept = screen(every, cap, lost=lost)
    if also is not None:
        names = {c.what for c in kept}
        kept += [c for c in screen(candidates(masks, held_p, onset_p, lost, window, also), cap,
                                   lost=lost) if c.what not in names]
    # Every tap train, bridge, talk and broken press dropped: few, and each
    # the whole of a menu's moves, a walk's, a turn and its A or a press's
    # pieces at once, which no edit of a press finds one by one (474,881;
    # 478,516; 536,717; 1,115,312).
    names = {c.what for c in kept}
    kept += [c for c in every if c.what.startswith(("taps ", "bridge ", "talk ", "drop pieces ", "flip "))
             and c.what not in names]
    if went_off is not None:
        names = {c.what for c in kept}
        kept += [c for c in every if c.what not in names and c.what.split(" ", 1)[0] in ("start", "end")
                 and abs(int(c.what.split(" ")[2].split("->")[0]) - went_off) <= BANDS[0]]
    return sorted(kept, key=lambda c: (-c.prior, abs(lost - c.first)))


def _group(c: Candidate) -> tuple[str, str]:
    """(kind, button) of an edit; a swap's target is part of its kind, so
    no button a press may turn into crowds out another, and so is a quiet
    span's length: the presses of a burst are not those of its first."""
    kind, rest = c.what.split(" ", 1)
    word = rest.split(" ")[0]
    if kind == "quiet":
        return f"{kind} x{rest.rsplit('x', 1)[1]}", word
    if kind == "late":
        return kind, rest.split("@")[0]
    return kind, word if kind == "swap" else word.split("->")[0]


def again(what: str, ops: tuple, gain: int) -> tuple[str, tuple] | None:
    """An added press made again `gain` frames later: its name and ops, or
    None for any other edit. A press that played `gain` frames further is
    likely one of a run the IDM missed alike (355,908: a shop's quantity
    counts up one an UP tap, the video's player tapping ten times)."""
    parts = what.split(" ")
    if len(parts) != 3 or parts[0] != "add":
        return None
    t, _, length = parts[2].partition("x")
    return (f"add {parts[1]} {int(t) + gain}" + (f"x{length}" if length else ""),
            tuple((k, lo + gain, hi + gain, on) for k, lo, hi, on in ops))


BANDS =(30, 100, 300)    # frames before the loss: edits nearer it are likelier causes
# Start frames a group keeps in the band next to the loss: a grid's worth
# across it, as a press can take 20 frames to show (132,762).
NEAR_STARTS = BANDS[0] // GRID + 1


def _place(c: Candidate) -> int:
    """Where an edit acts: a moved start or end's new frame, else its first
    frame. Every later start of a press has the old start as its first
    frame, and is not one place (167,794: the RIGHT's start moved 8 later,
    behind the likeliest, moved 1)."""
    kind, rest = c.what.split(" ", 1)
    if kind == "late":
        return int(rest.rsplit("@", 1)[1])
    return int(rest.rsplit("->", 1)[1]) if kind in ("start", "end") else c.first


def _band(c: Candidate, lost: int | None) -> int:
    if lost is None:
        return 0
    # A late swap acts where its press starts (448,048: 16 frames in).
    distance = max(lost - (_place(c) if c.what.startswith("late ") else c.first), 0)
    return next((i for i, edge in enumerate(BANDS) if distance <= edge), len(BANDS))


def screen(cands: list[Candidate], cap: int, lost: int | None = None) -> list[Candidate]:
    """At most about `cap` candidates. First the top few of every (kind,
    button) group and, given `lost`, every distance band before it -- the
    model can be confidently wrong, so no kind of fix may be crowded out,
    and a flat prior must not push out the edits next to the loss. Then the
    rest. Order: likelier first, then nearer the loss -- except, for a
    group's places in the band next to the loss, nearer first: the model
    was sure there, and that is where it went wrong (74,665: DOWN at 0.95
    where the video's player walks on up, its swap to UP the least likely
    of four) -- and there its likeliest edit at each start frame (a moved
    start or end's: its new frame, `_place`), for NEAR_STARTS of them: a
    tap and a hold at one frame are not two places."""
    def order(c):
        return (-c.prior, abs(lost - c.first) if lost is not None else 0)

    def places(c):
        if lost is not None and _band(c, lost) == 0:
            return (abs(lost - c.first), -c.prior)
        return order(c)

    ranked = sorted(cands, key=order)
    per_group = max(1, cap // (48 * (len(BANDS) + 1 if lost is not None else 1)))
    per_group = max(per_group, 2 if lost is None else 1)
    kept, counts, starts = [], {}, set()
    for c in sorted(cands, key=places):
        band = _band(c, lost)
        g = _group(c) + (band,)
        if lost is not None and band == 0:
            if (g, _place(c)) in starts or counts.get(g, 0) >= NEAR_STARTS:
                continue
            starts.add((g, _place(c)))
        elif counts.get(g, 0) >= per_group:
            continue
        counts[g] = counts.get(g, 0) + 1
        kept.append(c)
    chosen = {id(c) for c in kept}
    for c in ranked:
        if len(kept) >= cap:
            break
        if id(c) not in chosen:
            kept.append(c)
    # A kept split brings the other cuts around its onset peak: the prior
    # leans to where the IDM was least sure the press was held, which says
    # nothing of where it came again (351,501: 351,271 kept, the video's
    # player's UP again at 351,275).
    kin = {c.kin for c in kept if c.kin is not None}
    chosen = {id(c) for c in kept}
    kept += [c for c in cands if c.kin in kin and id(c) not in chosen]
    return sorted(kept, key=order)
