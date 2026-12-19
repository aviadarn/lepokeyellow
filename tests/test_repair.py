import numpy as np
import pytest

from poke.synth import BUTTONS
from scripts.label_video import TAP_FRAMES
from scripts.repair_labels import latest, runs

A, UP = 1 << BUTTONS.index("a"), 1 << BUTTONS.index("up")
B = 1 << BUTTONS.index("b")
DOWN = 1 << BUTTONS.index("down")


def test_runs_find_every_held_stretch():
    masks = np.array([0, A, A, 0, A | UP, UP, 0, A], np.int64)
    assert runs(masks, BUTTONS.index("a")) == [(1, 3), (4, 5), (7, 8)]
    assert runs(masks, BUTTONS.index("up")) == [(4, 6)]


def test_latest_snapshot_is_before_the_edit():
    snaps = [(0, "s0"), (20, "s20"), (40, "s40")]
    assert latest(snaps, 39)[1] == "s20"
    assert latest(snaps, 40)[1] == "s40"
    assert latest(snaps, -5)[1] == "s0"


def _held(n):
    return np.full((n, 8), 0.5, np.float32)


class _FakeReplayer:
    e, offset = 0, 0

    def save(self):
        return None

    def step(self):
        # A frame played and not judged, as a real one's going into a write.
        self.e += 1
        return None


def _fake_search(truth, limit):
    """A Search whose 'emulator' loses sync RUN frames after the first frame
    where the buttons differ from `truth`."""
    from scripts.repair_labels import RUN, Search

    class Fake(Search):
        def play(self, snapshot, masks, stop_at, record=False, **_):
            diff = np.flatnonzero(masks[:stop_at] != truth[:stop_at])
            return int(min(diff[0] + RUN, stop_at)) if len(diff) else stop_at

    return Fake(_FakeReplayer(), None, limit)


def test_repair_adds_missed_taps_and_drops_false_ones():
    from scripts.repair_labels import repair

    n = 1200
    truth = np.zeros(n, np.int64)
    truth[300:305] = A            # a tap the model missed
    truth[700:760] = A            # a hold through text
    decoded = np.zeros(n, np.int64)
    decoded[500:505] = A          # a tap the model invented
    onset = np.zeros((n, 8), np.float32)
    onset[700, BUTTONS.index("a")] = 0.3   # the head's weak hint, off the 6-frame grid
    search = _fake_search(truth, n)
    masks, lost, edits = repair(search, decoded, _held(n), onset, search.base(decoded, 0), n,
                                max_edits=10, max_backtracks=3)
    assert lost == n and np.array_equal(masks, truth)


def test_repair_hands_each_further_reach_to_progress():
    # 2026-11-10: a run the watchdog stopped lost 3,400 verified frames, as
    # the labels were written only at the end. Each further reach goes to
    # `progress`, which saves it.
    from scripts.repair_labels import repair

    n = 1200
    truth = np.zeros(n, np.int64)
    truth[300:305] = A
    truth[700:760] = A
    decoded = np.zeros(n, np.int64)
    onset = np.zeros((n, 8), np.float32)
    onset[700, BUTTONS.index("a")] = 0.3
    search = _fake_search(truth, n)
    seen = []
    masks, lost, edits = repair(search, decoded, _held(n), onset,
                                search.base(decoded, 0), n, max_edits=10, max_backtracks=3,
                                progress=lambda m, at, e, w: seen.append((at, m.copy(), e)),
                                progress_every=1)
    reaches = [at for at, _, _ in seen]
    assert reaches == sorted(set(reaches)) and reaches[-1] == lost == n
    assert np.array_equal(seen[-1][1], truth) and seen[-1][2] == edits


def test_progress_waits_for_progress_every_frames():
    from scripts.repair_labels import repair

    n = 1200
    truth = np.zeros(n, np.int64)
    for k in range(6):
        truth[150 + 150 * k:155 + 150 * k] = A     # six missed taps, 150 frames apart
    decoded = np.zeros(n, np.int64)
    search = _fake_search(truth, n)
    start = search.base(decoded, 0)
    seen = []
    repair(search, decoded, _held(n), np.zeros((n, 8), np.float32), start, n,
           max_edits=10, max_backtracks=3,
           progress=lambda m, at, e, w: seen.append(at), progress_every=400)
    assert seen and all(b - a >= 400 for a, b in zip([start] + seen, seen))


def test_beam_finds_two_taps_closer_than_the_margin():
    from scripts.repair_labels import MARGIN, repair

    n = 1200
    truth = np.zeros(n, np.int64)
    truth[300:300 + TAP_FRAMES] = A       # two missed taps 20 frames apart:
    truth[320:320 + TAP_FRAMES] = A       # neither alone gains MARGIN frames
    assert 20 < MARGIN
    onset = np.zeros((n, 8), np.float32)
    search = _fake_search(truth, n)
    decoded = np.zeros(n, np.int64)
    masks, lost, edits = repair(search, decoded, _held(n), onset, search.base(decoded, 0), n,
                                max_edits=10, max_backtracks=3)
    assert lost == n and np.array_equal(masks, truth)


def test_a_rerun_clears_what_the_last_run_verified_past_its_own_reach(tmp_path):
    import h5py

    from scripts.repair_labels import write_repair

    n = 100
    path = tmp_path / "labels.h5"
    with h5py.File(path, "w") as f:
        f["buttons"] = np.zeros(n, np.uint8)
        f["buttons_ruled"] = np.zeros(n, np.uint8)
        f["buttons_repaired"] = np.full(n, A, np.uint8)
        f["verified"] = np.r_[np.ones(80, bool), np.zeros(20, bool)]   # last run: 0-80
    masks = np.zeros(n, np.int64)
    masks[:50] = UP
    with h5py.File(path, "a") as f:
        write_repair(f, "buttons_ruled", masks, first=0, lost=40, limit=90, name="strict",
                     edits=3)
    with h5py.File(path) as f:
        assert f["verified"][:40].all() and not f["verified"][40:].any()
        assert (f["buttons_repaired"][:90] == masks[:90]).all()
        assert (f["buttons_repaired"][90:] == A).all()      # outside the run: untouched
        assert "repair_strict" in f["verified"].attrs


class _FixedLoss:
    """An 'emulator' out of sync on frames 105-134 whatever is pressed: past
    the 20 frames that make it a loss, with a snapshot (120) inside them."""

    def __init__(self):
        self.e, self.offset, self.masks = 0, 0, None

    def save(self):
        return self.e

    def load(self, snapshot):
        self.e = snapshot

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        self.e += 1
        return v, 1.0, TEXT_LIMIT if 105 <= v < 135 else 0


def test_an_edit_after_the_loss_is_still_judged_from_the_loss():
    # An edit at 150 cannot fix frames 105-134; replaying it from the last
    # snapshot before 150 (120) would judge only 120-134, too short to be a
    # loss, and call it a fix.
    from scripts.repair_labels import Search

    search = Search(_FixedLoss(), 0, 1000)
    masks = np.zeros(1000, np.int64)
    lost = search.base(masks, 0)
    assert lost == 105
    late = masks.copy()
    late[150:155] = A
    assert search.reach(late, 150, lost, 1000) == 105


class _SteppedBack:
    """An 'emulator' whose video offset steps back 2 frames at 104, as the
    offset tracker's does: video frames 102 and 103, half out of sync, are
    judged twice. Out of sync for good from 300."""

    def __init__(self):
        self.e, self.offset, self.masks = 0, 0, None

    def save(self):
        return self.e

    def load(self, snapshot):
        self.e = snapshot

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e - 2 * (self.e >= 104)
        self.e += 1
        if 100 <= v < 104:
            return v, 0.85, None
        return v, 1.0, TEXT_LIMIT if v >= 300 else 0


def test_a_video_frame_judged_twice_costs_once():
    # 698,562: the offset tracker stepped back 2 frames at 698,441 and
    # 698,483, the frames there judged twice on a replay and counted twice,
    # once on the recorded path's: the DOWN that picks the video's B4F in an
    # elevator came out 0.12 farther from the video than the labels, its
    # every frame as near or nearer, and LUCKY turned it down.
    from scripts.repair_labels import Search

    search = Search(_SteppedBack(), 0, 1000)
    masks = np.zeros(1000, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    before = sum(c for u, c in search.base_cost.items() if 50 <= u < lost)
    same = masks.copy()
    same[60:65] = A
    assert search.reach(same, 60, lost, 1000, cost_from=50) == lost
    assert search.last_before == pytest.approx(before)
    assert search.last_off == sum(1 for u in search.unsynced if 50 <= u < lost)


def test_children_replay_from_before_the_original_loss():
    # Review focus: every replay starts at or before the first frame where
    # its buttons differ from the recorded path, however deep in the beam.
    from scripts.repair_labels import Search, beam

    search = Search(_FixedLoss(), 0, 1000)
    masks = np.zeros(1000, np.int64)
    lost = search.base(masks, 0)
    played = []
    inner = search.play

    def watched(snapshot, edited, stop_at, record=False, **rejoin):
        differ = np.flatnonzero(edited != masks)
        played.append((snapshot, int(differ[0]) if differ.size else None))
        return inner(snapshot, edited, stop_at, record, **rejoin)

    search.play = watched
    assert beam(search, masks, _held(1000), np.zeros((1000, 8), np.float32), lost, 1000,
                depth=3) is None
    assert played and all(first is None or snap <= first for snap, first in played)


def test_beam_finds_three_taps_closer_than_the_margin():
    # Typing a name: a missed tap every 10 frames, so even two of them gain
    # less than MARGIN (measured on the naming screen: 12, 9, 12 frames each).
    from scripts.repair_labels import MARGIN, repair

    n = 1200
    truth = np.zeros(n, np.int64)
    for t in (300, 310, 320):
        truth[t:t + TAP_FRAMES] = A
    assert 2 * 10 < MARGIN
    search = _fake_search(truth, n)
    decoded = np.zeros(n, np.int64)
    masks, lost, edits = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                                search.base(decoded, 0), n, max_edits=10, max_backtracks=3)
    assert lost == n and np.array_equal(masks, truth)


def test_beam_makes_a_press_that_got_further_again_within_its_round():
    # 355,908: a shop's quantity counts up one an UP tap, ten taps 9-18
    # frames apart, each playing only as far as the next; a round of 1,900
    # sets took 620 CPU-s a tap, and the budget ran out two taps in.
    from scripts.repair_labels import MARGIN, beam

    n = 2000
    truth = np.zeros(n, np.int64)
    for t in (300, 312, 324, 336, 348):
        truth[t:t + TAP_FRAMES] = UP
    search = _fake_search(truth, n)
    decoded = np.zeros(n, np.int64)
    lost = search.base(decoded, 0)
    found = beam(search, decoded, _held(n), np.zeros((n, 8), np.float32), lost, n, depth=1)
    assert found is not None and found.reach >= lost + MARGIN
    assert found.what == "add up 300 + add up 312 + add up 324"


def test_a_run_of_taps_read_as_a_hold_of_another_button_is_tapped_again():
    # 372,194: a bag list scrolled down, the video's player tapping DOWN 18
    # times about 16 frames apart; the IDM, the items moving up, read UP held
    # throughout. A beam of single edits gains a tap at a time.
    from scripts.repair_labels import repair

    down = 1 << BUTTONS.index("down")
    n = 1200
    truth = np.zeros(n, np.int64)
    for t in range(300, 590, 16):
        truth[t:t + TAP_FRAMES] = down
    decoded = np.zeros(n, np.int64)
    decoded[290:620] = UP
    search = _fake_search(truth, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1,
                            depth=1)
    assert lost == n and np.array_equal(masks, truth)


def test_a_run_of_taps_short_of_the_margin_is_tapped_with_an_a_after_it():
    # 868,071: DOWN tapped down a bag's list to SUPER POTION and A on it,
    # read as UP and RIGHT; the taps alone played 15 frames on, the A after
    # them -- the pick, as a menu's taps end -- 86.
    from scripts.repair_labels import MARGIN, tapped

    down = 1 << BUTTONS.index("down")
    n = 1200
    truth = np.zeros(n, np.int64)
    truth[300:300 + TAP_FRAMES] = down
    truth[312:312 + TAP_FRAMES] = A
    decoded = np.zeros(n, np.int64)
    decoded[290:330] = UP
    search = _fake_search(truth, n)
    lost = search.base(decoded, 0)
    found = tapped(search, decoded, lost, n)
    assert found is not None and found.reach >= lost + MARGIN
    assert found.what.endswith(" + a 312")
    assert np.array_equal(found.masks[:400], truth[:400])


def test_a_run_of_taps_read_as_a_hold_begun_by_a_real_press_keeps_that_press():
    # 636,509: the start menu's UP to ITEM, then DOWN tapped down the bag's
    # list every 15 frames, the IDM reading UP held from that first press on;
    # the pad cleared 40 frames before the loss lost the UP the menu needed.
    from scripts.repair_labels import MARGIN, Search, tapped

    down = 1 << BUTTONS.index("down")
    n = 1200
    truth = np.zeros(n, np.int64)
    truth[290:290 + TAP_FRAMES] = UP
    for t in range(300, 590, 16):
        truth[t:t + TAP_FRAMES] = down
    decoded = np.zeros(n, np.int64)
    decoded[290:620] = UP
    search = _fake_search(truth, n)
    lost = search.base(decoded, 0)
    found = tapped(search, decoded, lost, n)
    assert found is not None and found.reach >= lost + MARGIN
    assert found.what.startswith(f"pad cleared {290 + TAP_FRAMES}-")


def test_a_run_of_taps_read_partly_as_a_is_tapped_with_the_a_cleared():
    # 776,632: a shop's quantity counted up to 10 by UP taps 15 frames
    # apart; the IDM read three, then A and DOWN where the rest are. The
    # pad cleared kept the first A, which bought 4.
    from scripts.repair_labels import MARGIN, tapped

    n = 1200
    truth = np.zeros(n, np.int64)
    for t in range(300, 450, 15):
        truth[t:t + TAP_FRAMES] = UP
    decoded = truth.copy()
    decoded[330:450] = 0
    decoded[333:338] = A
    decoded[344:356] = A
    decoded[347:372] |= 1 << BUTTONS.index("down")
    decoded[397:402] = A
    search = _fake_search(truth, n)
    lost = search.base(decoded, 0)
    found = tapped(search, decoded, lost, n)
    assert found is not None and found.reach >= lost + MARGIN
    assert "a and b" in found.what


def test_a_run_of_taps_after_an_a_press_keeps_that_press_with_the_a_cleared():
    # 826,407: a party menu's SWITCH chosen by an A 40 frames before the
    # loss, then DOWN tapped down the party, read as A and B; A and B
    # cleared from there lost that A, and the menu never moved.
    from scripts.repair_labels import MARGIN, tapped

    n = 1200
    truth = np.zeros(n, np.int64)
    truth[280:290] = A
    for t in range(300, 390, 16):
        truth[t:t + TAP_FRAMES] = 1 << BUTTONS.index("down")
    decoded = truth.copy()
    decoded[295:395] = 0
    decoded[316:321] = A | B
    decoded[348:353] = B
    search = _fake_search(truth, n)
    lost = search.base(decoded, 0)
    assert lost == 320
    found = tapped(search, decoded, lost, n)
    assert found is not None and found.reach >= lost + MARGIN
    assert found.what.startswith("pad, a and b cleared 290-")


def test_a_run_of_taps_is_tapped_past_a_loss_the_judge_dates_back():
    # 833,518: DOWN tapped down a bag's list, read as UP held with DOWN in
    # it; each scroll a run the judge forgives, the loss dated to its first
    # frame, before the tap that ends it. Taps up to RUN frames past the loss.
    from scripts.repair_labels import MARGIN, RUN, Search, tapped

    down = 1 << BUTTONS.index("down")
    n = 1200
    truth = np.zeros(n, np.int64)
    for t in range(300, 590, 16):
        truth[t:t + TAP_FRAMES] = down
    decoded = np.zeros(n, np.int64)
    decoded[290:620] = UP

    class Early(Search):
        def play(self, snapshot, masks, stop_at, record=False, **_):
            diff = np.flatnonzero(masks[:stop_at] != truth[:stop_at])
            return int(min(diff[0] - RUN // 4, stop_at)) if len(diff) else stop_at

    search = Early(_FakeReplayer(), None, n)
    lost = search.base(decoded, 0)
    found = tapped(search, decoded, lost, n)
    assert found is not None and found.reach >= lost + MARGIN


def test_a_run_of_taps_is_tapped_where_each_is_nearest_the_video():
    # 372,194: a DOWN up to 20 frames before the video's player's still plays
    # as far, the judge forgiving the cursor; the earliest of those taps put
    # the frames before the loss 1.6 farther from the video than the labels'.
    from scripts.repair_labels import RUN, Search, repair

    taps = list(range(300, 590, 16))
    down, k = 1 << BUTTONS.index("down"), BUTTONS.index("down")

    class Early(Search):
        def play(self, snapshot, masks, stop_at, record=False, **_):
            ups = [s for s, _ in runs(masks, BUTTONS.index("up")) if s >= 200]
            pressed = [s for s, _ in runs(masks, k) if s >= 200]
            loss, off = stop_at, 0.0
            if ups:
                loss = ups[0] + RUN
            for i, t in enumerate(taps):
                if i >= len(pressed) or not t - 4 <= pressed[i] <= t:
                    loss = min(loss, t + RUN)
                    break
                off += 0.05 * (t - pressed[i])
            if len(pressed) > len(taps):
                loss = min(loss, pressed[len(taps)] + RUN)
            self.last_cost = self.last_before = off
            return min(loss, stop_at)

    n = 1200
    truth = np.zeros(n, np.int64)
    for t in taps:
        truth[t:t + TAP_FRAMES] = down
    decoded = np.zeros(n, np.int64)
    decoded[290:620] = UP
    search = Early(_FakeReplayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1,
                            depth=1)
    assert lost == n and np.array_equal(masks, truth)


def _swap_search(n, first=285, both=(), worse=()):
    """372,810: SELECT on the BICYCLE at the bottom of a bag (`first` to 15
    after) shows only as its hollow cursor, 35-50 frames after `first` out
    of sync on their text alone -- fewer than RUN, forgiven; SELECT at 600
    swaps it with the item on top, where the labels have an A. The A opens
    USE/TOSS (lost 605); a SELECT there alone starts a new swap (lost 621,
    short of MARGIN); the first SELECT alone gains nothing. Frames `both`
    are out of sync either way, `worse` with the first SELECT."""
    from scripts.repair_labels import RUN, Search

    sel = BUTTONS.index("select")

    class Swap(Search):
        def play(self, snapshot, masks, stop_at, record=False, cost_from=None, **_):
            presses = sorted((s, k) for k in range(8) for s, _ in runs(masks, k))
            swapping = any(k == sel and first <= s <= first + 15 for s, k in presses)
            loss = 620                            # the video's SELECT at 600 not pressed
            for s, k in presses:
                if k == sel and first <= s <= first + 15:
                    continue
                if k in (sel, BUTTONS.index("a")) and 590 <= s <= 610:
                    loss = s + 5 if k != sel else (stop_at if swapping else 621)
                else:
                    loss = min(loss, s + RUN)     # any other press loses sync
                break
            text = [] if swapping else list(range(first + 35, first + 51))
            off = [v for v in sorted({*text, *both, *(worse if swapping else ())})
                   if v < min(loss, stop_at)]
            if record:
                self.base_cost.update({v: 0.03 if v in off else 0.0 for v in range(min(loss, stop_at))})
                self.unsynced.update(off)
                self.text_only.update(v for v in off if v in text)
            counted = [v for v in off if cost_from is None or v >= cost_from]
            self.last_cost = self.last_before = 0.03 * len(counted)
            self.last_off = len(counted)
            return min(loss, stop_at)

    return Swap(_FakeReplayer(), None, n)


def _swap_repair(search, n):
    from scripts.repair_labels import repair

    decoded = np.zeros(n, np.int64)
    decoded[600:600 + TAP_FRAMES] = A
    return repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                  search.base(decoded, 0), n, max_edits=10, max_backtracks=1, depth=1)


def test_a_press_whose_only_sign_the_judge_forgave_is_found_with_one_near_the_loss():
    n, sel = 1200, BUTTONS.index("select")
    masks, lost, _ = _swap_repair(_swap_search(n), n)
    assert lost == n
    # Of taps alike, the latest: a press shows within frames (the video's
    # SELECT at 372,441, the earliest that mends 372,432).
    assert runs(masks, sel)[0][0] == 300
    assert (masks[600:600 + TAP_FRAMES] == 1 << sel).all()


def test_a_mended_press_is_judged_near_the_video_from_where_it_mends():
    # 372,810: the first SELECT 350 frames before the loss, beyond the
    # window the beam judges nearness over; the swap mode it starts puts 10
    # frames there out of sync, where its 16 forgiven ones come back.
    n, sel = 1200, BUTTONS.index("select")
    search = _swap_search(n, first=185, both=range(350, 361), worse=range(400, 410))
    masks, lost, _ = _swap_repair(search, n)
    assert lost == n
    assert runs(masks, sel)[0][0] in range(185, 201)


def test_an_npc_step_the_emulator_missed_is_started_where_the_video_shows_it():
    # 383,221: a Game Corner gambler who walks at random stepped down in the
    # video, his patch off the emulator's from 383,149 (149 here); the
    # emulator's stayed, in the player's way. Neither when he steps (his
    # delay) nor which way (hRandomAdd, read the frame he does) alone does.
    from scripts.repair_labels import RANDOM_BYTES, SPRITE_DELAYS, Search, repair

    delay = SPRITE_DELAYS + 16 * 3

    class Gambler(Search):
        def missed_steps(self, masks, lo, lost):
            return [(149, 3)] if lo <= 149 < lost else []

        def play(self, snapshot, masks, stop_at, record=False, writes=None, **_):
            self.last_cost = self.last_before = 0.0
            pairs = [(t, p) for t, ps in (self.writes if writes is None else writes).items()
                     for p in ps]
            ok = (any(143 <= t <= 148 and p == (delay, 1) for t, p in pairs)
                  and any(143 <= t <= 148 and p == (RANDOM_BYTES[0], 185) for t, p in pairs))
            return stop_at if ok else min(221, stop_at)

    n = 1200
    decoded = np.zeros(n, np.int64)
    search = Gambler(_FakeReplayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1,
                            depth=1)
    assert lost == n
    assert any((delay, 1) in ps and (RANDOM_BYTES[0], 185) in ps
               for t, ps in search.writes.items() if 143 <= t <= 148)


def test_an_npc_step_that_only_gets_nearer_the_video_is_completed_by_the_beam():
    # 1,140,928: after a door, a PIKACHU in the room wandered off the
    # video's from 1,140,638; the video's player walked up to it and
    # talked ("PIKACHU: Pikaa"), the A missed by the IDM. Its step written
    # keeps it where the video's is but plays no further alone -- nothing
    # to talk to without the A -- and the A alone talks to no one.
    from scripts.repair_labels import COST_SPAN, RANDOM_BYTES, SPRITE_DELAYS, Search, repair

    delay = SPRITE_DELAYS + 16 * 2

    class Room(Search):
        def missed_steps(self, masks, lo, lost):
            return [(149, 2)] if lo <= 149 < lost else []

        def play(self, snapshot, masks, stop_at, record=False, writes=None, **_):
            pairs = [(t, p) for t, ps in (self.writes if writes is None else writes).items()
                     for p in ps]
            there = any(143 <= t <= 148 and p == (RANDOM_BYTES[0], 160) for t, p in pairs) and any(
                143 <= t <= 148 and p == (delay, 1) for t, p in pairs)
            talked = bool((masks[205:216] & A).any())
            loss = min(stop_at if there and talked else 221, stop_at)
            off = 0.0 if there else 0.8 / COST_SPAN
            if record:
                self.base_cost.update({v: off for v in range(loss)})
            self.last_cost = self.last_before = off * COST_SPAN
            return loss

    n = 1200
    decoded = np.zeros(n, np.int64)
    search = Room(_FakeReplayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1)
    assert lost == n
    assert (masks[205:216] & A).any()


def test_an_npc_step_that_keeps_him_where_the_video_shows_is_completed_before_one_that_plays_further():
    # 585,935: a boy who walks at random in a Pokemon Center stood by the
    # counter in the video, facing it; the emulator's stepped down, then
    # left into the player's way. Written to step down sooner (hRandomAdd
    # 106) he played 59 frames on -- off the video's all along, unseen
    # under the share's slack -- and blocked the player 300 frames later.
    # Written to face the counter (101) he stays where the video's does,
    # 17 frames on: the player's LEFT, held on into the boy, ends sooner.
    from scripts.repair_labels import COST_SPAN, RANDOM_BYTES, SPRITE_DELAYS, Search, repair

    left = BUTTONS.index("left")
    delay = SPRITE_DELAYS + 16 * 2

    class Boy(Search):
        def missed_steps(self, masks, lo, lost):
            return [(149, 2)] if lo <= 149 < lost else []

        def play(self, snapshot, masks, stop_at, record=False, writes=None, **_):
            pairs = [(t, p) for t, ps in (self.writes if writes is None else writes).items()
                     for p in ps]
            wrote = {p[1] for t, p in pairs if 143 <= t <= 148 and p[0] == RANDOM_BYTES[0]
                     and any(q == (delay, 1) for u, q in pairs if u == t)}
            ends = [e for s, e in runs(masks, left) if s <= 200 < e]
            stays, down = 101 in wrote, 106 in wrote
            if stays:
                loss = stop_at if ends and ends[0] < 236 else 235
            elif down:
                loss = 260
            else:
                loss = 221
            loss = min(loss, stop_at)
            off = 0.0 if stays else 0.8 / COST_SPAN
            if record:
                self.base_cost.update({v: off for v in range(loss)})
            self.last_cost = self.last_before = off * COST_SPAN
            return loss

    n = 1200
    decoded = np.zeros(n, np.int64)
    decoded[190:236] = 1 << left
    search = Boy(_FakeReplayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=0,
                            depth=1)
    assert lost == n
    assert any((RANDOM_BYTES[0], 101) in ps for t, ps in search.writes.items() if 143 <= t <= 148)


def test_an_npc_that_turns_the_video_shows_turned_is_turned_where_it_does():
    # 477,454 on Route 6: a trainer who turns at random faced down in the
    # video from about 477,437, his patch off the emulator's from 477,435;
    # the emulator's turned left at 477,440 and spotted the player. Its
    # facing, written a few frames after the patch is off (his delay held
    # or not), plays on; his delay and the random bytes before it do not
    # -- the turn draws its next delay too.
    from scripts.repair_labels import SPRITE_MOVEMENTS, SPRITE_PLACE, Search, repair

    k, facing = 6, SPRITE_PLACE[2] + 16 * 6

    class Replayer(_FakeReplayer):
        memory = {SPRITE_MOVEMENTS + 16 * k: 0xFF}

    class Turner(Search):
        def missed_steps(self, masks, lo, lost):
            return [(435, k)] if lo <= 435 < lost else []

        def play(self, snapshot, masks, stop_at, record=False, writes=None, **_):
            self.last_cost = self.last_before = 0.0
            pairs = [(t, p) for t, ps in (self.writes if writes is None else writes).items()
                     for p in ps]
            ok = any(437 <= t <= 440 and p == (facing, 0) for t, p in pairs)
            return stop_at if ok else min(454, stop_at)

    n = 1200
    decoded = np.zeros(n, np.int64)
    search = Turner(Replayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1,
                            depth=1)
    assert lost == n
    assert any((facing, 0) in ps for t, ps in search.writes.items() if 437 <= t <= 440)


def test_an_npc_turn_that_shows_him_as_the_video_does_is_completed_short_of_the_margin():
    # 604,845 on Route 24's grass: a boy who turns at random faced down in
    # the video, the emulator's right; turned down where his patch went
    # off, he plays 20 frames on, where the player's LEFT, held on, ends
    # sooner -- each alone short of MARGIN.
    from scripts.repair_labels import COST_SPAN, SPRITE_MOVEMENTS, SPRITE_PLACE, Search, repair

    k, facing = 2, SPRITE_PLACE[2] + 16 * 2
    left = BUTTONS.index("left")

    class Replayer(_FakeReplayer):
        memory = {SPRITE_MOVEMENTS + 16 * k: 0xFF}

    class Boy(Search):
        def missed_steps(self, masks, lo, lost):
            return [(435, k)] if lo <= 435 < lost else []

        def play(self, snapshot, masks, stop_at, record=False, writes=None, **_):
            pairs = [(t, p) for t, ps in (self.writes if writes is None else writes).items()
                     for p in ps]
            turned = any(437 <= t <= 440 and p == (facing, 0) for t, p in pairs)
            ends = [e for s, e in runs(masks, left) if s <= 460 < e]
            if turned:
                loss = stop_at if ends and ends[0] < 486 else 470
            else:
                loss = 454
            loss = min(loss, stop_at)
            off = 0.0 if turned else 0.8 / COST_SPAN
            if record:
                self.base_cost.update({v: off for v in range(loss)})
            self.last_cost = self.last_before = off * COST_SPAN
            return loss

    n = 1200
    decoded = np.zeros(n, np.int64)
    decoded[440:486] = 1 << left
    search = Boy(Replayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=0,
                            depth=1)
    assert lost == n
    assert any((facing, 0) in ps for t, ps in search.writes.items() if 437 <= t <= 440)


def test_a_completed_npc_turn_gets_a_small_tiers_write_after_the_beams_edit():
    # 604,845: the boy turned down, then the A that closes the girl's talk
    # 3 frames sooner (8 frames on), then the flowers' animation phase.
    from scripts.repair_labels import COST_SPAN, SPRITE_MOVEMENTS, SPRITE_PLACE, Search, repair

    k, facing = 2, SPRITE_PLACE[2] + 16 * 2
    left = BUTTONS.index("left")
    flowers = ((0xFFD8, range(4)),)

    class Replayer(_FakeReplayer):
        memory = {SPRITE_MOVEMENTS + 16 * k: 0xFF, 0xFFD8: 0}

        def load(self, snapshot):
            pass

    class Boy(Search):
        def missed_steps(self, masks, lo, lost):
            return [(435, k)] if lo <= 435 < lost else []

        def play(self, snapshot, masks, stop_at, record=False, writes=None, **_):
            pairs = [(t, p) for t, ps in (self.writes if writes is None else writes).items()
                     for p in ps]
            turned = any(437 <= t <= 440 and p == (facing, 0) for t, p in pairs)
            phased = any(420 <= t <= 480 and p == (0xFFD8, 2) for t, p in pairs)
            ends = [e for s, e in runs(masks, left) if s <= 460 < e]
            ended = bool(ends) and ends[0] < 486
            if turned and ended:
                loss = stop_at if phased else 478
            elif turned:
                loss = 470
            else:
                loss = 454
            loss = min(loss, stop_at)
            off = 0.0 if turned else 0.8 / COST_SPAN
            if record:
                self.base_cost.update({v: off for v in range(loss)})
            self.last_cost = self.last_before = off * COST_SPAN
            return loss

    n = 1200
    decoded = np.zeros(n, np.int64)
    decoded[440:486] = 1 << left
    search = Boy(Replayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=0,
                            depth=1, tiers=(flowers,))
    assert lost == n
    assert any((facing, 0) in ps for t, ps in search.writes.items() if 437 <= t <= 440)
    assert any((0xFFD8, 2) in ps for ps in search.writes.values())


def test_an_npc_coming_into_view_off_the_videos_place_is_moved_while_hidden():
    # 384,838: walking west in the Game Corner, a gambler who walks at random
    # came into view a tile below the video's -- the video's had stepped up
    # on an earlier visit, and the game moves no NPC off the screen. Written
    # onto the tile above while still hidden, he shows where the video's
    # does; his delay and the random bytes are no use, he is not stepping.
    from scripts.repair_labels import SPRITE_PLACE, Search, repair

    k = 2
    # Shown at 236; written at 197 going into it: screen y 124 and x 244,
    # facing down, 8 and 8 from home, on map y 12 and x 9 (each + 4).
    want = {(a + 16 * k, value) for a, value in zip(SPRITE_PLACE, (108, 244, 4, 7, 8, 11, 9))}

    class Arriving(Search):
        def arrivals(self, masks, lo, lost):
            return [(236, k, 197, 0xFE, (124, 244, 0, 8, 8, 12, 9))] if lo <= 236 < lost else []

        def play(self, snapshot, masks, stop_at, record=False, writes=None, **_):
            self.last_cost = self.last_before = 0.0
            at = (self.writes if writes is None else writes).get(197, ())
            return stop_at if want <= set(at) else min(238, stop_at)

    n = 1200
    decoded = np.zeros(n, np.int64)
    search = Arriving(_FakeReplayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1,
                            depth=1)
    assert lost == n
    assert want <= set(search.writes.get(197, ()))


def test_an_npc_coming_into_view_off_the_videos_place_that_then_stands_is_held_there():
    # 385,667: a Game Corner gambler came into view a tile above the video's
    # and, his delay run out 35 frames on, walked up and on; the video's
    # stood where he showed for 200 frames. Moved alone he walks off it, so
    # his delay is written its longest too, while still hidden.
    from scripts.repair_labels import SPRITE_DELAYS, SPRITE_PLACE, Search, repair

    k = 3
    # Shown at 297; written at 258 going into it: screen y 28 and x 180,
    # facing down, 10 and 8 from home, on map y 13 and x 13 (each + 4).
    moved = {(a + 16 * k, value) for a, value in zip(SPRITE_PLACE, (44, 180, 0, 11, 8, 14, 13))}
    held = (SPRITE_DELAYS + 16 * k, 0x7F)

    class Standing(Search):
        def arrivals(self, masks, lo, lost):
            return [(297, k, 258, 0xFE, (28, 180, 0, 10, 8, 13, 13))] if lo <= 297 < lost else []

        def play(self, snapshot, masks, stop_at, record=False, writes=None, **_):
            self.last_cost = self.last_before = 0.0
            at = set((self.writes if writes is None else writes).get(258, ()))
            return stop_at if moved <= at and held in at else min(300, stop_at)

    n = 1200
    decoded = np.zeros(n, np.int64)
    search = Standing(_FakeReplayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1,
                            depth=1)
    assert lost == n
    assert moved <= set(search.writes.get(258, ())) and held in search.writes[258]


def test_an_npc_that_turns_is_turned_the_frame_after_it_comes_into_view():
    # 477,454 on Route 6: a trainer who turns at random came into view at
    # 477,415 facing left, and spotted the player; the video's faced up.
    # Coming into view the game draws his facing and delay afresh, so what
    # was written while he was hidden is gone: he is turned, his delay held,
    # the frame after he shows.
    from scripts.repair_labels import SPRITE_DELAYS, SPRITE_PLACE, Search, repair

    k = 6
    turned = {(SPRITE_PLACE[2] + 16 * k, 4), (SPRITE_DELAYS + 16 * k, 0x7F)}

    class Turning(Search):
        def arrivals(self, masks, lo, lost):
            return [(415, k, 376, 0xFF, (28, 212, 0, 8, 8, 30, 23))] if lo <= 415 < lost else []

        def play(self, snapshot, masks, stop_at, record=False, writes=None, **_):
            self.last_cost = self.last_before = 0.0
            at = set((self.writes if writes is None else writes).get(416, ()))
            return stop_at if turned <= at else min(454, stop_at)

    n = 1200
    decoded = np.zeros(n, np.int64)
    search = Turning(_FakeReplayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1,
                            depth=1)
    assert lost == n
    assert turned <= set(search.writes.get(416, ()))


def test_an_npc_coming_into_view_is_placed_before_missed_steps_are_swept():
    # 385,667: five NPCs' patches were off the video's into the loss, and
    # their steps' sweep (6 leads of 256 random bytes each) took the budget
    # the place that passed it, 19 CPU-s, was waiting behind.
    from scripts.repair_labels import SPRITE_DELAYS, SPRITE_PLACE, Search, repair

    k = 3
    moved = {(a + 16 * k, value) for a, value in zip(SPRITE_PLACE, (44, 180, 0, 11, 8, 14, 13))}

    class Both(Search):
        swept = 0

        def missed_steps(self, masks, lo, lost):
            return [(290, 7)] if lo <= 290 < lost else []

        def arrivals(self, masks, lo, lost):
            return [(297, k, 258, 0xFE, (28, 180, 0, 10, 8, 13, 13))] if lo <= 297 < lost else []

        def play(self, snapshot, masks, stop_at, record=False, writes=None, **_):
            self.last_cost = self.last_before = 0.0
            pairs = {p for ps in (self.writes if writes is None else writes).values() for p in ps}
            self.swept += (SPRITE_DELAYS + 16 * 7, 1) in pairs
            return stop_at if moved <= pairs else min(300, stop_at)

    n = 1200
    decoded = np.zeros(n, np.int64)
    search = Both(_FakeReplayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1,
                            depth=1)
    assert lost == n
    assert search.swept == 0


def test_strength_pushes_the_labels_cut_short_are_held_on_one_after_the_other():
    # 1,338,944 in Victory Road: the video's player held RIGHT into a
    # boulder with STRENGTH on and pushed it a tile; the labels let go as
    # the step before it ended, so the emulator's stayed -- a boulder's
    # patch, off the video's under the share's slack for 300 frames. Held
    # on, it is pushed, and the next push (UP, read as a tap with an A,
    # started a few frames late) then loses sync sooner; held on alone and
    # sooner too, both play on.
    from scripts.repair_labels import Search, repair

    RIGHT = 1 << BUTTONS.index("right")
    n = 1200

    def first_done(masks):
        return bool((masks[100:119] & RIGHT).all())

    def second_done(masks):
        # The video's UP from 397, a few frames before the labels' tap.
        return bool((masks[397:407] & UP).all()) and not (masks[397:407] & A).any()

    class Boulders(Search):
        def pushes(self, masks, lo, lost):
            out = [(111, BUTTONS.index("right"), 100)] if lo <= 111 < lost else []
            if first_done(masks) and lo <= 403 < lost:
                out.append((403, BUTTONS.index("up"), 400))     # the boulder moved in front
            return out

        def play(self, snapshot, masks, stop_at, record=False, writes=None, cost_from=None,
                 rejoin_reach=None, **_):
            late = bool((masks[400:407] & UP).all()) and not (masks[400:407] & A).any()
            if first_done(masks) and (second_done(masks) or late):
                reach = stop_at
            elif first_done(masks):
                reach = min(450, stop_at)            # sooner, the second push now in the way
            else:
                reach = min(500, stop_at)
            near = 0.016                              # a boulder's patch off the video's
            if first_done(masks):
                # Pushed late, the walk after it a frame off: on, by luck.
                near = 0.05 if late and not second_done(masks) else 0.0
            if record:
                self.base_cost = {v: near for v in range(0, reach)}
            until = reach if rejoin_reach is None else min(reach, rejoin_reach)
            self.last_before = sum(near for v in range(cost_from or 0, until))
            self.last_cost = self.last_before
            return reach

    decoded = np.zeros(n, np.int64)
    decoded[100:112] = RIGHT
    decoded[400:404] = UP | A
    search = Boulders(_FakeReplayer(), None, n)
    assert search.base(decoded, 0) == 500
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            500, n, max_edits=10, max_backtracks=1, depth=1)
    assert lost == n
    assert first_done(masks) and second_done(masks)


def test_a_push_is_a_d_pad_run_that_leaves_the_player_facing_a_boulder_with_strength_on():
    from scripts.repair_labels import (MOVEMENT_BYTE_2, PLAYER_FACING, PLAYER_X, PLAYER_Y,
                                       SPRITE_MAP_X, SPRITE_MAP_Y, SPRITE_PICTURES, STRENGTH_FLAGS,
                                       Search)

    RIGHT = 1 << BUTTONS.index("right")

    class Memory(_FakeReplayer):
        def __init__(self, strength, boulder):
            self.memory = np.zeros(0x10000, np.uint8)
            self.memory[STRENGTH_FLAGS] = 0x79 if strength else 0x78
            self.memory[PLAYER_FACING], self.memory[PLAYER_Y], self.memory[PLAYER_X] = 12, 16, 7
            k = 5
            self.memory[SPRITE_PICTURES + 16 * k] = 73
            self.memory[SPRITE_MAP_Y + 16 * k], self.memory[SPRITE_MAP_X + 16 * k] = 20, 12
            self.memory[MOVEMENT_BYTE_2 + 2 * (k - 1)] = 0x10 if boulder else 0x00

        def frame(self):
            return None

        def load(self, snapshot):
            self.e = 0

        def step(self):
            self.e += 1
            return (self.e - 1, 1.0, 0)

    masks = np.zeros(300, np.int64)
    masks[100:112] = RIGHT
    for strength, boulder, want in ((True, True, [(111, BUTTONS.index("right"), 100)]),
                                    (False, True, []), (True, False, [])):
        search = Search(Memory(strength, boulder), None, 300)
        assert search.pushes(masks, 0, 300) == want


def test_a_walk_among_moving_sprites_is_one_run():
    # 383,221: the Game Corner's slot machines and players animate, and a
    # walk's 2 px shift matched 0.955 of the screen, under scroll's 0.97;
    # a frame standing still matched itself 0.97, any shift 0.8 at most.
    from scripts.repair_labels import scroll_runs

    rng = np.random.default_rng(0)
    img = rng.integers(0, 8, (144, 160)).astype(np.uint8)
    frames = []
    for v in range(120):
        if 40 <= v < 72 and v % 2 == 0:
            img = np.r_[img[2:], rng.integers(0, 8, (2, 160)).astype(np.uint8)]
        noisy = img.copy()
        spots = rng.random(img.shape) < 0.02             # sprites moving on their own
        noisy[spots] = rng.integers(0, 8, int(spots.sum()))
        frames.append(noisy)
    assert scroll_runs(np.stack(frames), 1, 120) == [(40, 70, BUTTONS.index("down"))]


def test_a_ride_the_idm_misread_is_pressed_as_the_video_scrolls():
    # 373,028: the video's player rides the bike north, the town 4 px
    # further down every other frame; the IDM, never shown a bike, read
    # DOWN, RIGHT, an A. The emulator keeps up while UP is held from a few
    # frames before the first and released before the last, nothing else.
    from scripts.repair_labels import Search, repair

    n = 1200
    rng = np.random.default_rng(0)
    img = rng.integers(0, 8, (144, 160)).astype(np.uint8)
    frames = []
    for v in range(n):
        if 300 <= v < 400 and v % 2 == 0:
            img = np.r_[rng.integers(0, 8, (4, 160)).astype(np.uint8), img[:-4]]
        frames.append(img)

    class Riding(_FakeReplayer):
        video = np.stack(frames)

    class Ride(Search):
        def play(self, snapshot, masks, stop_at, record=False, **_):
            self.last_cost = self.last_before = 0.0
            ups = [(s, e) for s, e in runs(masks, BUTTONS.index("up")) if s < 420 and e > 290]
            ok = (len(ups) == 1 and 295 <= ups[0][0] <= 298 and 396 <= ups[0][1] <= 399
                  and not (masks[290:420] & ~UP).any())
            return stop_at if ok else min(298, stop_at)

    decoded = np.zeros(n, np.int64)
    decoded[296:330] = 1 << BUTTONS.index("down")
    decoded[330:360] = 1 << BUTTONS.index("right")
    decoded[360:380] = UP
    decoded[340:345] |= A
    search = Ride(Riding(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1,
                            depth=1)
    assert lost == n
    assert (masks[298:396] == UP).all() and not masks[399:420].any()


def test_a_ride_is_pressed_as_the_video_scrolls_after_an_edit_that_got_nearer():
    # 479,128 on Route 5: "RED got on the BICYCLE!" closed by an A 4 frames
    # later than the video's, and the ride north the IDM read as UP, LEFT,
    # RIGHT, DOWN. The A sooner alone loses where the labels do, nearer the
    # video before it; the d-pad as the video scrolls alone, behind the
    # late A. The scroll's d-pad is tried after each edit that got nearer.
    from scripts.repair_labels import Search, repair

    n = 1200
    rng = np.random.default_rng(0)
    img = rng.integers(0, 8, (144, 160)).astype(np.uint8)
    frames = []
    for v in range(n):
        if 300 <= v < 400 and v % 2 == 0:
            img = np.r_[rng.integers(0, 8, (4, 160)).astype(np.uint8), img[:-4]]
        frames.append(img)

    class Riding(_FakeReplayer):
        video = np.stack(frames)

    class Ride(Search):
        def play(self, snapshot, masks, stop_at, record=False, **_):
            a = [s for s, e in runs(masks, BUTTONS.index("a")) if 270 <= s < 296]
            sooner = bool(a) and a[0] <= 282
            self.last_cost = self.last_before = 0.0 if sooner else 1.0
            if record:                  # the frames before the loss, a little off
                self.base_cost = {v: 0.0 if sooner else 0.05 for v in range(200, 298)}
            ups = [(s, e) for s, e in runs(masks, BUTTONS.index("up")) if s < 420 and e > 290]
            ok = (sooner and len(ups) == 1 and 295 <= ups[0][0] <= 298 and 396 <= ups[0][1] <= 399
                  and not (masks[292:420] & ~UP).any())
            return stop_at if ok else min(298, stop_at)

    decoded = np.zeros(n, np.int64)
    decoded[286:291] = A
    decoded[296:330] = 1 << BUTTONS.index("down")
    decoded[330:360] = 1 << BUTTONS.index("right")
    decoded[360:380] = UP
    search = Ride(Riding(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1,
                            depth=1)
    assert lost == n
    assert (masks[298:396] == UP).all()


def test_beam_turns_a_long_hold_into_a_tap_and_adds_the_missed_a():
    # 2:32 in the video: DOWN released too late, RIGHT read as a 157-frame
    # hold where the player tapped it to turn, and the A that opens the
    # girl's text missed altogether.
    from scripts.repair_labels import repair

    down, right = 1 << BUTTONS.index("down"), 1 << BUTTONS.index("right")
    n = 10_000
    truth = np.zeros(n, np.int64)
    truth[9080:9107] = down
    truth[9120:9120 + TAP_FRAMES] = right
    truth[9140:9140 + TAP_FRAMES] = A
    decoded = np.zeros(n, np.int64)
    decoded[9080:9115] = down
    decoded[9120:9277] = right
    onset = np.zeros((n, 8), np.float32)
    onset[9140, BUTTONS.index("a")] = 0.3
    search = _fake_search(truth, n)
    masks, lost, _ = repair(search, decoded, _held(n), onset, search.base(decoded, 0), n,
                            max_edits=10, max_backtracks=3)
    assert lost == n and np.array_equal(masks, truth)


def test_a_false_press_far_back_is_found_by_widening_the_window():
    # The intro's false A at 1,785 showed ~1,500 frames later.
    from scripts.repair_labels import RUN, Search, repair

    n = 2000
    decoded = np.zeros(n, np.int64)
    decoded[200:205] = A

    class Late(Search):
        def play(self, snapshot, masks, stop_at, record=False, **_):
            return min(1700 + RUN, stop_at) if (masks[200:205] & A).any() else stop_at

    search = Late(_FakeReplayer(), None, n)
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=5, max_backtracks=1)
    assert lost == n and not masks.any()


def test_only_if_better_keeps_a_further_verified_reach(tmp_path):
    import h5py

    from scripts.repair_labels import should_write

    with h5py.File(tmp_path / "labels.h5", "w") as f:
        f["verified"] = np.r_[np.ones(9116, bool), np.zeros(4884, bool)]
        assert not should_write(f, 0, 5000)
        assert not should_write(f, 0, 9000)
        assert should_write(f, 0, 9500)
    with h5py.File(tmp_path / "empty.h5", "w") as f:
        assert should_write(f, 0, 10)


class _Converging:
    """An 'emulator' whose state is the last 6 frames of buttons: an edit
    the game ignores leaves no trace 6 frames after it ends. Out of sync
    from 105 whatever is pressed."""

    def __init__(self):
        self.e, self.offset, self.masks, self.steps = 0, 0, None, 0

    def save(self):
        return self.e

    def load(self, snapshot):
        self.e = snapshot

    def state_key(self):
        return self.masks[max(self.e - 6, 0):self.e].tobytes()

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        self.e += 1
        self.steps += 1
        return v, 1.0, TEXT_LIMIT if v >= 105 else 0


def test_an_edit_that_leaves_no_trace_stops_where_it_rejoins_the_path():
    from scripts.repair_labels import Search

    replayer = _Converging()
    search = Search(replayer, 0, 1000)
    masks = np.zeros(1000, np.int64)
    lost = search.base(masks, 0)
    assert lost == 105
    ignored = masks.copy()
    ignored[40:45] = A
    replayer.steps = 0
    assert search.reach(ignored, 40, lost, 700, last=44) == lost
    assert replayer.steps < 30          # rejoined at 51, not replayed to 125


def test_beam_takes_a_set_as_soon_as_it_beats_the_loss_by_the_margin():
    # Rounds past that only cost time: the repair goes on from the new loss.
    from scripts.repair_labels import beam

    n = 2000
    truth = np.zeros(n, np.int64)
    truth[300:300 + TAP_FRAMES] = A
    truth[805:805 + TAP_FRAMES] = A       # on the 5-frame grid: findable
    search = _fake_search(truth, n)
    decoded = np.zeros(n, np.int64)
    lost = search.base(decoded, 0)
    found = beam(search, decoded, _held(n), np.zeros((n, 8), np.float32), lost, n)
    assert found.what == "add a 300" and found.reach == 825


class _EnablingEdit:
    """2:32 as an 'emulator': the A that opens the girl's text works only
    once RIGHT is no longer held (the player stopped bumping into her). With
    RIGHT held the frames before 9,143 are a little off (the bump); from
    9,143 the video's text box is missing either way, unless both are fixed."""

    def __init__(self):
        self.e, self.offset, self.masks = 0, 0, None

    def save(self):
        return self.e

    def load(self, snapshot):
        self.e = snapshot

    def step(self):
        v = self.e
        self.e += 1
        m = self.masks
        bumping = bool((m[9126:9140] & (1 << BUTTONS.index("right"))).any())
        pressed = bool((m[9136:9146] & A).any()) and not (m[9130:9136] & A).any()
        talking = pressed and not bumping      # a new A press, not one held from before
        if v < 9100 or talking:
            return v, 1.0, 0
        if v < 9143:
            return v, 0.985 if bumping else 0.995, 0
        return v, 0.5, None


def test_beam_finds_a_fix_that_needs_an_edit_which_alone_gains_nothing():
    # Cutting RIGHT to a tap does not move the loss, but it brings the
    # frames before it closer to the video: the beam must keep it and add
    # the A in the next round.
    from scripts.repair_labels import MARGIN, Search, beam

    n = 10_000
    decoded = np.zeros(n, np.int64)
    # (Held up to the loss, not through it: a hold through it is let go
    # with a tap and an A at once -- `talk` -- in one edit.)
    decoded[9120:9143] = 1 << BUTTONS.index("right")
    onset = np.zeros((n, 8), np.float32)
    onset[9140, BUTTONS.index("a")] = 0.3
    search = Search(_EnablingEdit(), 0, n)
    lost = search.base(decoded, 0)
    assert lost == 9143
    found = beam(search, decoded, _held(n), onset, lost, n)
    assert found is not None and found.reach >= lost + MARGIN
    assert "right" in found.what and "add a" in found.what


class _HiddenChoice:
    """137,123: a battle's "Bring out which POKéMON?". The video's player
    moves the cursor DOWN (by 257, held 2 frames or more) and takes PIDGEY
    with A (278-283); the labels have a 1-frame UP at 250, and B with the
    A, which cancels. Without the DOWN the cursor is off on 260-271 -- 12
    frames, forgiven, under 1 % of the screen; the choice shows only from
    400 ("PIKACHU enough!"), two frames off at 385 forgiven before it. An A
    alone there picks PIKACHU, off from 285 ("is already out!"). With
    `lure`, an A on 390-399 plays 7 frames further (137,130), and one on
    290-299 brings 300-339 a little nearer the video, more in share than the
    DOWN does (136,835: the screens' part 46 frames later)."""

    def __init__(self, lure=False):
        self.e, self.offset, self.masks, self.lure = 0, 0, None, lure

    def save(self):
        return self.e

    def load(self, snapshot):
        self.e = snapshot

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        self.e += 1
        m = self.masks
        down = np.count_nonzero(m[240:258] & (1 << BUTTONS.index("down"))) >= 2
        took = bool((m[278:284] & A).any()) and not (m[278:284] & (1 << BUTTONS.index("b"))).any()
        if (260 <= v < 272 and not down) or 385 <= v < 387:
            return v, 0.998, TEXT_LIMIT
        if self.lure and 300 <= v < 340 and not (m[290:300] & A).any():
            return v, 0.995, 0
        if (v >= 285 and took and not down) or (v >= 400 and not (took and down)):
            if not (self.lure and v < 407 and (m[390:400] & A).any()):
                return v, 0.9, None
        return v, 1.0, 0


def test_beam_counts_a_forgiven_difference_well_before_the_loss_as_nearer():
    # The DOWN alone plays no further, but it ends the cursor's forgiven
    # difference 130 frames before the loss: the beam must keep it and
    # drop the B in the next round. The IDM is sure of no DOWN: the UP it
    # saw is where it comes from.
    from scripts.repair_labels import MARGIN, Search, beam

    n = 1000
    decoded = np.zeros(n, np.int64)
    decoded[250] = 1 << BUTTONS.index("up")
    decoded[278:284] = A | 1 << BUTTONS.index("b")
    held = _held(n)
    held[:, BUTTONS.index("down")] = 0.01
    held[250, BUTTONS.index("up")] = 0.9
    search = Search(_HiddenChoice(), 0, n)
    lost = search.base(decoded, 0)
    assert lost == 400
    found = beam(search, decoded, held, np.zeros((n, 8), np.float32), lost, n)
    assert found is not None and found.reach >= lost + MARGIN
    assert "down" in found.what, found.what


def test_beam_keeps_the_set_nearest_the_video_beside_sets_a_few_frames_further():
    # 137,123: A presses at the loss play 7 frames on and took every place
    # in the beam; the DOWN, nearer the video before the loss, got none.
    from scripts.repair_labels import MARGIN, Search, beam

    n = 1000
    decoded = np.zeros(n, np.int64)
    decoded[250] = 1 << BUTTONS.index("up")
    decoded[278:284] = A | 1 << BUTTONS.index("b")
    held = _held(n)
    held[:, BUTTONS.index("down")] = 0.01
    held[250, BUTTONS.index("up")] = 0.9
    search = Search(_HiddenChoice(lure=True), 0, n)
    lost = search.base(decoded, 0)
    assert lost == 400
    found = beam(search, decoded, held, np.zeros((n, 8), np.float32), lost, n)
    assert found is not None and found.reach >= lost + MARGIN
    # From the DOWN in the next round, not after a round on the As (each
    # took 300 s there).
    assert "down" in found.what and "add a" not in found.what, found.what


class _TurnThenTalk:
    """182,025 in Mt. Moon as an 'emulator': the video's player turns LEFT
    to the Super Nerd (on 300-339) and talks to him with A (370-394); out
    of sync from 400 unless both. The turn is a sprite's worth nearer the
    video from where it is made (0.996 against 0.99), but an A on 100-199,
    in the battle's text 250 frames back, where the IDM saw A, brings all of
    300-399 nearer still (0.997), and a turn after it no nearer: its many
    ways took every place in the beam, and the turn was never expanded."""

    def __init__(self):
        self.e, self.offset, self.masks = 0, 0, None

    def save(self):
        return self.e

    def load(self, snapshot):
        self.e = snapshot

    def step(self):
        v = self.e
        self.e += 1
        m = self.masks
        turned = np.flatnonzero(m[300:340] & (1 << BUTTONS.index("left")))
        talked = turned.size and (m[370:395] & A).any()
        if v < 300 or talked:
            return v, 1.0, 0
        if v >= 400:
            return v, 0.5, None
        if (m[100:200] & A).any():
            return v, 0.997, 0
        return v, 0.996 if turned.size and v >= 300 + turned[0] else 0.99, 0


def test_beam_expands_the_best_of_each_button_among_sets_no_further():
    from scripts.repair_labels import MARGIN, Search, beam

    n = 1000
    decoded = np.zeros(n, np.int64)
    held = _held(n)
    held[100:200, BUTTONS.index("a")] = 0.9
    search = Search(_TurnThenTalk(), 0, n)
    lost = search.base(decoded, 0)
    assert lost == 400
    found = beam(search, decoded, held, np.zeros((n, 8), np.float32), lost, n)
    assert found is not None and found.reach >= lost + MARGIN
    assert "left" in found.what and "add a" in found.what, found.what


class _SplitPick:
    """187,831 in Mt. Moon as an 'emulator': a battle's "Bring out which
    POKéMON?", the cursor on row 1. The video's player presses UP (row 0
    from 304) and takes it with A at 314; the labels hold DOWN twice
    (300-303, 305-311: one press the IDM was sure of, split), and the
    choice shows only from 530 ("Go!"). The more rows off the cursor, the
    further off the frame. Both DOWNs dropped are nearest the video before
    the loss, the first swapped to UP next; only that with the second
    dropped takes row 0. Where the labels' MAGIKARP is taken, an A, B or
    START on 480-519 plays 3 frames on ("Go!" cut short)."""

    def __init__(self):
        self.e, self.offset, self.masks, self.cache = 0, 0, None, {}

    def save(self):
        return self.e

    def load(self, snapshot):
        self.e = snapshot

    def rows(self) -> dict:
        key = self.masks[295:316].tobytes()
        if key not in self.cache:
            up, down = 1 << BUTTONS.index("up"), 1 << BUTTONS.index("down")
            m, row, out = self.masks, 1, {}
            for u in range(296, 316):
                out[u] = row
                row += bool(m[u] & down and not m[u - 1] & down) - bool(m[u] & up and not m[u - 1] & up)
                row = min(max(row, 0), 3)
            self.cache[key] = out
        return self.cache[key]

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        self.e += 1
        rows = self.rows()
        start = 1 << BUTTONS.index("start")
        lure = rows[314] == 3 and bool((self.masks[480:520] & (A | B | start)).any())
        if rows[314] != 0 and v >= (533 if lure else 530):
            return v, 0.5, None
        if 300 <= v < 316 and rows[v] != (1 if v < 304 else 0):
            return v, 1.0 - 0.003 * abs(rows[v] - (1 if v < 304 else 0)), TEXT_LIMIT
        return v, 1.0, 0


def test_beam_keeps_the_nearest_set_of_each_button_beside_sets_a_few_frames_further():
    # 187,831: the one place for the set nearest the video went to both
    # DOWNs dropped, which no edit the screen kept could finish, and the
    # first swapped to UP, the drop of the second all it lacked, had none.
    from scripts.repair_labels import MARGIN, Search, beam

    n = 1000
    down = BUTTONS.index("down")
    decoded = np.zeros(n, np.int64)
    decoded[300:304] = decoded[305:312] = 1 << down
    decoded[314:319] = A
    held = _held(n)
    held[:, BUTTONS.index("up")] = 0.05
    held[300:312, down] = 0.8
    held[314:319, BUTTONS.index("a")] = 0.9
    search = Search(_SplitPick(), 0, n)
    lost = search.base(decoded, 0)
    assert lost == 530
    found = beam(search, decoded, held, np.zeros((n, 8), np.float32), lost, n)
    assert found is not None and found.reach >= lost + MARGIN
    # The first DOWN turned to UP, whole or held from later in its run.
    assert "down->up 300-304" in found.what, found.what


class _LuckyPick:
    """188,982 in Mt. Moon as an 'emulator': a battle's move menu, open
    from 440 with the cursor on row 3 (DOUBLE KICK), where the video's
    player leaves it, taking it with A at 463. The labels hold UP from 452
    (GROWL) and A from 461. The enemy's move shows 23 frames after the
    pick, a frame later after a cursor move, and is the video's only for
    the random bytes read at the video's pick -- or, after a move, at 469.
    The move picked shows at 600. `truth` False: no pick without a move
    gets the enemy's move."""

    def __init__(self, truth=True):
        self.e, self.offset, self.masks, self.cache, self.truth = 0, 0, None, {}, truth

    def save(self):
        return self.e

    def load(self, snapshot):
        self.e = snapshot

    def pick(self):
        """(cursor row by frame, row picked, moved, frame picked or None)."""
        key = self.masks[439:480].tobytes()
        if key not in self.cache:
            up, down = 1 << BUTTONS.index("up"), 1 << BUTTONS.index("down")
            m, row, rows, moved, at = self.masks, 3, {}, False, None
            for u in range(440, 480):
                rows[u] = row
                pressed = int(m[u] & ~m[u - 1])
                if pressed & (up | down):
                    new = min(max(row + bool(pressed & down) - bool(pressed & up), 0), 3)
                    moved, row = moved or new != row, new
                elif pressed & A:
                    at = u
                    break
            self.cache[key] = (rows, row, moved, at)
        return self.cache[key]

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        self.e += 1
        if v < 440:
            return v, 1.0, 0
        rows, row, moved, at = self.pick()
        if (at is None or v < at) != (v < 463):
            return v, 0.9, None
        if v < 463:
            return v, 1.0, TEXT_LIMIT if rows[v] != 3 else 0
        shown = at + 23 + moved
        if (at, moved) not in ((463, False), (469, True))[not self.truth:] and v >= shown:
            return v, 0.97, TEXT_LIMIT
        if min(shown, 486) <= v < max(shown, 486):
            return v, 0.9, None
        if row != 3 and v >= 600:
            return v, 0.97, TEXT_LIMIT
        return v, 1.0, 0


def _lucky_pick(truth=True):
    from scripts.repair_labels import Search

    n = 1000
    decoded = np.zeros(n, np.int64)
    decoded[452:470] = 1 << BUTTONS.index("up")
    decoded[461:478] |= A
    held = _held(n)
    held[452:470, BUTTONS.index("up")] = 0.6
    held[461:478, BUTTONS.index("a")] = 0.9
    emulator = _LuckyPick(truth)
    search = Search(emulator, 0, n)
    return emulator, search, decoded, held


def test_beam_passes_over_a_set_that_plays_on_only_farther_from_the_video():
    # 188,982: of the sets past the loss in the first round, the one taken
    # put the pick 7 frames after the video's with the cursor still on
    # GROWL -- the enemy's BITE by luck, the frames before the loss farther
    # from the video than the labels'. The cursor put back on DOUBLE KICK,
    # 1 frame from the video's pick, was a round away.
    from scripts.repair_labels import beam

    emulator, search, decoded, held = _lucky_pick()
    lost = search.base(decoded, 0)
    assert lost == 485
    found = beam(search, decoded, held, np.zeros((len(decoded), 8), np.float32), lost, len(decoded))
    assert found is not None and found.reach == len(decoded)
    emulator.masks = found.masks
    _, row, moved, at = emulator.pick()
    assert (row, moved, at) == (3, False, 463), found.what


def test_beam_takes_a_set_farther_from_the_video_when_no_nearer_one_plays_on():
    from scripts.repair_labels import MARGIN, beam

    emulator, search, decoded, held = _lucky_pick(truth=False)
    lost = search.base(decoded, 0)
    found = beam(search, decoded, held, np.zeros((len(decoded), 8), np.float32), lost, len(decoded))
    assert found is not None and found.reach >= lost + MARGIN
    emulator.masks = found.masks
    assert emulator.pick()[3] == 469, found.what


def test_beam_takes_the_rounds_best_when_its_time_runs_out():
    # 182,025: the round that found the fix was the one the budget ran out
    # in, and its sets were dropped unranked.
    from scripts.repair_labels import MARGIN, Search, beam

    now = [0.0]

    class Late(_EnablingEdit):
        def step(self):
            v, share, text = super().step()
            if v >= 9143 and share == 1.0:
                now[0] = 100.0            # the budget ends with the replay that talks
            return (v, 0.5, None) if v >= 9300 else (v, share, text)

    n = 10_000
    decoded = np.zeros(n, np.int64)
    # (Held up to the loss, not through it: a hold through it is let go
    # with a tap and an A at once -- `talk` -- in one edit.)
    decoded[9120:9143] = 1 << BUTTONS.index("right")
    onset = np.zeros((n, 8), np.float32)
    onset[9140, BUTTONS.index("a")] = 0.3
    search = Search(Late(), 0, n, clock=lambda: now[0])
    lost = search.base(decoded, 0)
    search.deadline = 10.0
    found = beam(search, decoded, _held(n), onset, lost, n)
    assert found is not None and found.reach >= lost + MARGIN
    assert "add a" in found.what


def test_verified_reach_comes_from_a_fresh_replay():
    # The search's snapshot chain is bookkeeping: what is written as
    # verified is where a new emulator, replaying the final labels from the
    # anchor under the same rule, first loses sync.
    from scripts.repair_labels import fresh_reach

    made = []

    def new_replayer():
        made.append(_FixedLoss())
        return made[-1]

    masks = np.zeros(1000, np.int64)
    assert fresh_reach(new_replayer, masks, 0, 1000, judge_from=0) == 105
    assert len(made) == 1 and made[0].masks is masks


def test_a_stuck_point_over_its_budget_ends_the_run():
    # A wall no edit passes (the tile animation at 13,048) must stop the
    # run on its own, not search for hours.
    from scripts.repair_labels import Search, repair

    n = 3000
    plays = []

    class Wall(Search):
        def play(self, snapshot, masks, stop_at, record=False, **_):
            plays.append(1)
            self.last_cost = 0.0
            return min(320, stop_at)

    ticks = iter(range(10**6))
    search = Wall(_FakeReplayer(), None, n, clock=lambda: next(ticks))
    decoded = np.zeros(n, np.int64)
    masks, lost, edits = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                                search.base(decoded, 0), n, max_edits=5, max_backtracks=3,
                                stuck_budget=100)
    assert lost == 320 and not edits and len(plays) < 150


class _HiddenWall:
    """An 'emulator' with one hidden byte: out of sync from 300 unless 0xFFD8
    holds 7 by then (the tile-animation wall at 13,048), and, with `second`,
    out of sync from 500 whatever is done."""

    def __init__(self, second=False):
        self.e, self.offset, self.masks, self.writes = 0, 0, None, {}
        self.memory, self.second = {0xFFD8: 0, 0xD084: 0}, second

    def save(self):
        return self.e, dict(self.memory)

    def load(self, snapshot):
        self.e, memory = snapshot
        self.memory = dict(memory)

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        self.e += 1
        stuck = (v >= 300 and self.memory[0xFFD8] != 7) or (self.second and v >= 500)
        return v, 1.0, TEXT_LIMIT if stuck else 0


class _RunWall(_HiddenWall):
    """167,794 in Mt. Moon: out of sync on 275 to 292 and from 295 -- the
    two frames between in sync by chance, under RUN apart -- unless an A
    from 290 on, which puts 295 on in sync and 293 and 294 out."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        self.e += 1
        a = any(int(self.masks[u]) & A for u in range(290, min(v + 1, 295)))
        out = 275 <= v < 293 or (293 <= v < 295 and a) or (v >= 295 and not a)
        return v, 1.0, TEXT_LIMIT if out else 0


def test_a_replay_from_inside_a_run_out_of_sync_counts_the_run_before_it():
    # The A at 290 is played from the snapshot at 280: counting from there,
    # 15 frames out of sync then in sync, it played on to the end; from the
    # start it loses at 275, and the run's eight times took the budget.
    from scripts.repair_labels import Search

    n = 1000
    search = Search(_RunWall(), (0, {0xFFD8: 0, 0xD084: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 295
    edited = masks.copy()
    edited[290:292] = A
    assert search.reach(edited, 290, lost, n) == 275


def test_a_sweep_from_inside_a_run_out_of_sync_counts_the_run_before_it():
    from scripts.repair_labels import Search, resync

    n = 1000
    search = Search(_RunWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    carried = []
    resync(search, masks, lost, n, (((0xFFD3, range(256)), (0xFFD4, range(256))),),
           sweep=lambda *a, **k: carried.append(k.get("carried")) or [], leads=(10,))
    assert carried and carried[0] == (5, 275)      # the snapshot at 280


def _leads(lost=300):
    """How many write frames the resyncs try before a loss at `lost`."""
    from scripts.repair_labels import RESYNC_LEADS

    return len({max(lost - lead, 0) for lead in RESYNC_LEADS})


class _Reloaded(_HiddenWall):
    """38,174 in Pallet Town: the water's tile is drawn from a counter only
    a write between 200 and 240 reaches -- before, the game sets the counter
    itself (at 200); after, the water has already turned (at 240). Out of
    sync from 300 unless the counter held 9 at 240."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        if v == 200:
            self.memory[0xFFD8] = 0
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 240:
            self.memory["water"] = int(self.memory[0xFFD8] == 9)
        self.e += 1
        return v, 1.0, TEXT_LIMIT if v >= 300 and not self.memory["water"] else 0


def test_a_write_can_go_in_80_frames_before_the_loss():
    from scripts.repair_labels import Search, resync

    n = 1000
    search = Search(_Reloaded(), (0, {0xFFD8: 0, 0xD084: 0, "water": 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    found = resync(search, masks, lost, n, (((0xFFD8, range(21)),),))
    assert found is not None and found.what == "write FFD8=9 @220"


class _GainWall(_HiddenWall):
    """629,851: the game changes a byte at 265 (WARTORTLE's EXP and stat
    exp, "gained 775 EXP. Points!"), between the snapshot at 260 and the
    write at 270; out of sync from 310 unless 0xFFD8 then holds 6 plus that
    byte -- what a tier reading the memory gives, read where it goes in."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 265:
            self.memory[0xD084] = 1
        self.e += 1
        stuck = v >= 310 and self.memory[0xFFD8] != 7
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_tier_reads_the_memory_its_write_goes_into_not_the_snapshots():
    from scripts.repair_labels import Search, resync

    def tier(memory):
        return ((0xFFD8, (6 + memory[0xD084],)),)

    n = 1000
    search = Search(_GainWall(), (0, {0xFFD8: 0, 0xD084: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 310
    found = resync(search, masks, lost, n, (tier,))
    assert found is not None and found.what == "write FFD8=7 @270"


class _LateNpc(_HiddenWall):
    """22,760 in Oak's lab: the girl steps away 120 frames before the player
    talks to her, unless the random byte holds a `still` value at frame 200
    -- and of those only a `steady` one keeps her frames as near the video
    as it is. With `talk`, the video's text opens at 312: the player's A
    must come before, and only reaches a girl who is steady."""

    def __init__(self, talk=False, still=(9,), steady=(9,)):
        super().__init__()
        self.memory = {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0, "npc": 0}
        self.talk, self.still, self.steady = talk, still, steady

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 200:
            self.memory["npc"] = int(self.memory[0xFFD3] in self.still)
        self.e += 1
        stays = bool(self.memory["npc"])
        steady = stays and self.memory[0xFFD3] in self.steady
        talked = steady and bool((self.masks[200:312] & A).any())
        stuck = (v >= 300 and not stays) or (self.talk and v >= 312 and not talked)
        share = 0.99 if 260 <= v < 300 and not steady else 1.0
        return v, share, TEXT_LIMIT if stuck else 0


def _late_npc_search(n=1000, **kw):
    from scripts.repair_labels import Search

    search = Search(_LateNpc(**kw), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0, "npc": 0}), n)
    masks = np.zeros(n, np.int64)
    return search, masks, search.base(masks, 0)


def test_a_write_can_go_in_before_the_screen_shows_the_difference():
    from scripts.repair_labels import resync

    search, masks, lost = _late_npc_search()
    assert lost == 300
    found = resync(search, masks, lost, 1000, (((0xFFD3, range(16)),),))
    assert found is not None and found.what == "write FFD3=9 @140"


def test_a_write_and_an_edit_together_pass_a_wall():
    from scripts.repair_labels import repair

    n = 1000
    search, masks, lost = _late_npc_search(n, talk=True)
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=2, max_window=300,
                            tiers=(((0xFFD3, range(16)),),))
    assert lost == n
    assert edits[0]["edit"].startswith("write FFD3=9 @140 + ")
    assert any((0xFFD3, 9) in pairs for pairs in search.best_writes.values())


def test_writes_short_of_the_margin_are_completed_nearest_the_video_first(monkeypatch):
    # Both 5 and 9 keep the girl a few frames longer; 9 is the nearer
    # change but 5 the steadier, and only the steady one takes the A. And
    # the write + edit comes before the random bytes' whole 65,536.
    import scripts.repair_labels as rl

    n, sizes, tried = 1000, [], []
    search, masks, lost = _late_npc_search(n, talk=True, still=(5, 9), steady=(9,))
    narrow = rl.beam

    def beam(search, *args, **kw):
        tried.append(dict(search.writes))
        return narrow(search, *args, **kw)

    monkeypatch.setattr(rl, "beam", beam)
    sweep = _register_sweep(lambda c: 312 if c[0] in (5, 9) else lost, sizes)
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=2, max_window=300,
                               tiers=(rl.RANDOM,), sweep=sweep)
    assert lost == n and edits[0]["edit"].startswith("write FFD3=9 FFD4=0 @140 + ")
    from_writes = [w for w in tried if w]
    assert from_writes and (0xFFD3, 9) in from_writes[0][140]
    assert 65536 not in sizes


def test_a_write_past_the_loss_is_completed_before_further_leads_are_swept():
    # 100,253: the npc tier's delay at lead 80 plays 11 frames past the
    # loss; the budget ran out sweeping the leads behind it before that
    # write and an edit were tried together.
    import scripts.repair_labels as rl

    n = 1000
    search, masks, lost = _late_npc_search(n, talk=True)
    plays, handed = [], []
    reach = search.reach

    def logged(masks, first, *args, **kw):
        plays.append(first)
        return reach(masks, first, *args, **kw)

    search.reach = logged

    def complete(partials, until=None):
        handed.append([p.what for p in partials])
        return partials[0]

    found = rl.resync(search, masks, lost, n, (((0xFFD3, range(16)),),), complete=complete)
    assert found is not None and found.what == "write FFD3=9 @140"
    assert handed == [["write FFD3=9 @140"]]
    assert 0 not in plays                    # lead 320, at frame 0, never played


class _Noisy(_HiddenWall):
    """Video frames 300-359: every other one did not snap (a battle's flash),
    and with `wrong` the emulator is out of sync from 300 on."""

    def __init__(self, wrong=False):
        super().__init__()
        self.wrong = wrong

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        self.e += 1
        if 300 <= v < 360 and v % 2:
            return v, None, None
        return v, 1.0, TEXT_LIMIT if self.wrong and v >= 300 else 0


def test_a_frame_the_video_cannot_judge_neither_loses_nor_keeps_sync():
    from scripts.repair_labels import Search

    n = 1000
    masks = np.zeros(n, np.int64)
    assert Search(_Noisy(), (0, {0xFFD8: 0, 0xD084: 0}), n).base(masks, 0) == n
    # 20 judged frames out of sync, with frames not judged between them: lost.
    assert Search(_Noisy(wrong=True), (0, {0xFFD8: 0, 0xD084: 0}), n).base(masks, 0) == 300


def test_resync_finds_the_write_that_passes_a_wall():
    from scripts.repair_labels import TILE_ANIMATION, Search, repair

    n = 1000
    search = Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    out, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                              max_edits=5, max_backtracks=2, max_window=300,
                              tiers=(TILE_ANIMATION,))
    assert lost == n and edits[-1]["edit"].startswith("write FFD8=7")
    assert any((0xFFD8, 7) in pairs for pairs in search.best_writes.values())


def test_backtracking_removes_a_committed_write():
    from scripts.repair_labels import TILE_ANIMATION, Search, repair

    n = 1000
    search = Search(_HiddenWall(second=True), (0, {0xFFD8: 0, 0xD084: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    _, lost, _ = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                        max_edits=5, max_backtracks=1, max_window=300,
                        tiers=(TILE_ANIMATION,))
    assert lost == 500                                   # the write's reach is kept as best
    assert search.writes == {}                           # ... but undone on the stack
    assert any((0xFFD8, 7) in pairs for pairs in search.best_writes.values())


def _labels_file(path, n=1000):
    import h5py

    with h5py.File(path, "w") as f:
        f["buttons"] = np.zeros(n, np.uint8)
        f["buttons_ruled"] = np.zeros(n, np.uint8)
        f["buttons_repaired"] = np.zeros(n, np.uint8)
        f["verified"] = np.zeros(n, bool)
        f["verified_resync"] = np.r_[np.zeros(200, bool), np.ones(100, bool), np.zeros(n - 300, bool)]
        f["state_writes"] = np.array([[250, 0xFFD8, 3], [950, 0xD084, 1]], np.int32)


def test_write_repair_splits_verified_at_the_first_write(tmp_path):
    import h5py

    from scripts.repair_labels import write_repair

    _labels_file(tmp_path / "l.h5")
    with h5py.File(tmp_path / "l.h5", "a") as f:
        write_repair(f, "buttons_ruled", np.zeros(1000, np.int64), 0, 800, 900, "r", 2,
                     writes={500: ((0xFFD8, 7),)})
        assert f["verified"][:500].all() and not f["verified"][500:].any()
        assert f["verified_resync"][500:800].all() and not f["verified_resync"][:500].any()
        assert not f["verified_resync"][800:].any()
        # from the run's start on, only its own write is left (the chain changed)
        assert f["state_writes"][:].tolist() == [[500, 0xFFD8, 7]]


def test_a_run_without_writes_clears_old_writes_in_its_stretch(tmp_path):
    import h5py

    from scripts.repair_labels import write_repair

    _labels_file(tmp_path / "l.h5")
    with h5py.File(tmp_path / "l.h5", "a") as f:
        write_repair(f, "buttons_ruled", np.zeros(1000, np.int64), 0, 600, 900, "r", 0)
        assert f["verified"][:600].all() and not f["verified_resync"][:].any()
        assert f["state_writes"][:].tolist() == []


def test_fresh_reach_applies_the_writes():
    from scripts.repair_labels import fresh_reach

    masks = np.zeros(1000, np.int64)
    assert fresh_reach(_HiddenWall, masks, 0, 1000, judge_from=0) == 300
    assert fresh_reach(_HiddenWall, masks, 0, 1000, judge_from=0,
                       writes={260: ((0xFFD8, 7),)}) == 1000


def test_a_cheap_resync_comes_before_widening_the_window():
    # At 13,048 widening the window to 2,400 frames used the whole budget;
    # the tile tier (168 values) must be tried first.
    import itertools

    from scripts.repair_labels import TILE_ANIMATION, Search, repair

    n = 1000
    ticks = itertools.count()
    search = Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0}), n, clock=lambda: next(ticks))
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=2400,
                            stuck_budget=3000, tiers=(TILE_ANIMATION,))
    assert lost == n and edits[0]["edit"].startswith("write FFD8=7")


def test_the_narrow_beam_leaves_the_resyncs_half_the_budget():
    # Window 1's battle (Mt. Moon): the narrow beam used 860 of the wall's
    # 900 CPU-s; the resyncs after it ran out, and the random tier never ran.
    # Here the narrow beam takes about 2,000 ticks, and the tile tier reaches
    # FFD8=7 at its 57th value.
    import itertools

    from scripts.repair_labels import TILE_ANIMATION, Search, repair

    n = 1000
    ticks = itertools.count()
    search = Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0}), n, clock=lambda: next(ticks))
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            stuck_budget=2040, tiers=(TILE_ANIMATION,))
    assert lost == n and edits[0]["edit"].startswith("write FFD8=7")


def test_the_narrow_beam_is_capped_while_resyncs_wait():
    # 22,760: half of 1,800 CPU-s went to a narrow beam that found nothing,
    # and the write + edit after the resyncs never ran. Nine in ten of the
    # beam's finds took under 330 s (the blackboard at 34,712 took 424).
    import itertools

    from scripts.repair_labels import NARROW_FIRST, TILE_ANIMATION, Search, repair

    n = 1000
    ticks = itertools.count()
    search = Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0}), n, clock=lambda: next(ticks))
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert NARROW_FIRST < 1000                    # the beam here takes about 2,000 ticks
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            stuck_budget=100_000, tiers=(TILE_ANIMATION,))
    assert lost == n and edits[0]["edit"].startswith("write FFD8=7")
    assert next(ticks) < 1500


def test_the_taps_leave_the_resyncs_what_they_are_capped_at(monkeypatch):
    # 835,538: the taps used 1,919 of the wall's 2,400 CPU-s and found
    # nothing; the shift tier, which plays it 117 frames on, never ran.
    # Here the taps take every tick they are given.
    import itertools

    import scripts.repair_labels as rl

    def tapped(search, *args, **kwargs):
        while not search.out_of_time():
            pass
        return None

    monkeypatch.setattr(rl, "tapped", tapped)
    n = 1000
    ticks = itertools.count()
    search = rl.Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0}), n, clock=lambda: next(ticks))
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               stuck_budget=100_000, tiers=(rl.TILE_ANIMATION,))
    assert lost == n and edits[0]["edit"].startswith("write FFD8=7")
    assert next(ticks) < 10_000


def _charged_sweeps(monkeypatch, cpu_per_sweep, slept_per_sweep):
    """Sweep calls (the deadline each was given) under a 100 CPU-s budget,
    when each sweep's workers use `cpu_per_sweep` CPU-s and the Mac sleeps
    `slept_per_sweep` s during it."""
    import scripts.repair_labels as rl

    cpu, awake, wall, calls = [0.0], [0.0], [0.0], []
    monkeypatch.setattr(rl, "children_cpu", lambda: cpu[0])
    monkeypatch.setattr(rl.time, "monotonic", lambda: awake[0])
    monkeypatch.setattr(rl.time, "time", lambda: wall[0])

    def sweep(replayer, snapshot, cap, registers, workers, writes, at, judge_from, run,
              deadline=None, carried=(0, None)):
        calls.append(deadline)
        cpu[0] += cpu_per_sweep
        awake[0] += cpu_per_sweep / workers
        wall[0] += cpu_per_sweep / workers + slept_per_sweep
        return [(0, tuple(values[0] for _, values in registers))]

    n = 1000
    search = rl.Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0}), n,
                       clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    search.deadline = 100.0
    assert rl.resync(search, masks, lost, n, (rl.RANDOM,), workers=4, sweep=sweep) is None
    return calls


def test_a_sweeps_workers_are_charged_to_the_stuck_points_budget(monkeypatch):
    # The workers' CPU is not this process's: what they used is charged.
    calls = _charged_sweeps(monkeypatch, cpu_per_sweep=40.0, slept_per_sweep=0.0)
    assert len(calls) == 3                                  # 40 + 40 + 40 > 100
    assert calls[:2] == [100.0 / 4, 10.0 + 60.0 / 4]       # each told what is left


def test_a_sweep_is_not_charged_the_time_the_mac_slept(monkeypatch):
    # 22,760, second try: one sweep took 974 s, the Mac asleep for most of
    # it; charged that times 4 workers, the stuck point's budget was gone.
    calls = _charged_sweeps(monkeypatch, cpu_per_sweep=4.0, slept_per_sweep=1000.0)
    assert len(calls) == 2 * _leads() + 1        # every lead's registers, then the whole tier


def test_a_costly_resync_comes_before_widening_the_window(monkeypatch):
    # Window 1 (Mt. Moon): widening to 600 and 1,200 frames used the whole
    # budget, so the random tier (a minute's sweep on workers) never ran.
    import scripts.repair_labels as rl

    calls = []
    narrow = rl.beam

    def beam(search, masks, held_p, onset_p, lost, limit, width, depth, window, *rest, **kw):
        calls.append(("beam", window))
        return narrow(search, masks, held_p, onset_p, lost, limit, width, depth, window, *rest, **kw)

    def sweep(replayer, snapshot, cap, registers, workers, writes, at, judge_from, run,
              deadline=None, carried=(0, None)):
        calls.append(("sweep",))
        return [(cap, (7, 0))]

    monkeypatch.setattr(rl, "beam", beam)
    n = 1000
    search = rl.Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD4: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    big = ((0xFFD8, range(40)), (0xFFD4, range(40)))      # 1,600 values: a worker tier
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=2400,
                               tiers=(big,), sweep=sweep)
    assert lost == n and edits[0]["edit"].startswith("write FFD8=7")
    assert calls[:2] == [("beam", 300), ("sweep",)]
    assert ("beam", 600) not in calls


def test_the_window_widens_once_before_a_whole_sweep(monkeypatch):
    # 51,620: the A that chose HEAL was 590 frames before the loss, behind
    # frames too smeared to judge. A beam twice as far back finds it in 36
    # CPU-s; the sweep of all 65,536 random values, before it, took the rest
    # of the wall's budget -- and no whole sweep has yet found a write.
    import scripts.repair_labels as rl

    calls = []
    narrow = rl.beam

    def beam(search, masks, held_p, onset_p, lost, limit, width, depth, window, *rest, **kw):
        calls.append(("beam", window))
        return narrow(search, masks, held_p, onset_p, lost, limit, width, depth, window, *rest, **kw)

    def sweep(replayer, snapshot, cap, registers, workers, writes, at, judge_from, run,
              deadline=None, carried=(0, None)):
        calls.append(("whole",) if all(len(v) > 1 for _, v in registers) else ("register",))
        return [(300, tuple(values[0] for _, values in registers))]

    monkeypatch.setattr(rl, "beam", beam)
    n = 1000
    search = rl.Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD4: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    big = ((0xFFD8, range(40)), (0xFFD4, range(40)))      # 1,600 values: a worker tier
    rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
              max_edits=5, max_backtracks=0, max_window=1200, tiers=(big,), sweep=sweep)
    assert calls[:2] == [("beam", 300), ("register",)]
    assert calls.index(("beam", 600)) < calls.index(("whole",)) < calls.index(("beam", 1200))


def test_a_whole_sweep_still_runs_when_the_window_cannot_widen(monkeypatch):
    import scripts.repair_labels as rl

    calls = []

    def sweep(replayer, snapshot, cap, registers, workers, writes, at, judge_from, run,
              deadline=None, carried=(0, None)):
        calls.append(("whole",) if all(len(v) > 1 for _, v in registers) else ("register",))
        return [(300, tuple(values[0] for _, values in registers))]

    n = 1000
    search = rl.Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD4: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    big = ((0xFFD8, range(40)), (0xFFD4, range(40)))
    rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
              max_edits=5, max_backtracks=0, max_window=300, tiers=(big,), sweep=sweep)
    assert ("whole",) in calls


def test_only_if_better_counts_resync_verified_frames(tmp_path):
    import h5py

    from scripts.repair_labels import should_write

    with h5py.File(tmp_path / "l.h5", "w") as f:
        f["verified"] = np.r_[np.ones(13008, bool), np.zeros(10000, bool)]
        f["verified_resync"] = np.r_[np.zeros(13008, bool), np.ones(7273, bool),
                                     np.zeros(23008 - 20281, bool)]
        assert not should_write(f, 0, 13048)       # a buttons-only 13,048 is not better
        assert should_write(f, 0, 21000)


def test_a_run_clears_every_claim_after_its_start(tmp_path):
    # The replay is chained: once a run changes buttons from `first`, nothing
    # after it stays verified, whatever an older run reached.
    import h5py

    from scripts.repair_labels import write_repair

    _labels_file(tmp_path / "l.h5", n=1000)
    with h5py.File(tmp_path / "l.h5", "a") as f:
        f["verified_resync"][:] = np.r_[np.zeros(700, bool), np.ones(300, bool)]
        write_repair(f, "buttons_ruled", np.zeros(1000, np.int64), 0, 400, 600, "r", 0)
        assert not f["verified_resync"][400:].any() and not f["verified"][400:].any()
        assert f["state_writes"][:].tolist() == []


def test_resync_searches_the_current_labels_within_its_budget():
    # The large tier runs on workers: it must be given the labels being
    # repaired (not the last candidate played), and not start when the
    # stuck point is out of time.
    from scripts.repair_labels import Search, resync

    n = 1000
    seen = []

    def sweep(replayer, snapshot, cap, registers, workers, writes, at, judge_from, run,
              deadline=None, carried=(0, None)):
        seen.append(replayer.masks.copy())
        return []

    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0})
    search = Search(_HiddenWall(), start, n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    other = masks.copy()
    other[50:55] = A
    search.reach(other, 50, lost, n)                  # leaves another candidate's labels
    big = ((0xFFD3, range(40)), (0xFFD4, range(40)))  # 1,600 values: a worker tier
    resync(search, masks, lost, n, (big,), sweep=sweep)
    assert seen and all(np.array_equal(m, masks) for m in seen)
    calls = len(seen)
    search.deadline, search.clock = 0.0, lambda: 1.0  # out of time
    resync(search, masks, lost, n, (big,), sweep=sweep)
    assert len(seen) == calls


def _register_sweep(reach_of, sizes):
    """A sweep that scores each combination with `reach_of` and records how
    many combinations each call was given."""
    import itertools

    def sweep(replayer, snapshot, cap, registers, workers, writes, at, judge_from, run,
              deadline=None, carried=(0, None)):
        combos = list(itertools.product(*[list(values) for _, values in registers]))
        sizes.append(len(combos))
        return sorted(((min(reach_of(c), cap), c) for c in combos), key=lambda r: (-r[0], r[1]))
    return sweep


def test_a_large_tier_is_searched_one_register_at_a_time():
    # Window 1 (Mt. Moon): hRandomAdd decides the encounter, then hRandomSub
    # the species: 256 + 256 replays found what the 65,536 took 8 minutes for.
    from scripts.repair_labels import RANDOM, Search, resync

    n, sizes = 1000, []
    search = Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 117, 0xFFD4: 111}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    found = resync(search, masks, lost, n, (RANDOM,), sweep=_register_sweep(
        lambda c: lost + 600 if c == (119, 97) else lost + 140 if c[0] == 119 else lost, sizes))
    assert found.what.startswith("write FFD3=119 FFD4=97")
    assert sizes == [256, 256]


def test_a_large_tier_falls_back_to_every_combination():
    # Neither register alone plays further: only the pair does.
    from scripts.repair_labels import RANDOM, Search, resync

    n, sizes = 1000, []
    search = Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 117, 0xFFD4: 111}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    found = resync(search, masks, lost, n, (RANDOM,), sweep=_register_sweep(
        lambda c: lost + 600 if c == (3, 5) else lost, sizes))
    assert found.what.startswith("write FFD3=3 FFD4=5 @260")         # at the nearest lead
    assert sizes == [256] * 2 * _leads() + [65536]                 # every lead, then whole


def test_a_one_register_large_tier_is_swept_once_a_lead():
    from scripts.repair_labels import Search, resync

    n, sizes = 1000, []
    search = Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xC000: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert resync(search, masks, lost, n, (((0xC000, range(2000)),),),
                  sweep=_register_sweep(lambda c: lost, sizes)) is None
    assert sizes == [2000] * _leads()


def test_the_dv_tier_has_two_bytes_for_each_party_member():
    from scripts.repair_labels import PARTY_DVS, parse_tiers

    assert parse_tiers("dvs") == (PARTY_DVS,)
    assert PARTY_DVS({0xD162: 1}) == ((0xD185, range(256)), (0xD186, range(256)))
    assert [a for a, _ in PARTY_DVS({0xD162: 2})] == [0xD185, 0xD186, 0xD1B1, 0xD1B2]
    assert PARTY_DVS({0xD162: 0}) == ()
    assert len(PARTY_DVS({0xD162: 0xFF})) == 12           # a count not set yet: six at most


def test_the_enemy_tier_has_its_stats_only_in_a_battle():
    # 24,859: the video's RATTATA tackles Pikachu for 3, the emulator's for
    # 5 -- its attack (9) came from DVs rolled at the encounter, a thousand
    # frames back; written 8, the battle plays on.
    from scripts.repair_labels import ENEMY_STATS, parse_tiers

    assert parse_tiers("enemy") == (ENEMY_STATS,)
    assert ENEMY_STATS({0xD056: 1})[2:6] == ((0xCFF6, range(256)), (0xCFF8, range(256)),
                                             (0xCFFA, range(256)), (0xCFFC, range(256)))
    assert ENEMY_STATS({0xD056: 0}) == ()


def test_the_enemy_tier_has_its_level():
    # 48,225: the video's PIDGEY gives 47 EXP, the emulator's 39 -- 55 x 6 / 7
    # against 55 x 5 / 7. The encounter rolled the same species in another
    # slot, a level apart, and the level's one digit passed the judge all
    # battle; written 6, the battle plays on.
    from scripts.repair_labels import ENEMY_STATS

    assert (0xCFF2, range(256)) in ENEMY_STATS({0xD056: 1})
    assert ENEMY_STATS({0xD056: 0}) == ()


def test_the_enemy_tier_has_the_damage_in_flight():
    # 82,129 in Viridian Forest: the emulator's THUNDERSHOCK does 28 to a
    # PIDGEY of 22 HP; the video's leaves it a sliver. Shown only by the HP
    # bar, the damage worked out and not yet taken is written as it is.
    from scripts.repair_labels import ENEMY_STATS

    assert ENEMY_STATS({0xD056: 1})[0] == (0xD0D7, range(256))    # swept first


def test_the_enemy_dvs_tier_is_each_stat_set_its_dvs_make_while_its_bar_is_full():
    # 154,990 in Mt. Moon: the video's PARAS (:L11) drops to 35 pixels under
    # TACKLE, the emulator's to 36: no HP gives 35 of the emulator's max 28
    # (DVs 88 A1). Its DVs, rolled at the encounter, make the max HP the
    # full bar hides and the DEFENSE that takes TACKLE's damage together:
    # each written alone plays no further. One register, each value a whole
    # set: max HP 31, ATTACK 20, DEFENSE 19 plays 185 frames on.
    from poke.party import _stat
    from scripts.repair_labels import ENEMY_DVS, IN_PROCESS, parse_tiers

    memory = np.zeros(0x10000, np.uint8)
    memory[0xD056] = 1                                      # wIsInBattle
    memory[0xD001:0xD006] = (35, 70, 55, 25, 55)            # wEnemyMonBaseStats: PARAS
    memory[0xCFF2] = 11                                     # wEnemyMonLevel
    memory[0xCFF0:0xCFF2] = (0x88, 0xA1)                    # wEnemyMonDVs
    memory[0xCFE5:0xCFE7] = memory[0xCFF3:0xCFF5] = (0, 28)  # wEnemyMonHP, wEnemyMonMaxHP
    memory[0xCD2E:0xCD34] = 7                               # wEnemyMonStatMods: none
    assert parse_tiers("enemydvs") == (ENEMY_DVS,)
    (addresses, values), = ENEMY_DVS(memory)
    # 1,280 sets at :L11, the nearest IN_PROCESS kept.
    assert len(values) == min(1280, IN_PROCESS) and len(set(values)) == len(values)
    word = lambda s, at: s[at] << 8 | s[at + 1]             # noqa: E731
    shown = []
    for value in values:
        s = dict(zip(addresses, value))
        dvs = (s[0xCFF0] >> 4, s[0xCFF0] & 15, s[0xCFF1] >> 4, s[0xCFF1] & 15)
        hp_dv = (dvs[0] & 1) << 3 | (dvs[1] & 1) << 2 | (dvs[2] & 1) << 1 | dvs[3] & 1
        stats = (word(s, 0xCFF3), *(word(s, 0xCFF5 + 2 * k) for k in range(4)))
        assert stats[0] == _stat(35, hp_dv, 0, 11, hp=True) == word(s, 0xCFE5) == word(s, 0xCD24)
        assert stats[1:] == tuple(_stat(b, d, 0, 11) for b, d in zip((70, 55, 25, 55), dvs))
        assert stats[1:] == tuple(word(s, 0xCD26 + 2 * k) for k in range(4))   # unmodified
        shown.append(stats)
    assert shown[0] == (28, 22, 18, 12, 17) and values[0][:2] == (0x88, 0xA1)   # its own first
    assert (31, 20, 19, 13, 17) in shown
    for at, value in ((0xCFE6, 27), (0xCD2F, 6), (0xD056, 0)):  # hit, DEFENSE down, no battle
        was, memory[at] = memory[at], value
        assert ENEMY_DVS(memory) == ()
        memory[at] = was


class _JointWall(_HiddenWall):
    """Out of sync from 300 unless 0xA0 and 0xA1 hold 3 and 4 by then: two
    bytes the video's game holds together, each written alone no help."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        self.e += 1
        stuck = v >= 300 and (self.memory[0xA0], self.memory[0xA1]) != (3, 4)
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_joint_registers_value_is_written_to_each_of_its_addresses():
    from scripts.repair_labels import Search, resync

    n = 1000
    search = Search(_JointWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xA0: 0, 0xA1: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    tier = (((0xA0, 0xA1), ((3, 0), (0, 4), (3, 4), (1, 1))),)
    found = resync(search, masks, lost, n, (tier,))
    assert found is not None and found.what == "write 00A0+00A1=3/4 @260"
    assert {(0xA0, 3), (0xA1, 4)} <= set(found.writes[260])


def test_the_npc_tier_has_the_movement_delay_of_each_npc_that_moves_at_random():
    # 100,253 in Pewter's museum: the emulator's boy (slot 1, WALK) steps
    # left at 100,212, the video's stays by the player. Which way he steps
    # is a draw (left or right only, LEFT_RIGHT: neither the video's); when
    # is his movement delay, drawn at his last step. Written at 100,201, 8
    # or more keeps him, and the player bumps him as in the video.
    import numpy as np

    from scripts.repair_labels import NPC_DELAYS, parse_tiers

    assert parse_tiers("npc") == (NPC_DELAYS,)
    memory = np.zeros(0x10000, np.uint8)
    for k, movement in ((1, 0xFE), (2, 0xFF), (3, 0x01), (15, 0xFE)):
        memory[0xC100 + 16 * k] = 1                                 # a picture: in use
        memory[0xC206 + 16 * k] = movement
    memory[0xC206 + 16 * 4] = 0xFE                                   # no picture: unused
    assert NPC_DELAYS(memory) == ((0xC218, range(256)), (0xC228, range(256)))
    memory[0xD056] = 1                                               # in a battle
    assert NPC_DELAYS(memory) == ()


def test_the_pikachu_tier_has_the_nearest_value_in_each_band():
    # 52,257: talked to, the video's PIKACHU blinks and the emulator's is
    # bored -- its reaction comes from bands of happiness (95 against more
    # than 100) and mood, and nothing else on screen shows them.
    from scripts.repair_labels import PIKACHU, parse_tiers

    assert parse_tiers("pikachu") == (PIKACHU,)
    (happy, happiness), (moody, mood) = PIKACHU({0xD46F: 95, 0xD470: 128})
    assert (happy, moody) == (0xD46F, 0xD470)
    assert sorted(happiness) == [50, 95, 101, 131, 161, 201, 251]
    assert sorted(mood) == [40, 127, 128, 129, 211]
    assert sorted(PIKACHU({0xD46F: 255, 0xD470: 0})[0][1]) == [50, 100, 130, 160, 200, 250, 255]


class _TalkWall(_HiddenWall):
    """52,257 outside Viridian's POKéMON CENTER: Pikachu's reaction comes
    from a hidden byte, and only an A pressed before 290 brings it on. Out
    of sync from 300 unless the A came and 0xD46F is over 100; frames 260 to
    299 are a little off without the A, so the A alone gets nearer, not
    further, and the write alone changes nothing. A B there gets nearer
    still, and leads nowhere (the beam's START menus)."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v < 290 and int(self.masks[v]) & A:
            self.memory["talked"] = 1
        if v < 290 and int(self.masks[v]) & B:
            self.memory["b"] = 1
        self.e += 1
        talked = self.memory.get("talked", 0)
        stuck = v >= 300 and not (talked and self.memory[0xD46F] > 100)
        share = 1.0 if v < 260 or self.memory.get("b") else 0.995 if talked else 0.99
        return v, share, TEXT_LIMIT if stuck else 0


def test_an_edit_that_gets_nearer_is_given_a_write():
    from scripts.repair_labels import PIKACHU, Search, repair

    n = 1000
    search = Search(_TalkWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xD46F: 95, 0xD470: 128}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300, tiers=(PIKACHU,))
    assert lost == n
    assert "add a" in edits[0]["edit"] and "write D46F=101" in edits[0]["edit"]


class _BagWall(_HiddenWall):
    """112,740 in Pewter: an A from 280 to 290 opens the bag, whose POTIONs
    (0xD31E) the video's player has 7 of. Out of sync from 300 without the
    A; with it, from 310, where the count shows, unless the count is 7."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if 280 <= v < 290 and int(self.masks[v]) & A:
            self.memory["opened"] = 1
        self.e += 1
        opened = self.memory.get("opened", 0)
        stuck = (v >= 300 and not opened) or (v >= 310 and self.memory[0xD31E] != 7)
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_what_the_screens_show_is_written_after_an_edit_before_the_sweeps(monkeypatch):
    # 112,740: an A on ITEM opens the bag, whose POTIONs the video's player
    # has 7 of and the emulator's 6 -- the A and the bag's write together.
    # The write + edit came after the resyncs, whose sweeps used the budget.
    import scripts.repair_labels as rl

    class Bag:
        def look(self, lost):
            pass

        def __call__(self, memory):
            return ((0xD31E, (7,)),)

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])

    def sweep(replayer, snapshot, cap, registers, workers, writes, at, judge_from, run,
              deadline=None, carried=(0, None)):
        charged[0] += 1000          # each sweep's workers use 1,000 CPU-s
        return []

    n = 1000
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0, 0xD31E: 6})
    search = rl.Search(_BagWall(), start, n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2500,
                               tiers=(rl.RANDOM, Bag()), sweep=sweep)
    assert lost == n
    assert "add a" in edits[0]["edit"] and "write D31E=7" in edits[0]["edit"]


def test_what_the_screens_show_is_written_alone_before_the_costly_searches(monkeypatch):
    # 878,483: WARTORTLE's level-up box showed DEFENSE 68 and SPECIAL 62,
    # the emulator's 66 and 61 -- the stat exp a write of what the box shows
    # gives; the taps, the mends and the steps used the whole budget first,
    # and the one value was never tried.
    import itertools

    import scripts.repair_labels as rl

    class Box:
        def look(self, lost):
            pass

        def __call__(self, memory):
            return ((0xFFD8, (7,)),)

    def burn(search, *args, **kwargs):
        while not search.out_of_time():
            pass
        return None

    monkeypatch.setattr(rl, "tapped", burn)
    monkeypatch.setattr(rl, "mended", burn)
    n = 1000
    ticks = itertools.count()
    search = rl.Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0}), n, clock=lambda: next(ticks))
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               stuck_budget=5000, tiers=(Box(),))
    assert lost == n and edits[0]["edit"].startswith("write FFD8=7")


class _EnemyMoveWall(_HiddenWall):
    """117,466 against BROCK's ONIX: an A from 280 to 290 picks the move, and
    hRandomAdd (0xFFD3) then picks the enemy's -- TACKLE, as in the video,
    from 200 up. Out of sync from 300 without the A; with it, from 320, where
    the enemy's move shows, unless it is TACKLE."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if "picked" not in self.memory and 280 <= v < 290 and int(self.masks[v]) & A:
            self.memory["picked"] = self.memory[0xFFD3]
        self.e += 1
        picked = self.memory.get("picked")
        stuck = (v >= 300 and picked is None) or (v >= 320 and (picked or 0) < 200)
        return v, 1.0, TEXT_LIMIT if stuck else 0


def _playing_sweep(charged, cpu_per_sweep=1000):
    """A sweep that plays each combination on the replayer, as the workers
    do, and charges `cpu_per_sweep` CPU-s to `charged`."""
    import itertools

    from scripts.repair_labels import _with
    from scripts.sync_opening import in_sync

    def sweep(replayer, snapshot, cap, registers, workers, writes, at, judge_from, run,
              deadline=None, carried=(0, None)):
        charged[0] += cpu_per_sweep
        out = []
        for combo in itertools.product(*[list(values) for _, values in registers]):
            replayer.load(snapshot)
            replayer.writes = _with(writes, at, zip([a for a, _ in registers], combo))
            bad, first, reach = 0, None, cap
            while True:
                v, share, text = replayer.step()
                if v >= cap:
                    break
                if not in_sync(share, text) and v >= judge_from:
                    bad += 1
                    first = v if bad == 1 else first
                    if bad >= run:
                        reach = first
                        break
                else:
                    bad, first = 0, None
            out.append((reach, combo))
        return sorted(out, key=lambda r: (-r[0], r[1]))
    return sweep


class _EditThenWriteWall(_HiddenWall):
    """An A from 225 to 240 is needed, and hRandomAdd at 300 over 200: out
    of sync from 300 without the A, from 320 unless the byte was over 200."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if 225 <= v < 240 and int(self.masks[v]) & A:
            self.memory["picked"] = 1
        if v == 300:
            self.memory["high"] = int(self.memory[0xFFD3] >= 200)
        self.e += 1
        stuck = ((v >= 300 and not self.memory.get("picked"))
                 or (v >= 320 and not self.memory.get("high")))
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_large_tiers_sweep_plays_an_edit_made_before_the_write():
    # The workers start from a snapshot before the first edited frame, not
    # only before the write: from one after it, the edit is not pressed.
    import scripts.repair_labels as rl

    n = 1000
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0})
    search = rl.Search(_EditThenWriteWall(), start, n)
    lost = search.base(np.zeros(n, np.int64), 0)
    assert lost == 300
    edited = np.zeros(n, np.int64)
    edited[230:235] = A
    found = rl.resync(search, edited, lost, n, (rl.RANDOM,), sweep=_playing_sweep([0.0]),
                      edited=(230, 234), leads=(40,), later=[])
    assert found is not None and found.what.startswith("write FFD3=") and found.what.endswith("@260")


def test_an_edit_past_the_loss_is_given_a_large_tiers_write_before_the_sweeps(monkeypatch):
    # 117,466: an A when the video's player picks DOUBLE KICK plays 26
    # frames on, to where ONIX's move shows -- BIND, the video's TACKLE,
    # which hRandomAdd picks then. The write + edit tried small tiers only,
    # and came after the resyncs' sweeps.
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0})
    search = rl.Search(_EnemyMoveWall(), start, n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2500,
                               tiers=(rl.RANDOM,), sweep=_playing_sweep(charged))
    assert lost == n
    assert "add a" in edits[0]["edit"] and "write FFD3=" in edits[0]["edit"]


class _WrongMoveWall(_HiddenWall):
    """294,924 against BROCK's ONIX: the labels pick TACKLE, the video's
    player VINE WHIP, and they play on to 500, where the move's name shows,
    the move box's TYPE off from 300 to 309 (forgiven). An A from 280 to 290
    (the video's UP) picks VINE WHIP, the box in sync -- and hRandomAdd at
    310 then picks the enemy's move: out of sync from 320 unless it is over
    200 (the video's TACKLE)."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if 280 <= v < 290 and int(self.masks[v]) & A:
            self.memory["picked"] = 1
        if v == 310:
            self.memory["high"] = int(self.memory[0xFFD3] >= 200)
        self.e += 1
        if self.memory.get("picked"):
            stuck = v >= 320 and not self.memory.get("high")
        else:
            stuck = v >= 500 or 300 <= v < 310
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_an_edit_that_loses_sooner_with_fewer_frames_forgiven_is_given_a_write(monkeypatch):
    # 294,924: the labels' SELECT left the cursor on TACKLE, playing on, the
    # TYPE box forgiven, to IVYSAUR's move; the video's UP picks VINE WHIP and
    # loses sooner, where ONIX's move shows -- SCREECH, the video's TACKLE,
    # which the random bytes pick as the turn starts.
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0})
    search = rl.Search(_WrongMoveWall(), start, n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 500
    held_p = np.full((n, 8), 0.1, np.float32)
    held_p[280:290, BUTTONS.index("a")] = 0.9      # the model's UP there
    _, lost, edits = rl.repair(search, masks, held_p, np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2500,
                               tiers=(rl.RANDOM,), sweep=_playing_sweep(charged))
    assert lost == n
    assert "add a" in edits[0]["edit"] and "write FFD3=" in edits[0]["edit"]


class _LuckyPickWall(_HiddenWall):
    """397,106 against EEVEE: the labels' A at 284 picks DOUBLE KICK, the
    IDM's A held from 266; EEVEE's move and who goes first are drawn two
    frames after the pick and show from 310 -- and at the labels' pick no
    random bytes give the video's both. Picked at 282 or before, hRandomAdd
    of 200 or over there gives them, and the turn shows from 305 otherwise.
    An UP before the pick moves the cursor to GROWL (forgiven): the draws
    then give the video's turn on bytes of 200 or over, and alone play 3
    frames on, to 313 -- and "NIDORINA used GROWL!" is out of sync from 500
    whatever is done. The draw is recorded where the labels' pick made it,
    after the IDM's A has drawn. The menu reads an A pressed once it is up,
    from 274: held from before, as the IDM reads it, it picks nothing. An A
    from 300, the IDM's too, plays 2 frames on, whatever is written."""

    def __init__(self):
        super().__init__()
        self.drawn = []

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if 270 <= v < 290 and "pick" not in self.memory:
            held = int(self.masks[v]) if v < len(self.masks) else 0
            if held & UP:
                self.memory["growl"] = 1
            if held & A and v >= 274 and not int(self.masks[v - 1]) & A:
                self.memory["pick"] = v
        if 300 <= v < 320 and int(self.masks[v]) & A:
            self.memory["again"] = 1
        pick = self.memory.get("pick")
        if pick is not None and v == pick + 2:
            self.memory["high"] = int(self.memory[0xFFD3] >= 200)
            self.drawn.append(v)
        self.e += 1
        if pick is None:
            stuck = v >= 290
        elif self.memory.get("growl"):
            stuck = v >= 500 or (v >= 313 and not self.memory.get("high"))
        elif pick <= 282:
            stuck = v >= 305 and not self.memory.get("high")
        else:
            stuck = v >= (312 if self.memory.get("again") else 310)
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_an_edit_the_idm_reads_likelier_that_loses_sooner_is_given_a_write_first(monkeypatch):
    # 397,106: the IDM's A held from 397,074, the labels' from 397,084;
    # four frames earlier it picks DOUBLE KICK and loses sooner, where
    # EEVEE's move shows, until the random bytes pick TACKLE and EEVEE's
    # turn first. An UP the IDM doubted played 3 frames on and, given a
    # write, to "NIDORINA used GROWL!", 228 frames on, where nothing passed.
    # A write at the labels' draw is too late for the earlier A: it needs
    # one before its own.
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0})
    search = rl.Search(_LuckyPickWall(), start, n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    masks[284:290] = A
    lost = search.base(masks, 0)
    assert lost == 310
    held_p = np.full((n, 8), 0.1, np.float32)
    held_p[266:290, BUTTONS.index("a")] = 0.95
    held_p[296:320, BUTTONS.index("a")] = 0.95
    _, lost, edits = rl.repair(search, masks, held_p, np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2500,
                               tiers=(rl.RANDOM,), sweep=_playing_sweep(charged, 100))
    assert lost == n
    what = edits[0]["edit"]
    assert what.split()[1] == "a" and "up" not in what and "write FFD3=" in what


class _KeptDrawsWall(_HiddenWall):
    """348,948: SPEAROW picks its move on a draw at 50 -- the video's LEER,
    hRandomAdd from 192 up there -- and the critical hit and its damage are
    drawn at 70, worked out there (hRandomAdd 71, as the labels have it;
    it shows from 100). The game stirs the byte a frame at a time, so a write
    at 50 draws again at 70. An A from 260 to 275 (the video's on "Critical
    hit!") is needed: out of sync from 300 without it, and from 320, where
    the move shows, unless it is LEER."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        self.memory[0xFFD3] = (self.memory[0xFFD3] + 1) % 256
        if v in (50, 70):
            self.drawn.append(v)
        if v == 50:
            self.memory["leer"] = int(self.memory[0xFFD3] >= 192)
        if v == 70:
            self.memory["crit"] = int(self.memory[0xFFD3] == 71)
            self.memory[0xD0D7] = 34
        if 260 <= v < 275 and int(self.masks[v]) & A:
            self.memory["pressed"] = 1
        self.e += 1
        stuck = ((v >= 100 and not self.memory.get("crit"))
                 or (v >= 300 and not self.memory.get("pressed"))
                 or (v >= 320 and not self.memory.get("leer")))
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_an_edits_write_at_a_draw_keeps_what_the_draws_after_it_drew(monkeypatch):
    # 348,948: an A 8 frames earlier on "Critical hit!" plays 21 frames on,
    # to where SPEAROW's move shows -- PECK, the video's LEER, drawn 322
    # frames before the loss. hRandomAdd written there drew the critical hit
    # and its damage afresh 26 frames on; written as the labels went into
    # that draw too, they stay.
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    wall = _KeptDrawsWall()
    wall.drawn = []
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0, 0xD0D7: 0})
    search = rl.Search(wall, start, n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and {50, 70} <= search.draws and 70 in search.worked
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2500,
                               tiers=(rl.RANDOM,), sweep=_playing_sweep(charged, 100))
    assert lost == n
    what = edits[0]["edit"]
    assert "add a" in what and "write FFD3=" in what and "@50 keeping the 1 draw after" in what
    assert (0xFFD3, 70) in search.best_writes[70]


class _LateLevelUpWall(_HiddenWall):
    """295,489 after a HIKER's ONIX: the labels' A on "IVYSAUR gained 196 EXP.
    Points!" is late (from 290), its box off from 290 to 299 (forgiven) and
    by chance in sync at 300; then "IVYSAUR grew to level 17!" shows, which
    the emulator, its EXP short, never reaches. An A before 288 puts the box
    in sync; only the EXP the level-up needs (0xD228 at 1) shows the text."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if "pressed" not in self.memory and 270 <= v < 300 and int(self.masks[v]) & A:
            self.memory["pressed"] = v
        self.e += 1
        early = self.memory.get("pressed", 300) < 288
        grown = self.memory.get(0xD228) == 1
        if early:
            stuck = v >= 300 and not grown
        elif grown:
            stuck = v >= 290
        else:
            stuck = 290 <= v < 300 or v >= 301
        return v, 1.0, TEXT_LIMIT if stuck else 0


class _Grown:
    """A tier read from the video (`Shown`): the EXP a level-up needs."""

    def look(self, lost):
        pass

    def __call__(self, memory):
        return ((0xD228, (1,)),)


def test_a_write_read_from_the_video_is_tried_before_the_sweeps_after_an_edit(monkeypatch):
    # 295,489: the A on "gained 196 EXP. Points!" 8 frames earlier loses
    # sooner, where "IVYSAUR grew to level 17!" shows; the shown tier's one
    # write of the EXP it needs did the rest, but the random bytes' and the
    # NPCs' sweeps after the edit took the time first.
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0})
    search = rl.Search(_LateLevelUpWall(), start, n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    masks[290:295] = A
    lost = search.base(masks, 0)
    assert lost == 301
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2500,
                               tiers=(rl.RANDOM, _Grown()), sweep=_playing_sweep(charged))
    assert lost == n
    assert " a " in edits[0]["edit"] and "write D228=1" in edits[0]["edit"]


class _GrownAloneWall(_HiddenWall):
    """629,851: WARTORTLE's level-up needs the stat exp its box shows
    (0xD228 at 1); the labels as they are do the rest. Out of sync from 300
    without it; an A from 280 to 300 plays 5 frames on, nearer, and with
    the write loses there too."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if 280 <= v < 300 and int(self.masks[v]) & A:
            self.memory["pressed"] = 1
        self.e += 1
        if self.memory.get("pressed"):
            stuck = v >= 305
        else:
            stuck = v >= 300 and self.memory.get(0xD228) != 1
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_write_read_from_the_video_is_tried_alone_before_after_each_edit(monkeypatch):
    # 629,851: the shown tier's write alone plays on; after each of the
    # edits the beam got nearer it lost, and the random bytes' sweeps after
    # them took the budget before it was tried alone.
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0})
    # Each frame played costs, as the emulator's do: 50 frames a CPU-s.
    search = rl.Search(_GrownAloneWall(), start, n, clock=lambda: search.played / 50)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=600,
                               tiers=(rl.RANDOM, rl.TILE_ANIMATION, _Grown()), sweep=_playing_sweep(charged))
    assert lost == n
    assert edits[0]["edit"].startswith("write D228=1")


class _MenuThenPartyWall(_HiddenWall):
    """663,605: the video's player put the start menu's cursor UP on
    POKéMON and pressed A; the party menu it opens shows the party a cut
    in the video changed (0xD228 at 1). Out of sync from 300 without both
    presses: the UP alone only nearer, the cursor matching from it; with
    them the menu plays to 310, where the party shows."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        held = int(self.masks[v]) if v < len(self.masks) else 0
        if 280 <= v < 293 and held & UP:
            self.memory["up"] = 1
        if 280 <= v < 300 and held & A and not self.memory.get("opened"):
            # An A before the cursor is on POKéMON opens ITEM's bag.
            self.memory["opened" if self.memory.get("up") and v >= 294 else "bag"] = 1
        self.e += 1
        if self.memory.get("bag"):
            stuck = v >= 300
        elif self.memory.get("opened"):
            stuck = v >= 310 and self.memory.get(0xD228) != 1
        else:
            stuck = v >= 300
        share = 1.0 if self.memory.get("up") or not 285 <= v < 300 else 0.985
        return v, share, TEXT_LIMIT if stuck else 0


class _ScrolledCutWall(_HiddenWall):
    """665,911: the video's player tapped DOWN down the bag every 16 frames,
    the IDM reading UP held; two screens down the list shows what a cut put
    in the bag (0xD228 at 1). Out of sync 3 frames after the first press
    off the video's, and from `wall` (320) without the write."""

    def __init__(self, wall=320):
        super().__init__()
        self.wall = wall

    TRUTH = np.zeros(1000, np.int64)
    TRUTH[285:285 + TAP_FRAMES] = UP          # the start menu's UP to ITEM
    for t in range(296, 590, 16):
        TRUTH[t:t + TAP_FRAMES] = 1 << BUTTONS.index("down")

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        held = int(self.masks[v]) if v < len(self.masks) else 0
        if "bad" not in self.memory and v < len(self.TRUTH) and held != int(self.TRUTH[v]):
            self.memory["bad"] = v
        self.e += 1
        stuck = (v >= self.memory.get("bad", 10 ** 9) + 3
                 or (v >= self.wall and self.memory.get(0xD228) != 1))
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_write_read_from_the_video_no_further_alone_is_given_taps(monkeypatch):
    # 665,911: the bag's DOWN taps, read as UP held, match only two screens
    # without the bag the cut changed; its write alone plays no further.
    # Each needs the other: the write is completed by the taps.
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0})
    search = rl.Search(_ScrolledCutWall(), start, n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    masks[285:620] = UP
    lost = search.base(masks, 0)
    assert lost == 293
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=6, max_backtracks=1, max_window=300, stuck_budget=600,
                               tiers=(_Grown(),), sweep=_playing_sweep(charged))
    assert lost == n
    assert "write D228=1" in edits[0]["edit"] and "taps of down" in edits[0]["edit"]


def test_a_write_read_from_the_video_that_plays_no_further_alone_is_completed(monkeypatch):
    # 665,911: the bag the cut changed shows where the labels lose sync: no
    # edit plays further without its write, nor the write without the taps.
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0})
    search = rl.Search(_ScrolledCutWall(wall=293), start, n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    masks[285:620] = UP
    lost = search.base(masks, 0)
    assert lost == 293
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=6, max_backtracks=1, max_window=300, stuck_budget=600,
                               tiers=(_Grown(),), sweep=_playing_sweep(charged))
    assert lost == n
    assert edits[0]["edit"].startswith("write D228=1") and "taps of down" in edits[0]["edit"]


def test_a_write_read_from_the_video_is_given_the_beams_furthest_set_short_of_margin(monkeypatch):
    # 663,605: UP then A on the start menu (each alone gains nothing) open
    # the party menu 28 frames on, short of MARGIN; there the shown tier's
    # write of the party a cut changed plays on. The beam's furthest set
    # was given no write: only its first round's edits were.
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0})
    search = rl.Search(_MenuThenPartyWall(), start, n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    masks[288:288 + TAP_FRAMES] = 1 << BUTTONS.index("right")   # the labels' RIGHT taps
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=600,
                               tiers=(_Grown(),), sweep=_playing_sweep(charged))
    assert lost == n
    assert "up" in edits[0]["edit"] and " a " in edits[0]["edit"]
    assert "write D228=1" in edits[0]["edit"]


class _EarlyLevelUpWall(_HiddenWall):
    """397,994 after a battle, NIDORINA's EXP short: the video's player
    pressed A on "NIDORINA gained 393 EXP. Points!" from 274, the labels'
    from 290 (the IDM read it held from 290). "NIDORINA grew to level 19!"
    shows from 302, and the emulator, never growing, rejoins the video at
    700, back on the map. Only the EXP the level-up needs (0xD228 at 1)
    shows the text, the labels' A making it 2 frames sooner and printing it
    late, out of sync to 340; an A before 280 plays on with it -- and alone
    leaves the battle sooner, out of sync from 285."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if "pressed" not in self.memory and 270 <= v < 300 and int(self.masks[v]) & A:
            self.memory["pressed"] = v
        self.e += 1
        early = self.memory.get("pressed", 300) < 280
        grown = self.memory.get(0xD228) == 1
        if grown:
            stuck = not early and 300 <= v < 340
        else:
            stuck = (285 if early else 302) <= v < 700
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_write_read_from_the_video_that_rejoins_it_sooner_is_given_edits(monkeypatch):
    # 397,994: "NIDORINA grew to level 19!", the emulator's 189 EXP short.
    # The shown tier's write of the EXP it needs shows the text, 2 frames
    # sooner than the video's labels lost sync, and late: its A on "gained
    # 393 EXP. Points!" 12 frames after the video's, which the IDM did not
    # see, and which alone loses sooner. The write rejoins the video 40
    # frames on, the labels 398; an edit does the rest.
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    start = (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0})
    search = rl.Search(_EarlyLevelUpWall(), start, n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    masks[290:295] = A
    lost = search.base(masks, 0)
    assert lost == 302
    held_p = np.full((n, 8), 0.1, np.float32)
    held_p[290:295, BUTTONS.index("a")] = 0.9
    _, lost, edits = rl.repair(search, masks, held_p, np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2500,
                               tiers=(rl.RANDOM, _Grown()), sweep=_playing_sweep(charged, 100))
    assert lost == n
    assert "write D228=1" in edits[0]["edit"] and " a " in edits[0]["edit"]


def _pikachu(memory=None):
    # 20,281: "PIKACHU grew to level 6!" shows DEFENSE 9; DVs 0x4E 0x5C give 10.
    return (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 117, 0xFFD4: 111,
                0xD162: 1, 0xD185: 0x4E, 0xD186: 0x5C, **(memory or {})})


def test_resync_finds_the_dvs_a_level_up_shows():
    from scripts.repair_labels import PARTY_DVS, Search, resync

    n, sizes = 1000, []
    search = Search(_HiddenWall(), _pikachu(), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    found = resync(search, masks, lost, n, (PARTY_DVS,), sweep=_register_sweep(
        lambda c: lost + 600 if 0x43 <= c[0] <= 0x4A else lost, sizes))
    assert found.what.startswith(f"write D185={0x4A} D186={0x5C} @")   # the nearest DEF DV
    assert sizes == [256, 256]


def test_every_tiers_registers_are_swept_before_any_tier_whole():
    # The random bytes' 65,536 take about 8 minutes, more than a stuck
    # point's budget leaves the workers: swept first, they would starve the
    # DVs' 2 x 256.
    from scripts.repair_labels import PARTY_DVS, RANDOM, Search, resync

    n, sizes = 1000, []
    search = Search(_HiddenWall(), _pikachu(), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    gain = [True]

    def sweep(replayer, snapshot, cap, registers, workers, writes, at, judge_from, run,
              deadline=None, carried=(0, None)):
        import itertools

        addresses = [a for a, _ in registers]
        combos = list(itertools.product(*[list(values) for _, values in registers]))
        sizes.append(len(combos))
        fixed = [c for c in combos if gain[0] and dict(zip(addresses, c)).get(0xD185) == 0x4A]
        return [(lost + 600, c) for c in fixed] + [(lost, c) for c in combos if c not in fixed]

    found = resync(search, masks, lost, n, (RANDOM, PARTY_DVS), sweep=sweep)
    assert found.what.startswith("write D185=74")
    assert sizes == [256, 256, 256, 256]
    sizes.clear()
    gain[0] = False
    assert resync(search, masks, lost, n, (RANDOM, PARTY_DVS), sweep=sweep) is None
    assert sizes == [256] * 4 * _leads() + [65536, 65536]


def test_a_tier_of_more_than_65536_combinations_is_never_swept_whole():
    from scripts.repair_labels import PARTY_DVS, Search, resync

    n, sizes = 1000, []
    search = Search(_HiddenWall(), _pikachu({0xC000: 0, 0xC001: 0, 0xC002: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    three = ((0xC000, range(64)), (0xC001, range(64)), (0xC002, range(64)))   # 262,144
    assert resync(search, masks, lost, n, (three,),
                  sweep=_register_sweep(lambda c: lost, sizes)) is None
    assert sizes == [64] * 3 * _leads()
    sizes.clear()
    search = Search(_HiddenWall(), _pikachu({0xD162: 6, **{0xD185 + 44 * k + i: 0 for k in range(6) for i in range(2)}}), n)     # 2^96: never even listed
    lost = search.base(masks, 0)
    assert resync(search, masks, lost, n, (PARTY_DVS,),
                  sweep=_register_sweep(lambda c: lost, sizes)) is None
    assert sizes == [256] * 12 * _leads()


def test_a_wall_keeps_its_budget_through_backtracking():
    # Window 3: alternative START taps all reach the same wall; each one
    # used to start the wall's budget afresh.
    import itertools

    from scripts.repair_labels import Search, repair

    n = 2000
    ticks = itertools.count()

    class SameWall(Search):
        def play(self, snapshot, masks, stop_at, record=False, **_):
            # Each tap reaches the wall a frame or two apart: an undone tap's
            # reach never quite equals its alternative's.
            self.last_cost = 0.0
            taps = np.flatnonzero(masks[290:312] & A)
            return min(500 + int(taps[0]) % 5 if len(taps) else 320, stop_at)

    search = SameWall(_FakeReplayer(), None, n, clock=lambda: next(ticks))
    decoded = np.zeros(n, np.int64)
    repair(search, decoded, _held(n), np.zeros((n, 8), np.float32), search.base(decoded, 0), n,
           max_edits=20, max_backtracks=8, max_window=300, stuck_budget=3000)
    # One stuck search here is one narrow beam (no widening): the budget
    # outlives it, so the backtracking runs -- and must still stop within
    # one budget for the wall, not one per alternative that reaches it.
    assert next(ticks) < 1.5 * 3000


def test_resync_tiers_parse_from_their_names():
    import pytest

    from scripts.repair_labels import MENU_CURSOR, RANDOM, TILE_ANIMATION, parse_tiers

    assert parse_tiers("tile,menu") == (TILE_ANIMATION, MENU_CURSOR)
    assert parse_tiers("random") == (RANDOM,)
    assert parse_tiers("badges") == (((0xD355, range(256)),),)        # wObtainedBadges
    assert parse_tiers("none") == ()
    with pytest.raises(ValueError):
        parse_tiers("tiles")


ROM_PATH, VIDEO_PATH = __import__("pathlib").Path("pokeyellow.gbc"), __import__("pathlib").Path("data/longplay/video.h5")


@pytest.mark.skipif(not (ROM_PATH.exists() and VIDEO_PATH.exists()), reason="needs the ROM and the video")
def test_a_windows_screens_rebuild_its_party_and_bag():
    import h5py

    from poke.env import PokeEnv
    from poke.symbols import load
    from scripts.repair_labels import rebuild_from_screens

    env = PokeEnv(str(ROM_PATH), "states/cgb/teleport/CeladonCity_w6.state", color=True)
    env.reset()
    with h5py.File(VIDEO_PATH) as h5:
        rebuilt = rebuild_from_screens(env.pyboy, h5, 659260, 1800, ROM_PATH.read_bytes(), load())
    assert [p["level"] for p in rebuilt["party"]] == [26, 27, 28, 26, 26, 25]
    assert 659860 <= rebuilt["party_frame"] <= 659960
    assert env.pyboy.memory[0xD162] == 6
    # Ivysaur's submenu (3:03:30) lists CUT: it knows it.
    assert rebuilt["field_moves"] == {5: ["CUT"]}
    cut = 0x0F
    assert cut in [env.pyboy.memory[0xD16A + 5 * 44 + 8 + i] for i in range(4)]


@pytest.mark.skipif(not (ROM_PATH.exists() and VIDEO_PATH.exists()), reason="needs the ROM and the video")
def test_field_moves_go_to_the_member_named_not_the_slot_after_a_switch():
    # Celadon: the player later switches Ivysaur and Pidgeotto, whose
    # submenus then show in slots 1 and 5. The moves belong to the members
    # as the first party read has them.
    import h5py

    from poke.env import PokeEnv
    from poke.symbols import load
    from scripts.repair_labels import rebuild_from_screens

    env = PokeEnv(str(ROM_PATH), "states/cgb/teleport/CeladonCity_w6.state", color=True)
    env.reset()
    with h5py.File(VIDEO_PATH) as h5:
        rebuilt = rebuild_from_screens(env.pyboy, h5, 659260, 8400, ROM_PATH.read_bytes(), load())
    assert rebuilt["party"][1]["name"] == "PIDGEOTTO" and rebuilt["party"][5]["name"] == "IVYSAUR"
    assert rebuilt["field_moves"] == {5: ["CUT"], 1: ["FLY"]}


@pytest.mark.skipif(not (ROM_PATH.exists() and VIDEO_PATH.exists()), reason="needs the ROM and the video")
def test_a_battles_move_menu_rebuilds_that_members_moves():
    # Mt. Moon, 0:43: Nidoran♀'s FIGHT menu lists SCRATCH, TACKLE, GROWL and
    # DOUBLE KICK; the rebuild had given it its starting moves.
    import h5py

    from poke.env import PokeEnv
    from poke.party import moves_by_name
    from poke.symbols import load

    from scripts.repair_labels import rebuild_from_screens

    rom, symbols = ROM_PATH.read_bytes(), load()
    env = PokeEnv(str(ROM_PATH), "states/cgb/teleport/MtMoon1F_w0.state", color=True)
    env.reset()
    with h5py.File(VIDEO_PATH) as h5:
        rebuilt = rebuild_from_screens(env.pyboy, h5, 152796, 2100, rom, symbols)
    assert rebuilt["party"][2]["name"] == "NIDORAN♀"
    moves = ["SCRATCH", "TACKLE", "GROWL", "DOUBLE KICK"]
    assert rebuilt["moves"] == {2: moves}
    assert rebuilt["pp"][2][0] == 35 and rebuilt["pp"][2][2] == 40
    ids, at = moves_by_name(rom, symbols), 0xD16A + 2 * 44
    assert [env.pyboy.memory[at + 8 + i] for i in range(4)] == [ids[n] for n in moves]
    # ... and the same again from a report's JSON, as a fresh replay or a viewer applies it.
    import json

    from scripts.repair_labels import apply_rebuilt

    fresh = PokeEnv(str(ROM_PATH), "states/cgb/teleport/MtMoon1F_w0.state", color=True)
    fresh.reset()
    apply_rebuilt(fresh.pyboy, json.loads(json.dumps(rebuilt)), rom, symbols)
    party = range(0xD162, 0xD2F7)
    assert [fresh.pyboy.memory[a] for a in party] == [env.pyboy.memory[a] for a in party]


@pytest.mark.skipif(not (ROM_PATH.exists() and VIDEO_PATH.exists()), reason="needs the ROM and the video")
def test_a_bag_opened_over_the_start_menu_is_rebuilt_with_its_quantities():
    # Viridian, 6:05:48: EXIT of the START menu shows below the bag's list.
    import h5py

    from poke.env import PokeEnv
    from poke.symbols import load
    from scripts.repair_labels import rebuild_from_screens

    env = PokeEnv(str(ROM_PATH), "states/cgb/teleport/ViridianCity_w0.state", color=True)
    env.reset()
    with h5py.File(VIDEO_PATH) as h5:
        rebuilt = rebuild_from_screens(env.pyboy, h5, 1315481, 200, ROM_PATH.read_bytes(), load())
    assert [tuple(item) for item in rebuilt["bag"]] == [
        ("BICYCLE", 1), ("SUPER POTION", 1), ("GREAT BALL", 6), ("REVIVE", 11)]
    m = env.pyboy.memory
    assert [m[0xD31D + 2 * i + 1] for i in range(4)] == [1, 1, 6, 11]


@pytest.mark.skipif(not (ROM_PATH.exists() and VIDEO_PATH.exists()), reason="needs the ROM and the video")
def test_the_start_menu_is_not_taken_for_the_bag():
    # Mt. Moon, 0:42:33: the START menu's OPTION read as a one-item list.
    import h5py

    from poke.env import PokeEnv
    from poke.symbols import load
    from scripts.repair_labels import rebuild_from_screens

    env = PokeEnv(str(ROM_PATH), "states/cgb/teleport/MtMoon1F_w0.state", color=True)
    env.reset()
    with h5py.File(VIDEO_PATH) as h5:
        rebuilt = rebuild_from_screens(env.pyboy, h5, 153040, 40, ROM_PATH.read_bytes(), load())
    assert "bag" not in rebuilt


@pytest.mark.skipif(not (ROM_PATH.exists() and VIDEO_PATH.exists()), reason="needs the ROM and the video")
def test_a_rebuild_can_be_applied_again_to_a_fresh_emulator():
    # The fresh replay that confirms a window starts from a new emulator: it
    # must carry the same rebuilt party, or it stops at the party screen.
    import h5py

    from poke.env import PokeEnv
    from poke.symbols import load
    from scripts.repair_labels import apply_rebuilt, rebuild_from_screens

    rom, symbols = ROM_PATH.read_bytes(), load()
    first = PokeEnv(str(ROM_PATH), "states/cgb/teleport/MtMoon1F_w0.state", color=True)
    first.reset()
    with h5py.File(VIDEO_PATH) as h5:
        rebuilt = rebuild_from_screens(first.pyboy, h5, 152796, 600, rom, symbols)
    fresh = PokeEnv(str(ROM_PATH), "states/cgb/teleport/MtMoon1F_w0.state", color=True)
    fresh.reset()
    apply_rebuilt(fresh.pyboy, rebuilt, rom, symbols)
    party = range(0xD162, 0xD2F7)               # count, species, structs, OT names, nicknames
    assert [fresh.pyboy.memory[a] for a in party] == [first.pyboy.memory[a] for a in party]


@pytest.mark.skipif(not (ROM_PATH.exists() and VIDEO_PATH.exists()), reason="needs the ROM and the video")
def test_a_rebuild_read_back_from_its_report_applies_its_field_moves():
    # A report stores the rebuild as JSON: the slots of its field moves come back as text.
    import json

    import h5py

    from poke.env import PokeEnv
    from poke.symbols import load
    from scripts.repair_labels import apply_rebuilt, rebuild_from_screens

    rom, symbols = ROM_PATH.read_bytes(), load()
    first = PokeEnv(str(ROM_PATH), "states/cgb/teleport/CeladonCity_w6.state", color=True)
    first.reset()
    with h5py.File(VIDEO_PATH) as h5:
        rebuilt = rebuild_from_screens(first.pyboy, h5, 659860, 120, rom, symbols)
    assert rebuilt["field_moves"] == {5: ["CUT"]}
    fresh = PokeEnv(str(ROM_PATH), "states/cgb/teleport/CeladonCity_w6.state", color=True)
    fresh.reset()
    apply_rebuilt(fresh.pyboy, json.loads(json.dumps(rebuilt)), rom, symbols)
    party = range(0xD162, 0xD2F7)
    assert [fresh.pyboy.memory[a] for a in party] == [first.pyboy.memory[a] for a in party]


def test_the_shown_tier_writes_the_level_a_battle_shows():
    # 57,250: "Go! PIKACHU!" shows :L9 26/26 after grinding the video cut
    # out; the emulator's Pikachu is :L6 20/20.
    from pathlib import Path

    from poke.party import moves_by_name, species_by_name
    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    hud = {"name": "PIKACHU", "level": 9, "hp": 26, "max_hp": 26}
    video = [None] * 1400
    shown = Shown(video, lambda frame: hud if frame is not None else None, rom, symbols)
    for v in range(1310, 1400):
        video[v] = "hud"
    mon, nicks = symbols["wPartyMon1"][1], symbols["wPartyMonNicks"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[symbols["wPartyCount"][1]] = 1
    memory[mon] = species_by_name(rom, symbols)["PIKACHU"]
    memory[mon + 1:mon + 3] = (0, 20)
    memory[mon + 3] = memory[mon + 33] = 6
    memory[mon + 8:mon + 11] = [moves_by_name(rom, symbols)[m] for m in ("THUNDERSHOCK", "GROWL", "TAIL WHIP")]
    memory[nicks:nicks + 8] = (0x8F, 0x88, 0x8A, 0x80, 0x82, 0x87, 0x94, 0x50)   # PIKACHU
    shown.look(40)
    assert shown(memory) == ()                     # no box from 0 to 940
    shown.look(1300)
    writes = dict((a, v) for a, (v,) in shown(memory))
    assert writes[mon + 33] == 9 and writes[mon + 35] == 26
    for a, v in writes.items():
        memory[a] = v
    assert shown(memory) == ()                     # the emulator agrees now


def test_a_tier_that_looks_at_the_video_is_shown_each_loss():
    from scripts.repair_labels import TILE_ANIMATION, Search, repair

    class Looking:
        def __init__(self):
            self.losses = []

        def look(self, lost):
            self.losses.append(lost)

        def __call__(self, memory):
            return TILE_ANIMATION if self.losses[-1] == 300 else ()

    n = 1000
    looking = Looking()
    search = Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0}), n)
    masks = np.zeros(n, np.int64)
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32),
                            search.base(masks, 0), n, max_edits=5, max_backtracks=1,
                            max_window=300, tiers=(looking,))
    assert looking.losses[0] == 300
    assert lost == n and edits[0]["edit"].startswith("write FFD8=7")


def test_the_shown_tier_gives_a_level_up_it_shows_what_it_needs():
    # 60,441: the box shows :L9 23/26, then :L10 25/28 and the level-up
    # window; the emulator's Pikachu, at :L9 23/26 with 856 EXP, never
    # grows.
    from pathlib import Path

    from poke.party import species_by_name
    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    before = {"name": "PIKACHU", "level": 9, "hp": 23, "max_hp": 26}
    after = {"name": "PIKACHU", "level": 10, "hp": 25, "max_hp": 28}
    window = {"attack": 18, "defense": 13, "speed": 25, "special": 17}
    video = ["before"] * 40 + ["after"] * 20 + ["window"] * 20 + ["after"] * 20
    shown = Shown(video, lambda f: {"before": before, "after": after}.get(f), rom, symbols,
                       stats=lambda f: window if f == "window" else None)
    shown.BEFORE, shown.AFTER = 0, 100
    mon, nicks = symbols["wPartyMon1"][1], symbols["wPartyMonNicks"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[symbols["wPartyCount"][1]] = 1
    memory[mon] = species_by_name(rom, symbols)["PIKACHU"]
    memory[mon + 1:mon + 3] = (0, 23)
    memory[mon + 3] = memory[mon + 33] = 9
    memory[mon + 34:mon + 36] = (0, 26)
    memory[mon + 14:mon + 17] = (0, 3, 0x58)
    memory[mon + 27:mon + 29] = (0x4A, 0x5C)
    memory[nicks:nicks + 8] = (0x8F, 0x88, 0x8A, 0x80, 0x82, 0x87, 0x94, 0x50)
    shown.look(0)
    writes = dict((a, v) for a, (v,) in shown(memory))
    assert (writes[mon + 15], writes[mon + 16]) == (3, 0xE8)            # 1000 EXP
    assert (writes[mon + 19], writes[mon + 20]) == (2210 >> 8, 2210 & 255)
    assert mon + 33 not in writes                                       # the game levels it


def test_the_shown_tier_leaves_to_the_game_a_level_up_a_later_menu_shows():
    # 255,082: PIKACHU's box :L20 42/48, then "grew to level 21!" and :L21
    # 44/50; the party menu after the battle lists it :L21 44/50. The
    # emulator's, short of the EXP, must still make the level-up itself.
    from pathlib import Path

    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    before = {"name": "PIKACHU", "level": 9, "hp": 23, "max_hp": 26}
    after = {"name": "PIKACHU", "level": 10, "hp": 25, "max_hp": 28}
    window = {"attack": 18, "defense": 13, "speed": 25, "special": 17}
    menu = [{**after, "status": None}]
    video = ["before"] * 40 + ["after"] * 20 + ["window"] * 20 + ["after"] * 10 + ["menu"] * 10
    shown = Shown(video, lambda f: {"before": before, "after": after}.get(f), rom, symbols,
                  stats=lambda f: window if f == "window" else None,
                  grew=lambda f: ("PIKACHU", 10) if f == "window" else None,
                  party=lambda f: menu if f == "menu" else None)
    shown.BEFORE, shown.AFTER = 0, 100
    memory, _ = _party_memory(rom, symbols, [("PIKACHU", 9, 23, 26)])
    mon = symbols["wPartyMon1"][1]
    memory[mon + 14:mon + 17] = (0, 3, 0x58)
    memory[mon + 27:mon + 29] = (0x4A, 0x5C)
    shown.look(0)
    writes = dict((a, v) for a, (v,) in shown(memory))
    assert (writes[mon + 15], writes[mon + 16]) == (3, 0xE8)            # 1000 EXP
    assert mon + 33 not in writes and mon + 3 not in writes             # the game levels it
    assert mon + 2 not in writes and mon + 35 not in writes             # and its HP


def test_the_shown_tier_holds_back_the_exp_of_a_member_a_box_shows_ungrown():
    # 950,966: VENUSAUR "gained 667 EXP. Points!" and its box stays :L32
    # 102/102; the emulator's, its EXP written further on, grows to L33.
    # The EXP goes to the most the box's level holds.
    from pathlib import Path

    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    box = {"name": "PIKACHU", "level": 9, "hp": 23, "max_hp": 26}
    shown = Shown(["box"] * 100, lambda f: box if f == "box" else None, rom, symbols)
    shown.BEFORE, shown.AFTER = 0, 100
    memory, _ = _party_memory(rom, symbols, [("PIKACHU", 9, 23, 26)])
    mon = symbols["wPartyMon1"][1]
    memory[mon + 14:mon + 17] = (0, 3, 0xF2)                            # 1010 EXP
    memory[mon + 27:mon + 29] = (0x4A, 0x5C)
    shown.look(0)
    writes = dict((a, v) for a, (v,) in shown(memory))
    assert (writes[mon + 14], writes[mon + 15], writes[mon + 16]) == (0, 3, 0xE7)   # 999
    memory[mon + 14:mon + 17] = (0, 3, 0x58)                            # 856: no write
    assert not any(a == mon + 16 for a, _ in shown(memory))


def test_the_shown_tier_looks_as_far_as_a_trainer_battles_first_box():
    # 107,139 in Pewter's gym: the video's battle opens with the inward
    # spiral, the emulator's with the outward -- its lead NIDORAN♀ is :L3,
    # the video's :L12 (a cut). The level shows first in "Go! NIDORAN♀!",
    # 660 frames after the loss, past the trainer's text and DIGLETT.
    from scripts.repair_labels import Shown

    box = {"name": "NIDORAN♀", "level": 12, "hp": 38, "max_hp": 38}
    shown = Shown([None] * 800 + ["box"] * 10, lambda f: box if f else None, b"", {})
    shown.look(140)
    assert shown.boxes == [box]


def test_the_shown_tier_gives_the_member_a_level_up_window_names_the_dvs_it_shows():
    # 85,864: under PIKACHU's box, "NIDORAN♀ grew to level 3!" lists
    # SPECIAL 8; the emulator's NIDORAN♀, at :L3 already, has 7.
    from pathlib import Path

    from poke.party import species_by_name
    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    hud = {"name": "PIKACHU", "level": 10, "hp": 15, "max_hp": 28}
    window = {"attack": 8, "defense": 8, "speed": 8, "special": 8}
    video = ["box"] * 40 + ["grew"] * 40
    shown = Shown(video, lambda f: hud if f else None, rom, symbols,
                  stats=lambda f: window if f == "grew" else None,
                  grew=lambda f: ("NIDORAN♀", 3) if f == "grew" else None)
    species = species_by_name(rom, symbols)
    mon, nicks, size = symbols["wPartyMon1"][1], symbols["wPartyMonNicks"][1], 44
    memory = np.zeros(0x10000, np.uint8)
    memory[symbols["wPartyCount"][1]] = 2
    codes = {"N": 0x8D, "I": 0x88, "D": 0x83, "O": 0x8E, "R": 0x91, "A": 0x80, "♀": 0xF5, "P": 0x8F,
             "K": 0x8A, "C": 0x82, "H": 0x87, "U": 0x94}
    for k, name in enumerate(("NIDORAN♀", "PIKACHU")):
        memory[nicks + 11 * k:nicks + 11 * k + len(name) + 1] = [codes[c] for c in name] + [0x50]
        memory[mon + size * k] = species[name]
    memory[mon + 1:mon + 3] = (0, 16)
    memory[mon + 3] = memory[mon + 33] = 3
    memory[mon + 17:mon + 27] = (0, 42, 0, 37, 0, 37, 0, 50, 0, 27)
    memory[mon + 27:mon + 29] = (0xE0, 0xD9)
    memory[mon + 34:mon + 44] = (0, 16, 0, 8, 0, 8, 0, 8, 0, 7)
    pikachu = mon + size
    memory[pikachu + 1:pikachu + 3] = (0, 15)
    memory[pikachu + 3] = memory[pikachu + 33] = 10
    memory[pikachu + 34:pikachu + 36] = (0, 28)
    memory[symbols["wIsInBattle"][1]] = 1                              # PIKACHU switched in
    shown.look(60)
    writes = dict((a, v) for a, (v,) in shown(memory))
    assert writes[mon + 28] == 0xDA and writes[mon + 43] == 8
    assert not any(pikachu <= a < pikachu + size for a in writes)      # the box agrees
    memory[mon + 33] = 2                                                # not grown yet,
    memory[mon + 14:mon + 17] = (0, 0, 60)                              # its EXP enough
    assert shown(memory) == ()


def test_the_shown_tier_gives_a_member_not_out_the_level_up_a_window_names():
    # 263,993: under NIDORINA's box, "BULBASAUR grew to level 16!"; the
    # emulator's BULBASAUR, :L15 with 2,498 EXP after the 84 the video's
    # gained too, is 37 short of 2,535, and goes on to "NIDORINA gained".
    from pathlib import Path

    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    hud = {"name": "NIDORINA", "level": 17, "hp": 50, "max_hp": 56}
    window = {"attack": 22, "defense": 22, "speed": 25, "special": 30}
    video = ["box"] * 40 + ["grew"] * 40
    shown = Shown(video, lambda f: hud if f else None, rom, symbols,
                  stats=lambda f: window if f == "grew" else None,
                  grew=lambda f: ("BULBASAUR", 16) if f == "grew" else None)
    memory, _ = _party_memory(rom, symbols, [("NIDORINA", 17, 50, 56), ("BULBASAUR", 15, 40, 40)])
    mon = symbols["wPartyMon1"][1]
    bulbasaur = mon + 44
    memory[bulbasaur + 14:bulbasaur + 17] = (0, 2498 >> 8, 2498 & 255)
    memory[bulbasaur + 27:bulbasaur + 29] = (0x18, 0x63)
    shown.look(60)
    writes = dict((a, v) for a, (v,) in shown(memory))
    assert (writes[bulbasaur + 15], writes[bulbasaur + 16]) == (2535 >> 8, 2535 & 255)
    assert bulbasaur + 33 not in writes and bulbasaur + 3 not in writes  # the game levels it
    assert not any(mon <= a < mon + 44 for a in writes)                 # the box agrees
    memory[bulbasaur + 14:bulbasaur + 17] = (0, 2535 >> 8, 2535 & 255)   # its EXP enough
    assert shown(memory) == ()


def test_the_shown_tier_writes_the_moves_a_battle_menu_lists():
    # 107,946: the video's NIDORAN♀ lists SCRATCH first, the emulator's
    # GROWL.
    from pathlib import Path

    from poke.party import moves_by_name
    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    ids = moves_by_name(rom, symbols)
    listed = ("NIDORAN♀", ["SCRATCH", "TACKLE", "GROWL", "DOUBLE KICK"], 0, 35, 35)
    shown = Shown([None] * 40 + ["menu"] * 40, lambda f: None, rom, symbols,
                  moves=lambda f: listed if f == "menu" else None)
    mon, nicks = symbols["wPartyMon1"][1], symbols["wPartyMonNicks"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[symbols["wPartyCount"][1]] = 1
    memory[nicks:nicks + 9] = (0x8D, 0x88, 0x83, 0x8E, 0x91, 0x80, 0x8D, 0xF5, 0x50)   # NIDORAN♀
    memory[mon + 8:mon + 12] = [ids[m] for m in ("GROWL", "TACKLE", "SCRATCH", "DOUBLE KICK")]
    shown.look(60)
    writes = dict((a, v) for a, (v,) in shown(memory))
    assert writes[mon + 8] == ids["SCRATCH"] and writes[mon + 10] == ids["GROWL"]


def _led_by_nidoran(rom, symbols, first_out: int):
    # 126,547 on Route 3: the emulator's party, NIDORAN♀ :L14 43/43 ahead of
    # PIKACHU :L12 32/32, in a trainer battle.
    from poke.party import MON_BYTES, NAME_BYTES, _encode, species_by_name

    ids = species_by_name(rom, symbols)
    species, mon = symbols["wPartySpecies"][1], symbols["wPartyMon1"][1]
    nicks = symbols["wPartyMonNicks"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[symbols["wPartyCount"][1]] = 2
    memory[species:species + 3] = (ids["NIDORAN♀"], ids["PIKACHU"], 0xFF)
    for k, (name, level, hp) in enumerate((("NIDORAN♀", 14, 43), ("PIKACHU", 12, 32))):
        at = mon + MON_BYTES * k
        memory[at] = ids[name]
        memory[at + 1:at + 3] = (0, hp)
        memory[at + 3] = memory[at + 33] = level
        memory[at + 34:at + 36] = (0, hp)
        memory[nicks + NAME_BYTES * k:nicks + NAME_BYTES * (k + 1)] = list(_encode(name))
    memory[symbols["wIsInBattle"][1]] = 2
    memory[symbols["wFirstMonsNotOutYet"][1]] = first_out
    return memory, ids


def _go_pikachu(rom, symbols):
    from scripts.repair_labels import Shown

    hud = {"name": "PIKACHU", "level": 15, "hp": 38, "max_hp": 38}
    shown = Shown([None] * 40 + ["hud"] * 40, lambda f: hud if f else None, rom, symbols)
    shown.look(40)
    return shown


def test_the_shown_tier_puts_first_the_member_a_battle_sends_out():
    # 126,547: "Go! PIKACHU!" at :L15 38/38 -- the video cut grinding and put
    # PIKACHU first. A battle sends out the first member with HP: while the
    # emulator's has not sent its first out, the tier switches the box's
    # member there, as the party menu's SWITCH does, and brings it to the level.
    from pathlib import Path

    from poke.party import MON_BYTES
    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _led_by_nidoran(rom, symbols, first_out=1)
    shown = _go_pikachu(rom, symbols)
    for a, (v,) in shown(memory):
        memory[a] = v
    species, mon = symbols["wPartySpecies"][1], symbols["wPartyMon1"][1]
    assert memory[species:species + 2].tolist() == [ids["PIKACHU"], ids["NIDORAN♀"]]
    assert memory[mon] == ids["PIKACHU"] and memory[mon + 33] == 15 and memory[mon + 35] == 38
    assert memory[mon + MON_BYTES] == ids["NIDORAN♀"] and memory[mon + MON_BYTES + 33] == 14
    assert memory[symbols["wPartyMonNicks"][1]] == 0x8F                # P
    assert shown(memory) == ()                                          # the emulator agrees now


def test_the_shown_tier_switches_no_member_once_a_battle_sent_its_first_out():
    # A box in a battle whose first are out shows a member switched in: the
    # party's order stands, the member's level is written where it is.
    from pathlib import Path

    from poke.party import MON_BYTES
    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _led_by_nidoran(rom, symbols, first_out=0)
    writes = dict((a, v) for a, (v,) in _go_pikachu(rom, symbols)(memory))
    species, mon = symbols["wPartySpecies"][1], symbols["wPartyMon1"][1]
    assert species not in writes and mon not in writes
    assert writes[mon + MON_BYTES + 33] == 15


def test_the_shown_tier_writes_the_money_a_box_shows():
    # 97,541: the museum's box shows ¥655, then ¥605 once the ticket is
    # paid; the emulator has ¥3555. The first it shows is written.
    from poke.symbols import load
    from scripts.repair_labels import Shown

    symbols = load()
    video = [None] * 40 + [655] * 40 + [605] * 20
    shown = Shown(video, lambda f: None, b"", symbols, money=lambda f: f)
    at = symbols["wPlayerMoney"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[at:at + 3] = (0x00, 0x35, 0x55)
    shown.look(60)
    assert dict((a, v) for a, (v,) in shown(memory)) == {at: 0x00, at + 1: 0x06, at + 2: 0x55}
    memory[at:at + 3] = (0x00, 0x06, 0x55)
    assert shown(memory) == ()


class _DrawWall(_HiddenWall):
    """61,714: the game draws a random number at 249 and shows what it drew
    only from 300 (a miss). It sets the byte itself each frame before, so a
    write there is undone; only one on the draw's frame decides it."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        if v < 249:
            self.memory[0xFFD3] = 0
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 249:
            self.drawn.append(v)
            self.memory["missed"] = int(self.memory[0xFFD3] >= 12)
        self.e += 1
        stuck = v >= 300 and not self.memory.get("missed")
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_the_random_bytes_are_written_where_the_game_draws():
    from scripts.repair_labels import Search, repair

    n = 1000
    wall = _DrawWall()
    wall.drawn = []
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and 249 in search.draws
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xFFD3, range(16)),),))
    assert lost == n and edits[0]["edit"] == "write FFD3=12 @249"


class _DamageWall(_HiddenWall):
    """118,739: BROCK's ONIX. The game works a move's damage out at 100 and
    takes it off the HP at 120; what is left shows only from 300 (the
    video's ONIX holds on with 2). A write before 100 is worked over, one
    after 120 comes too late: only one between decides it."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 100:
            self.memory[0xD0D7] = 6
        if v == 120:
            self.memory["hp"] = 10 - self.memory[0xD0D7]
        self.e += 1
        stuck = v >= 300 and self.memory.get("hp") != 2
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_the_damage_is_written_right_after_the_game_works_it_out():
    from scripts.repair_labels import Search, repair

    n = 1000
    wall = _DamageWall()
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xD0D7: 0, 0xCFF2: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and 100 in search.worked
    swept = []
    # The damage with the enemy's level, as ENEMY_STATS gives them: too many
    # to try together here, but the damage alone is not.
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xD0D7, range(256)), (0xCFF2, range(256))),),
                            sweep=lambda *a, **k: swept.append(a) or [])
    assert lost == n and edits[0]["edit"] == "write D0D7=8 @101"


def test_the_damage_alone_is_written_before_the_narrow_beam(monkeypatch):
    """507,265: SLOWPOKE's HP bar after THUNDERSHOCK, 39 in the video, 47
    in the emulator. The damage tier came last, after the narrow beam and the
    other tiers had used the budget. Writing the damage alone takes a few
    replays, so it goes before the narrow beam."""
    import scripts.repair_labels as rl

    n = 1000
    wall = _DamageWall()
    search = rl.Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xD0D7: 0, 0xCFF2: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and 100 in search.worked
    beams = []
    real = rl.beam
    monkeypatch.setattr(rl, "beam", lambda *a, **k: beams.append(a[4]) or real(*a, **k))
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(((0xD0D7, range(256)), (0xCFF2, range(256))),),
                               sweep=lambda *a, **k: [])
    assert lost == n and edits[0]["edit"] == "write D0D7=8 @101"
    assert beams == []


class _CritWall(_DamageWall):
    """723,725: WARTORTLE's WATER GUN on VULPIX, a critical hit in the video
    ("Critical hit!" before "It's super effective!"), none in the emulator.
    The game rolls the hit at 100 with the damage; from 300 the video shows
    both, the HP and the text: the damage alone plays no further."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 100:
            self.memory[0xD0D7], self.memory[0xD05D] = 6, 0
        if v == 120:
            self.memory["hp"] = 10 - self.memory[0xD0D7]
        self.e += 1
        stuck = v >= 300 and (self.memory.get("hp") != 2 or self.memory[0xD05D] != 1)
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_the_damage_is_written_with_the_critical_hit_the_video_shows():
    import scripts.repair_labels as rl

    n = 1000
    wall = _CritWall()
    search = rl.Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xD0D7: 0, 0xD05D: 0, 0xCFF2: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and 100 in search.worked
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(((0xD0D7, range(256)), (0xCFF2, range(256))),),
                               sweep=lambda *a, **k: [])
    assert lost == n and edits[0]["edit"].startswith("write D0D7+D05D=") and "@101" in edits[0]["edit"]


class _ClampedCritWall(_DamageWall):
    """1,373,389: PIKACHU's THUNDERBOLT on DEWGONG, a critical hit in the
    emulator (12, rolled at 100), none in the video (8, the HP 2 left). The
    emulator's KOs: at 200, taking it, the game cuts the damage down to the
    HP there was, so it changes there too -- the last place it was worked
    out, too late to write it, and the only one the damage step tried."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 100:
            self.memory[0xD0D7], self.memory[0xD05D] = 12, 1
        if v == 200:
            self.memory[0xD0D7] = min(self.memory[0xD0D7], self.memory[0xCFE6])
            self.memory[0xCFE6] -= self.memory[0xD0D7]
        self.e += 1
        stuck = v >= 300 and (self.memory[0xCFE6] != 2 or self.memory[0xD05D] != 0)
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_the_damage_is_written_where_it_was_rolled_not_where_it_was_cut_to_the_hp(monkeypatch):
    import scripts.repair_labels as rl

    n = 1000
    wall = _ClampedCritWall()
    search = rl.Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xD0D7: 0, 0xD05D: 0, 0xCFF2: 0,
                                  0xCFE5: 0, 0xCFE6: 10}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and {100, 200} <= search.worked and search.cut == {200}
    beams = []
    real = rl.beam
    monkeypatch.setattr(rl, "beam", lambda *a, **k: beams.append(a[4]) or real(*a, **k))
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(((0xD0D7, range(256)), (0xCFF2, range(256))),),
                               sweep=lambda *a, **k: [])
    assert lost == n and edits[0]["edit"] == "write D0D7+D05D=8/0 @101"
    assert beams == []


class _BigHitWall(_DamageWall):
    """1,405,776: GENGAR's PSYCHIC on NIDOQUEEN (153 HP), 303 in the emulator
    (a critical hit: wDamage 01 2F), 125 in the video (28 left). Writing the
    damage's low byte alone leaves 256 or more: a KO whatever is written."""

    crit = 1

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 100:
            self.memory[0xD0D6], self.memory[0xD0D7], self.memory[0xD05D] = 1, 0x2F, 1
        if v == 200:
            damage = min(self.memory[0xD0D6] << 8 | self.memory[0xD0D7], 153)
            self.memory["hp"] = 153 - damage
        self.e += 1
        stuck = v >= 300 and (self.memory.get("hp") != 28 or self.memory[0xD05D] != self.crit)
        return v, 1.0, TEXT_LIMIT if stuck else 0


class _BigCritWall(_BigHitWall):
    crit = 0


def _big_hit(wall):
    import scripts.repair_labels as rl

    n = 1000
    search = rl.Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xD0D6: 0, 0xD0D7: 0, 0xD05D: 0, 0xCFF2: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and 100 in search.worked
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(((0xD0D7, range(256)), (0xCFF2, range(256))),),
                               sweep=lambda *a, **k: [])
    return lost, edits


def test_a_damage_of_256_or_more_is_written_whole():
    lost, edits = _big_hit(_BigHitWall())
    assert lost == 1000 and edits[0]["edit"] == "write D0D6+D0D7=0/125 @101"


def test_a_damage_of_256_or_more_is_written_whole_with_the_critical_hit_the_other_way():
    lost, edits = _big_hit(_BigCritWall())
    assert lost == 1000 and edits[0]["edit"] == "write D0D6+D0D7+D05D=0/125/0 @101"


class _OneOffHpWall(_DamageWall):
    """1,417,861: AERODACTYL's hit on BLASTOISE (145 HP), 89 in the video
    (56 left), a critical hit for 180 in the emulator. 88, 89 and 90 all
    play on: the 1 HP the others leave off shows as one digit, text under
    TEXT_LIMIT. The write nearest the emulator's 180, 90, was taken, and
    the HP 1 off lost sync 1,300 frames on, with SURF's damage."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 100:
            self.memory[0xD0D7] = 50
        if v == 200:
            self.memory["hp"] = 100 - self.memory[0xD0D7]
        self.e += 1
        if v < 300:
            return v, 1.0, 0
        off = abs(self.memory["hp"] - 81)
        return (v, 1.0, 0) if off == 0 else (v, 0.9995, 3) if off == 1 else (v, 1.0, TEXT_LIMIT)


def test_of_the_damages_that_play_as_far_the_one_nearest_the_video_is_written():
    import scripts.repair_labels as rl

    n = 1000
    search = rl.Search(_OneOffHpWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xD0D7: 0, 0xCFF2: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and 100 in search.worked
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(((0xD0D7, range(256)), (0xCFF2, range(256))),),
                               sweep=lambda *a, **k: [])
    assert lost == n and edits[0]["edit"] == "write D0D7=19 @101"


class _MovePickWall(_HiddenWall):
    """129,568: the BUG CATCHER's CATERPIE picks its move on a draw at 50, as
    the turn starts; the turn's damage is worked out from 70; the move it
    picked shows only from 380 (TACKLE, the emulator's STRING SHOT) -- past
    the draws near the loss, and on frames as near the video as any."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        if v < 50:
            self.memory[0xFFD3] = 0
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 50:
            self.drawn.append(v)
            self.memory["tackle"] = int(self.memory[0xFFD3] >= 128)
        if v == 70:
            self.memory[0xD0D7] = 18
        self.e += 1
        stuck = v >= 380 and not self.memory.get("tackle")
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_the_random_bytes_are_written_where_a_turn_drew_before_its_damage():
    from scripts.repair_labels import DRAW_SPAN, RESYNC_LEADS, Search, repair

    n = 1000
    wall = _MovePickWall()
    wall.drawn = []
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xD0D7: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 380 and 50 in search.draws and 70 in search.worked
    assert lost - 50 > DRAW_SPAN and 50 not in [max(lost - lead, 0) for lead in RESYNC_LEADS]
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xFFD3, range(0, 256, 64)),),))
    assert lost == n and edits[0]["edit"] == "write FFD3=128 @50"


def test_the_draw_that_picked_the_move_is_written_before_the_narrow_beam(monkeypatch):
    """527,314: MEOWTH's GROWL in the video, SCRATCH in the emulator, picked
    on a draw 327 frames before the loss as the turn began. The budget went
    on the small tiers and the tied sets before the full resync reached it.
    hRandomAdd alone at the draws just before the last turn's damage takes a
    few hundred replays, so it goes before the narrow beam."""
    import scripts.repair_labels as rl

    n = 1000
    wall = _MovePickWall()
    wall.drawn = []
    search = rl.Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xD0D7: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 380 and 50 in search.draws and 70 in search.worked
    beams = []
    real = rl.beam
    monkeypatch.setattr(rl, "beam", lambda *a, **k: beams.append(a[4]) or real(*a, **k))
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(((0xFFD3, range(256)), (0xFFD4, range(256))),),
                               sweep=lambda *a, **k: [])
    assert lost == n and edits[0]["edit"].startswith("write FFD3=128") and "@50" in edits[0]["edit"]
    assert beams == []


class _SideEffectWall(_HiddenWall):
    """1,094,116: HYPNO picks its move on a draw at 50, as the turn starts
    (HEADBUTT in the video, CONFUSION in the emulator); PIKACHU's
    THUNDERBOLT, worked out from 70, paralyzes it on the draw at 250 after
    (the video's did not). Both show from 380, together: a write at either
    draw alone plays no further."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        if v < 50 or 50 < v < 250:
            self.memory[0xFFD3] = 0
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 50:
            self.drawn.append(v)
            self.memory["headbutt"] = int(self.memory[0xFFD3] >= 128)
        if v == 70:
            self.memory[0xD0D7] = 18
        if v == 250:
            self.drawn.append(v)
            self.memory[0xCFE8] = 64 if self.memory[0xFFD3] < 26 else 0
        self.e += 1
        stuck = v >= 380 and (not self.memory.get("headbutt") or self.memory.get(0xCFE8))
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_side_effects_draw_is_written_with_the_turns_move_draw_on_top():
    import scripts.repair_labels as rl

    n = 1000
    wall = _SideEffectWall()
    wall.drawn = []
    search = rl.Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xD0D7: 0, 0xCFE8: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 380 and {50, 250} <= search.draws and 70 in search.worked
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=0, max_window=300,
                               tiers=(((0xFFD3, range(256)), (0xFFD4, range(256))),),
                               sweep=lambda *a, **k: [], stuck_budget=600)
    assert lost == n
    assert "@250" in edits[0]["edit"] and "@50" in edits[0]["edit"]


class _DisableWall(_HiddenWall):
    """1,190,216: GRIMER's DISABLE, drawn at 350 (the slot from hRandomAdd),
    disabled the video's WATER GUN (slot 1), the emulator's SURF (slot 0);
    it shows from 600, 250 frames on. Damage was worked out from 300; the
    turn's own draw, at 100, came more than DRAW_SPAN frames before it."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        if v not in (100, 350):
            self.memory[0xFFD3] = 0
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v in (100, 350):
            self.drawn.append(v)
        if v == 300:
            self.memory[0xD0D7] = 18
        if v == 350:
            self.memory[0xD06C] = (self.memory[0xFFD3] & 3) << 4 | 3
        self.e += 1
        stuck = v >= 600 and self.memory[0xD06C] >> 4 != 1
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_the_move_a_disable_drew_is_written_where_the_turn_drew_nothing_near():
    import scripts.repair_labels as rl

    n = 1200
    wall = _DisableWall()
    wall.drawn = []
    search = rl.Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xD0D7: 0, 0xD06C: 0,
                                  0xD071: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 600 and {100, 350} <= search.draws and 300 in search.worked
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=0, max_window=300,
                               tiers=(((0xFFD3, range(256)), (0xFFD4, range(256))),),
                               sweep=lambda *a, **k: [], stuck_budget=600)
    assert lost == n
    assert "@350" in edits[0]["edit"]


class _WildSlotWall(_HiddenWall):
    """736,202: a wild GASTLY at L25 in the video, L23 in the emulator.
    The step's draw at 50 met it (hRandomAdd) and picked its slot, the level
    (hRandomSub); the battle starts at 60, and the level shows from 380."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 50:
            self.drawn.append(v)
            self.memory["level"] = 25 if self.memory[0xFFD4] >= 200 else 23
        if v == 60:
            self.memory[0xD056] = 1
        if v == 70:
            self.memory[0xD0D7] = 18
        self.e += 1
        stuck = v >= 380 and self.memory.get("level") != 25
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_the_slot_of_a_wild_pokemon_is_written_before_the_narrow_beam(monkeypatch):
    """hRandomSub alone at the draw that met the wild POKéMON: the full
    resync sweeps it only after widening, and at 736,202 the budget went
    on the beams and the small tiers first."""
    import scripts.repair_labels as rl

    n = 1000
    wall = _WildSlotWall()
    wall.drawn = []
    search = rl.Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0, 0xD056: 0,
                                  0xD0D7: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 380 and 50 in search.draws and 60 in search.met
    beams = []
    real = rl.beam
    monkeypatch.setattr(rl, "beam", lambda *a, **k: beams.append(a[4]) or real(*a, **k))
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(((0xFFD3, range(256)), (0xFFD4, range(256))),),
                               sweep=lambda *a, **k: [])
    assert lost == n and edits[0]["edit"].startswith("write FFD4=") and "@50" in edits[0]["edit"]
    assert beams == []


class _StillTilesWall(_HiddenWall):
    """1,161,566, ARTICUNO: the battle began at 60 (wIsInBattle), and the
    video's water stopped turning a few frames on; the emulator's turned on
    through the flash. Out of sync from 160 unless hTileAnimations went to
    0 within 63-70: the tiles stop on the turn they were on."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 60:
            self.memory[0xD056] = 1
        if self.memory[0xFFD7] and "stopped" not in self.memory:
            self.memory["turn"] = v
        elif "stopped" not in self.memory:
            self.memory["stopped"] = self.memory["turn"]
        self.e += 1
        stuck = v >= 160 and not 62 <= self.memory.get("stopped", -1) <= 69
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_the_tiles_are_stopped_as_the_battle_began_before_the_narrow_beam(monkeypatch):
    """hTileAnimations written 0 just after the frame the battle began:
    none of the tiers' leads (40, 80, ... before the loss) falls in the few
    frames the video's water stopped on, and the tile tier's 168 replays at
    each took 1,500 CPU-s of the wall's 2,400 (1,161,566)."""
    import scripts.repair_labels as rl

    n = 1000
    wall = _StillTilesWall()
    wall.drawn = []
    search = rl.Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0, 0xD056: 0,
                                  0xFFD7: 1, 0xD0D7: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 160 and search.met == {60}
    beams = []
    real = rl.beam
    monkeypatch.setattr(rl, "beam", lambda *a, **k: beams.append(a[4]) or real(*a, **k))
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(((0xFFD3, range(256)), (0xFFD4, range(256))),),
                               sweep=lambda *a, **k: [])
    assert lost == n and edits[0]["edit"].startswith("write FFD7=0 @")
    assert 62 <= int(edits[0]["edit"].split("@")[1]) <= 69
    assert beams == []


class _TwoTurnWall(_MovePickWall):
    """... with a turn before, its damage worked out at 20: a write there
    replays the most frames, and the search's budget went on it (574 s at
    128,356) before the draw that decides (129,255)."""

    def step(self):
        if self.e == 20:
            self.memory[0xD0D7] = 5
        for address, _ in self.writes.get(self.e, ()):
            if (self.e, address) not in self.tried:
                self.tried.append((self.e, address))
        return super().step()


def test_the_writes_nearest_the_loss_are_tried_first():
    from scripts.repair_labels import Search, repair

    n = 1000
    wall = _TwoTurnWall()
    wall.drawn, wall.tried = [], []
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xD0D7: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 380 and {20, 70} <= search.worked
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xFFD3, range(0, 256, 64)),), ((0xD0D7, range(4)),)))
    assert lost == n
    assert (50, 0xFFD3) in wall.tried and (21, 0xD0D7) not in wall.tried


class _OldDamageWall(_HiddenWall):
    """154,990: the last damage the game worked out was the battle before's,
    9,168 frames back (145,822); 256 writes there, each replayed to the
    loss, took 1,641 of the wall's 2,400 CPU-s, and the beam none. Here
    damage is worked out at 20 and at `near`, and the loss is at 900
    whatever is written."""

    def __init__(self, near):
        super().__init__()
        self.near, self.tried = near, []

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        if v in (20, self.near):
            self.memory[0xD0D7] = 5 + v % 7
        for address, _ in self.writes.get(v, ()):
            if (v, address) not in self.tried:
                self.tried.append((v, address))
        self.e += 1
        return v, 1.0, TEXT_LIMIT if v >= 900 else 0


def test_damage_worked_out_further_back_than_the_deepest_lead_is_not_written():
    from scripts.repair_labels import RESYNC_LEADS, Search, resync

    n = 1200
    for near in (400, 20):
        wall = _OldDamageWall(near)
        search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xD0D7: 0}), n)
        masks = np.zeros(n, np.int64)
        lost = search.base(masks, 0)
        assert lost == 900 and {20, near} <= search.worked
        assert lost - 21 > RESYNC_LEADS[-1] >= lost - 401
        assert resync(search, masks, lost, n, (((0xD0D7, range(4)),),)) is None
        assert ((401, 0xD0D7) in wall.tried) == (near == 400)
        assert (21, 0xD0D7) not in wall.tried


class _DeepWall(_HiddenWall):
    """Out of sync from 1000 unless 0xB0 holds 5 by 700: a write that only
    a lead of 320 or more reaches (154,990: the enemy's DVs, before its
    turn's damage is worked out)."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 700:
            self.memory["set"] = self.memory.get(0xB0) == 5
        self.e += 1
        return v, 1.0, TEXT_LIMIT if v >= 1000 and not self.memory.get("set") else 0


def test_every_leads_small_writes_come_before_any_leads_sweep():
    # 154,990: the sweeps of the enemy's stats, the party's and the random
    # bytes took 90 to 190 s on four workers at each of leads 40, 80 and
    # 160, and the budget ran out before the enemy's DVs at lead 320.
    from scripts.repair_labels import Search, resync

    n = 2000
    search = Search(_DeepWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xB0: 0, 0xFFD3: 0, 0xFFD4: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 1000
    swept = []
    found = resync(search, masks, lost, n,
                   (((0xFFD3, range(256)), (0xFFD4, range(256))), ((0xB0, range(8)),)),
                   sweep=lambda *a, **k: swept.append(a[6]) or [])
    assert found is not None and found.what == "write 00B0=5 @680"
    assert swept == []


class _LateWall(_HiddenWall):
    """119,023: from 250 this emulator shows each video frame 5 frames early
    (the video's game took longer over a battle's text), which the judge
    forgives till 300, where the screen shakes."""

    def save(self):
        return self.e, self.offset, dict(self.memory)

    def load(self, snapshot):
        self.e, self.offset, memory = snapshot
        self.memory = dict(memory)

    def step(self):
        from scripts.sync_opening import SHIFT, TEXT_LIMIT

        v = self.e + self.offset
        k = sum(value for address, value in self.writes.get(v, ()) if address == SHIFT)
        if k > 0:
            self.offset += k
            v += k
        shows = self.e + 5 if self.e >= 250 else self.e
        self.e += 1
        return v, 1.0, TEXT_LIMIT if v >= 300 and shows != v else 0


def test_a_shift_moves_the_replay_down_the_video_where_the_game_took_longer():
    from scripts.repair_labels import TIMING, Search, parse_tiers, repair

    assert parse_tiers("shift") == (TIMING,)
    n = 1000
    wall = _LateWall()
    search = Search(wall, (0, 0, {0xFFD8: 0, 0xD084: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300, tiers=(TIMING,))
    assert lost == n and edits[0]["edit"] == "shift 5 @260"


class _EarlyWall(_LateWall):
    """194,838: from 250 this emulator shows each video frame 5 frames late
    (the capture dropped frames over an evolution's text, the tracker held
    by text that changes every 3 frames), which the judge forgives till 300,
    where the screen goes from white to the map."""

    def step(self):
        from scripts.sync_opening import SHIFT, TEXT_LIMIT

        v = self.e + self.offset
        k = sum(value for address, value in self.writes.get(v, ()) if address == SHIFT)
        if k < 0:
            self.e -= k
            self.offset += k
        shows = self.e - 5 if self.e >= 250 else self.e
        self.e += 1
        return v, 1.0, TEXT_LIMIT if v >= 300 and shows != v else 0


def test_a_negative_shift_plays_the_frames_the_capture_dropped():
    from scripts.repair_labels import TIMING, Search, repair

    n = 1000
    search = Search(_EarlyWall(), (0, 0, {0xFFD8: 0, 0xD084: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300, tiers=(TIMING,))
    assert lost == n and edits[0]["edit"] == "shift -5 @260"


class _SlowWaveWall(_LateWall):
    """1,419,207: BLASTOISE's SURF on AERODACTYL, 118 in the emulator, about
    137 in the video, which also took longer over the wave than PyBoy's
    (the 959,587 kind). The damage is worked out at 100 and taken at 120;
    from 250 this emulator shows each video frame 5 frames early, which the
    judge forgives till 310, where the text changes. The damage alone plays
    to 310, short of MARGIN, and the shift alone no further."""

    def step(self):
        from scripts.sync_opening import SHIFT, TEXT_LIMIT

        v = self.e + self.offset
        for address, value in self.writes.get(v, ()):
            if address != SHIFT:
                self.memory[address] = value
        k = sum(value for address, value in self.writes.get(v, ()) if address == SHIFT)
        if k > 0:
            self.offset += k
            v += k
        if self.e == 100:
            self.memory[0xD0D7] = 6
        if self.e == 120:
            self.memory["hp"] = 10 - self.memory[0xD0D7]
        shows = self.e + 5 if self.e >= 250 else self.e
        self.e += 1
        stuck = (v >= 300 and self.memory.get("hp") != 2) or (v >= 310 and shows != v)
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_damage_short_of_the_margin_is_given_the_small_tiers_where_it_loses(monkeypatch):
    """... before the narrow beam: at 1,419,207 the beams and the tiers at
    the loss took the whole budget, and the damage was never tried again."""
    import scripts.repair_labels as rl

    n = 1000
    search = rl.Search(_SlowWaveWall(), (0, 0, {0xFFD8: 0, 0xD084: 0, 0xD0D7: 0, 0xCFF2: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and 100 in search.worked
    beams = []
    real = rl.beam
    monkeypatch.setattr(rl, "beam", lambda *a, **k: beams.append(a[4]) or real(*a, **k))
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.TIMING, ((0xD0D7, range(256)), (0xCFF2, range(256)))),
                               sweep=lambda *a, **k: [])
    assert lost == n and edits[0]["edit"].startswith("write D0D7=8 @101 + shift 5 @")
    assert beams == []


class _ParalysisWall(_LateWall):
    """135,890: THUNDERSHOCK paralyses the video's WEEDLE -- the draw at 250
    holding 9 here. With that the emulator plays on to 315, short of MARGIN,
    into the shake, which it shows a frame before the video does: a shift
    of 1 takes it on -- after 300, as the HP bar drains frame by frame from
    280 and a video frame skipped there is out of sync."""

    def step(self):
        from scripts.sync_opening import SHIFT, TEXT_LIMIT

        v = self.e + self.offset
        k = sum(value for address, value in self.writes.get(v, ()) if address == SHIFT)
        if k > 0:
            self.offset += k
            v += k
        for address, value in self.writes.get(v, ()):
            if address != SHIFT:
                self.memory[address] = value
        if self.e == 250:
            self.drawn.append(v)
            self.memory["para"] = int(self.memory[0xFFD3] == 9)
        para = self.memory.get("para")
        shows = self.e + 1 if para and self.e >= 315 else self.e
        self.e += 1
        stuck = ((v >= 300 and not para) or (v >= 315 and shows != v)
                 or (280 <= self.e - 1 < 300 and v != self.e - 1))
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_write_short_of_the_margin_is_completed_by_another_write():
    from scripts.repair_labels import TIMING, Search, repair

    n = 1000
    wall = _ParalysisWall()
    wall.drawn = []
    search = Search(wall, (0, 0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and 250 in search.draws
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xFFD3, range(16)),), TIMING))
    assert lost == n
    assert edits[0]["edit"].startswith("write FFD3=9 @250 + shift 1 @300"), edits


def test_the_shown_tier_writes_the_bag_a_list_shows():
    # 65,192: the video's bag lists POTION x5, TOWN MAP, POKé BALL x10 --
    # bought in the grinding the video cut out.
    from pathlib import Path

    from poke.party import items_by_name
    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    ids = items_by_name(rom, symbols)
    listed = [("POTION", 5), ("TOWN MAP", 1), ("POKé BALL", 10)]
    video = [None] * 50 + ["bag"] * 50
    shown = Shown(video, lambda f: None, rom, symbols, bag=lambda f: listed if f == "bag" else None)
    count, at = symbols["wNumBagItems"][1], symbols["wBagItems"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[count] = 2
    memory[at:at + 5] = (ids["POTION"], 2, ids["TOWN MAP"], 1, 0xFF)
    shown.look(60)
    writes = dict((a, v) for a, (v,) in shown(memory))
    assert writes[count] == 3 and writes[at + 5] == 10
    for a, v in writes.items():
        memory[a] = v
    assert shown(memory) == ()


def test_the_shown_tier_writes_the_bag_its_list_shows_scrolled_screen_by_screen():
    # 665,911: the video's bag, after a cut, scrolled down a screen of four
    # at a time: its first screen as the emulator's, then OLD AMBER where
    # the emulator's has a POKé BALL. The screens overlapping, one list.
    from pathlib import Path

    from poke.party import items_by_name
    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    ids = items_by_name(rom, symbols)
    items = [("BICYCLE", 1), ("TOWN MAP", 1), ("REPEL", 1), ("HELIX FOSSIL", 3),
             ("OLD AMBER", 1), ("REVIVE", 5)]
    screens = {"a": items[0:4], "b": items[1:5], "c": items[2:6]}
    video = [None] * 50 + ["a"] * 10 + ["b"] * 10 + ["c"] * 10 + ["b"] * 10 + [None] * 10
    shown = Shown(video, lambda f: None, rom, symbols, bag=lambda f: screens.get(f))
    count, at = symbols["wNumBagItems"][1], symbols["wBagItems"][1]
    memory = np.zeros(0x10000, np.uint8)
    held = [("BICYCLE", 1), ("TOWN MAP", 1), ("REPEL", 1), ("HELIX FOSSIL", 3), ("POKé BALL", 4)]
    memory[count] = len(held)
    for i, (name, q) in enumerate(held):
        memory[at + 2 * i:at + 2 * i + 2] = (ids[name], q)
    memory[at + 2 * len(held)] = 0xFF
    shown.look(60)
    writes = dict((a, v) for a, (v,) in shown(memory))
    for a, v in writes.items():
        memory[a] = v
    bag = [(int(memory[at + 2 * i]), int(memory[at + 2 * i + 1])) for i in range(int(memory[count]))]
    assert bag[:6] == [(ids[n], q) for n, q in items]
    assert shown(memory) == ()


def test_the_shown_tier_writes_the_bag_a_list_shows_long_after_the_loss():
    # 1,123,515: the Super Rod guru's "no room" -- the emulator's bag full
    # with HM03, HM04 and TM06 the video's player put away in a cut. The
    # video's next list, 1,185 frames on, ends ..., TM39, TM16, SUPER ROD,
    # CANCEL: the bag without them, the rod the guru gives after the loss
    # left out.
    from pathlib import Path

    from poke.party import items_by_name
    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    ids = items_by_name(rom, symbols)
    listed = [("POTION", 5), ("TM39", 1), ("SUPER ROD", 1), ("CANCEL", 0)]
    lost = 60
    video = [None] * (lost + 1200) + ["bag"] * 10 + [None] * 10
    shown = Shown(video, lambda f: None, rom, symbols, bag=lambda f: listed if f == "bag" else None)
    count, at = symbols["wNumBagItems"][1], symbols["wBagItems"][1]
    memory = np.zeros(0x10000, np.uint8)
    held = [("POTION", 5), ("HM03", 1), ("TM39", 1)]
    memory[count] = len(held)
    for i, (name, q) in enumerate(held):
        memory[at + 2 * i:at + 2 * i + 2] = (ids[name], q)
    memory[at + 2 * len(held)] = 0xFF
    shown.look(lost)
    writes = dict((a, v) for a, (v,) in shown(memory))
    for a, v in writes.items():
        memory[a] = v
    bag = [(int(memory[at + 2 * i]), int(memory[at + 2 * i + 1])) for i in range(int(memory[count]))]
    assert bag == [(ids["POTION"], 5), (ids["TM39"], 1)]
    assert shown(memory) == ()


def test_the_shown_tier_writes_where_the_bags_list_opens_scrolled_to():
    # 1,058,953: the video's bag opens on MAX POTION, its first item; the
    # emulator's list scroll is 14, left from an 18-item list scrolled to
    # its end (the video's player had used the bag since, where the search
    # wrote the RARE CANDY used), and its bag draws three items and CANCEL.
    from pathlib import Path

    from poke.party import items_by_name
    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    ids = items_by_name(rom, symbols)
    items = [("MAX POTION", 1), ("HM03", 1), ("HM04", 1), ("RARE CANDY", 1)]
    screens = {"a": items, "b": items[1:] + [("CANCEL", 0)]}
    video = [None] * 50 + ["a"] * 10 + ["b"] * 10 + [None] * 10
    shown = Shown(video, lambda f: None, rom, symbols, bag=lambda f: screens.get(f))
    count, at = symbols["wNumBagItems"][1], symbols["wBagItems"][1]
    scroll = symbols["wListScrollOffset"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[count] = len(items)
    for i, (name, q) in enumerate(items):
        memory[at + 2 * i:at + 2 * i + 2] = (ids[name], q)
    memory[at + 2 * len(items)] = 0xFF
    memory[scroll] = 14
    shown.look(60)
    assert dict((a, v) for a, (v,) in shown(memory)) == {scroll: 0}
    memory[scroll] = 0
    assert shown(memory) == ()
    # Opened scrolled one down (its first screen HM03 on), it is 1.
    shown = Shown([None] * 50 + ["b"] * 10, lambda f: None, rom, symbols,
                  bag=lambda f: screens.get(f))
    shown.look(60)
    assert dict((a, v) for a, (v,) in shown(memory)) == {scroll: 1}


def test_the_shown_tier_does_not_take_the_pcs_item_box_for_the_bag():
    # 1,177,512: the video's PC lists the items in its box -- "What do you
    # want to withdraw?" -- TM46, HELIX FOSSIL, OLD AMBER, GOOD ROD; and the
    # same list on the frames the prompt is blank between (1,178,140). The
    # tier wrote it as the bag: the emulator's full at 20, OLD AMBER (the
    # one withdrawn) not in it, and "Your pack is crammed full!" at
    # 1,183,999 where the video's player got TM35. A list the box prompt
    # shows is the box's, not the bag's: where it shows blank, too. The
    # bag a DEPOSIT lists is still the bag.
    from pathlib import Path

    from poke.party import items_by_name
    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    ids = items_by_name(rom, symbols)
    boxed = [("TM46", 1), ("HELIX FOSSIL", 1), ("OLD AMBER", 1), ("GOOD ROD", 1)]
    held = [("POTION", 5), ("TOWN MAP", 1)]
    count, at = symbols["wNumBagItems"][1], symbols["wBagItems"][1]

    def bag_memory():
        memory = np.zeros(0x10000, np.uint8)
        memory[count] = len(held)
        for i, (name, q) in enumerate(held):
            memory[at + 2 * i:at + 2 * i + 2] = (ids[name], q)
        memory[at + 2 * len(held)] = 0xFF
        return memory

    screens = {"withdraw": boxed, "blank": boxed, "deposit": [("POTION", 5), ("REPEL", 2)]}
    video = [None] * 50 + ["blank"] * 10 + ["withdraw"] * 10 + ["blank"] * 10 + [None] * 10
    shown = Shown(video, lambda f: None, rom, symbols, bag=lambda f: screens.get(f),
                  box=lambda f: f == "withdraw")
    shown.look(60)
    # The box's list goes to the box: the bag as it was.
    writes = dict((a, v) for a, (v,) in shown(bag_memory()))
    box_count, box_at = symbols["wNumBoxItems"][1], symbols["wBoxItems"][1]
    assert not any(at <= a < at + 41 or a == count for a in writes), writes
    assert writes[box_count] == 4 and writes[box_at + 4] == ids["OLD AMBER"]
    # Long after the loss, the bag left as it is.
    video = [None] * 1260 + ["withdraw"] * 10 + ["blank"] * 10 + [None] * 10
    shown = Shown(video, lambda f: None, rom, symbols, bag=lambda f: screens.get(f),
                  box=lambda f: f == "withdraw")
    shown.look(60)
    assert shown(bag_memory()) == ()
    # A DEPOSIT's list, no box prompt: the bag.
    video = [None] * 50 + ["withdraw"] * 10 + ["deposit"] * 10 + [None] * 10
    shown = Shown(video, lambda f: None, rom, symbols, bag=lambda f: screens.get(f),
                  box=lambda f: f == "withdraw")
    shown.look(60)
    writes = dict((a, v) for a, (v,) in shown(bag_memory()))
    assert writes[at + 2] == ids["REPEL"] and writes[at + 3] == 2
    assert writes[symbols["wNumBoxItems"][1]] == 4


def test_the_pc_box_prompt_reads_from_the_text_box():
    from poke.screens import pc_box_prompt

    assert pc_box_prompt(["What do you want", "to withdraw?"])
    assert pc_box_prompt(["Withdrew", "OLD AMBER."])
    assert pc_box_prompt(["What do you want", "to toss?"])
    assert not pc_box_prompt(["What do you want", "to deposit?"])
    assert not pc_box_prompt(["Is it OK to toss", "POTION?"])
    assert not pc_box_prompt(["", ""])


class _OnsetWall(_HiddenWall):
    """70,174 in Viridian's nickname house: the NPCs walked off on draws
    made just after the player came in, 900 frames before one stood in the
    player's way. Here a draw at 120 decides it (a write before is undone by
    the game's stirring); from it to 300 the frames are a sprite's worth
    off -- inside what the judge forgives -- except 40 behind a text box;
    from 300 out of sync. A draw at 280 decides nothing."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        if v < 120:
            self.memory[0xFFD3] = 0
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v in (120, 280):
            self.drawn.append(v)
        if v == 120:
            self.memory["walked"] = int(self.memory[0xFFD3] >= 12)
        self.e += 1
        right = self.memory.get("walked", 0)
        share = 1.0 if v < 120 or right or 200 <= v < 240 else 0.99
        return v, share, TEXT_LIMIT if v >= 300 and not right else 0


def test_the_random_bytes_are_written_where_a_forgiven_difference_began():
    from scripts.repair_labels import Search, onset, repair

    n = 1000
    wall = _OnsetWall()
    wall.drawn = []
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and onset(search, lost) == 120
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xFFD3, range(16)),),))
    assert lost == n and edits[0]["edit"] == "write FFD3=12 @120"


class _EnteredWall(_HiddenWall):
    """212,057 in Cerulean's mart: the man who walks at random took his
    first step on the draw just after the player came in, and stood where
    the video's did not; the A the video's player talks to him with talked
    to no one. Here the map changes at 110 and the draw at 135 decides it,
    165 frames before the loss at 300 -- past the draws looked at before
    it. In the city at 30, one frame off (a sprite mid-step), under GAP near
    frames before the difference in the mart begins."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        if v < 135:
            self.memory[0xFFD3] = 0
        self.memory[0xD35D] = 3 if v < 110 else 67
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 135:
            self.drawn.append(v)
            self.memory["walked"] = int(self.memory[0xFFD3] >= 12)
        self.e += 1
        right = self.memory.get("walked", 0)
        share = 0.99 if v == 30 or (v >= 135 and not right) else 1.0
        return v, share, TEXT_LIMIT if v >= 300 and not right else 0


def test_the_random_bytes_are_written_where_a_difference_began_on_the_map_the_loss_is_on():
    from scripts.repair_labels import Search, onset, repair

    n = 1000
    wall = _EnteredWall()
    wall.drawn = []
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and onset(search, lost) == 30
    assert onset(search, lost, since=110) == 135
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xFFD3, range(16)),),))
    assert lost == n and edits[0]["edit"] == "write FFD3=12 @135"


class _EnteredLuckyWall(_EnteredWall):
    """... and a draw at 280, near the loss, which by luck also puts it
    right (hRandomAdd 3), the man still a sprite off before it; the game
    stirs the random bytes from 136 on."""

    def step(self):
        v = self.e
        if 136 <= v < 280:
            self.memory[0xFFD3] = 0
        if v == 280:
            for address, value in self.writes.get(v, ()):
                self.memory[address] = value
            self.drawn.append(v)
            if self.memory[0xFFD3] == 3:
                self.memory["walked"] = 1
        return super().step()


def test_the_draws_where_a_difference_began_on_the_map_go_before_those_nearest_the_loss():
    # 212,057: the kinds of what the draw nearest the loss did took half the
    # budget left, and the mart's man's first step, 131 frames back, never
    # had its turn.
    from scripts.repair_labels import Search, repair

    n = 1000
    wall = _EnteredLuckyWall()
    wall.drawn = []
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and 280 in search.draws
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xFFD3, range(16)),),))
    assert lost == n and edits[0]["edit"] == "write FFD3=12 @135"


class _MetWall(_HiddenWall):
    """336,795 on Route 5: the step into the grass at 110 met a wild
    POKéMON on the encounter's draw, whose hRandomSub picked the species
    (JIGGLYPUFF, the video's ABRA); it shows only from 300, after the
    flashes, the wipe and the slide in (220 frames in the video) -- past the
    draws near the loss. wIsInBattle goes to 1 on the frame. The game stirs
    the random bytes each frame before, undoing a write made earlier: to 109
    and 0 going into the draw at 110 -- and on it, after its writes, by 50
    more before the check reads it: it meets on 159 read, 109 written. With
    `after`, wIsInBattle goes to 1 that many frames on, on a frame that
    draws the POKéMON's DVs."""

    after = 0

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        if v < 110:
            self.memory[0xFFD3], self.memory[0xFFD4] = v, 0
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 110:
            self.drawn.append(v)
            if hasattr(self, "checked"):
                self.checked.append(v)
            self.memory[0xFFD3] = (self.memory[0xFFD3] + 50) % 256
            if self.memory[0xFFD3] == 159:
                self.memory["species"] = self.memory[0xFFD4]
        if v == 110 + self.after and "species" in self.memory:
            if self.after:
                self.drawn.append(v)
            self.memory[0xD056] = 1
        self.e += 1
        stuck = v >= 300 and self.memory.get("species") != 12
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_the_random_bytes_are_written_where_a_wild_battle_began():
    from scripts.repair_labels import Search, repair

    n = 1000
    wall = _MetWall()
    wall.drawn = []
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD4: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and search.met == {110}
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xFFD4, range(16)),),))
    assert lost == n and edits[0]["edit"] == "write FFD4=12 @110"


def test_hrandomsub_is_swept_first_where_a_wild_battle_began():
    # 336,795: hRandomAdd alone was swept first at every draw; at the
    # encounter's it keeps the battle at any value that met one, and the
    # species is hRandomSub's -- swept with hRandomAdd as it went into the
    # draw, not as it was at the snapshot frames before (which meets nothing).
    from scripts.repair_labels import Search, resync

    n = 1000
    wall = _MetWall()
    wall.drawn = []
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    calls = []

    def sweep(rep, state, cap, registers, workers, writes, at, *a, **k):
        calls.append((at, tuple(list(values) if len(values) == 1 else len(values)
                                for _, values in registers)))
        return [(n, (109, 12))] if at == 110 and len(registers[1][1]) == 256 else []

    found = resync(search, masks, lost, n, (((0xFFD3, range(256)), (0xFFD4, range(256))),),
                   sweep=sweep)
    assert calls[0] == (110, ([109], 256))
    assert found is not None and found.what == "write FFD3=109 FFD4=12 @110"


def test_the_wild_battles_draw_is_the_encounter_checks_not_the_draws_after_it():
    # 336,795: wIsInBattle went to 1 the frame after the check, on a frame
    # that draws the wild POKéMON's DVs; that draw was swept, not the check's.
    from scripts.repair_labels import Search, resync

    n = 1000
    wall = _MetWall()
    wall.after = 1
    wall.drawn, wall.checked = [], []
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert search.met == {111} and {110, 111} <= search.draws and search.checks == {110}
    calls = []

    def sweep(rep, state, cap, registers, workers, writes, at, *a, **k):
        calls.append(at)
        return []

    resync(search, masks, lost, n, (((0xFFD3, range(256)), (0xFFD4, range(256))),), sweep=sweep)
    assert calls[0] == 110


class _EarlyChoiceWall(_HiddenWall):
    """111,516 in a battle: the first A from 100 picks the move, and the
    video's player picks it at 330. Picked earlier, the emulator plays the
    battle ahead of the video: off for 10 frames, then off only on each
    hit's flash (10 frames in 60), which the judge forgives -- till the
    enemy faints, ahead, at 650."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        self.e += 1
        if "chosen" not in self.memory and v >= 100 and self.masks[v] & A:
            self.memory["chosen"] = v
        chosen = self.memory.get("chosen")
        if chosen == 330 or (chosen is None and v < 340):
            return v, 1.0, 0
        if chosen is None or v >= 650:
            return v, 1.0, TEXT_LIMIT
        if v < chosen:
            return v, 1.0, 0
        return v, 0.99 if v - chosen < 10 or (v - chosen) % 60 < 10 else 1.0, 0


def test_the_beam_edits_where_a_forgiven_difference_began():
    # 111,516: an A at 111,202 picks DOUBLE KICK 13 frames before the video's
    # player does, and the battle plays ahead, forgiven, till the enemy
    # faints 314 frames on -- the A was 9 frames outside the narrow beam's
    # 300, and the budget ran out before it widened.
    from scripts.repair_labels import Search, onset, repair

    n = 1000
    masks = np.zeros(n, np.int64)
    masks[300:305] = A          # picks the move early
    masks[330:335] = A          # where the video's player picks it
    search = Search(_EarlyChoiceWall(), (0, {0xFFD8: 0, 0xD084: 0}), n)
    lost = search.base(masks, 0)
    assert lost == 650 and onset(search, lost) == 300
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300)
    assert lost == n and edits[0]["edit"] == "drop a 300-305"


class _LateTextWall(_HiddenWall):
    """263,750: off on a frame or so in 60 from 240 on, which the judge
    forgives (the difference began there), and out of sync from 700 unless
    an A from 570 to 580 -- the video's player's on "It's super
    effective!", 125 frames before the loss."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        self.e += 1
        if "pressed" not in self.memory and 570 <= v < 580 and self.masks[v] & A:
            self.memory["pressed"] = v
        if v >= 700 and "pressed" not in self.memory:
            return v, 1.0, TEXT_LIMIT
        return v, 0.99 if 200 <= v < 700 and v % 60 < 10 else 1.0, 0


def test_the_edits_where_a_difference_began_crowd_out_none_of_the_windows():
    # 263,750: the IDM likelier everywhere where the difference began, 460
    # frames back, than on the A the video's player pressed 125 frames
    # before the loss -- whose edit those took the place of.
    from scripts.repair_labels import Search, onset, repair

    n = 1000
    masks = np.zeros(n, np.int64)
    held_p = np.full((n, 8), 0.1, np.float32)
    held_p[200:340] = 0.9
    search = Search(_LateTextWall(), (0, {0xFFD8: 0, 0xD084: 0}), n)
    lost = search.base(masks, 0)
    assert lost == 700 and onset(search, lost) == 240
    _, lost, edits = repair(search, masks, held_p, np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300)
    assert lost == n and edits[0]["edit"].startswith("add a ")


class _TurnWall(_HiddenWall):
    """73,829 in Viridian Forest: on the draw at 250 a trainer turns, by
    hRandomAdd (facing in 0xC1A9); turned left it sees the player, and from
    300 a battle starts where the video's player reads a sign. Not turned
    left, nothing stops the player -- but only an A at the sign, 285 to 295,
    reads it, or from 297 the video's text box is missing: no value of the
    draw alone plays further."""

    def __init__(self):
        super().__init__()
        self.drawn = []

    def load(self, snapshot):
        from collections import defaultdict

        super().load(snapshot)
        self.memory = defaultdict(int, self.memory)

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 250:
            self.drawn.append(v)
            self.memory[0xC1A9] = self.memory[0xFFD3] % 4
        if 285 <= v < 295 and int(self.masks[v]) & A:
            self.memory["read"] = 1
        self.e += 1
        spotted = v >= 250 and self.memory[0xC1A9] == 2
        stuck = (spotted and v >= 300) or (not spotted and v >= 297 and not self.memory["read"])
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_draws_kinds_of_outcome_are_each_given_an_edit():
    from scripts.repair_labels import Search, repair

    n = 1000
    wall = _TurnWall()
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 6, 0xC1A9: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xFFD3, range(16)),),))
    assert lost == n
    assert edits[0]["edit"].startswith("write FFD3=") and " + add a " in edits[0]["edit"]


class _LeadWall(_HiddenWall):
    """219,161 in a trainer battle: the A on "It's super effective!" rolls
    THUNDERSHOCK's paralysis (the number the draw reads, under 26), and
    SHELLDER shakes from 39 frames on, for 30. The video's player pressed it
    at 230: the shake 269 to 299, then the text. The labels' A is at 268,
    where the screen first changes; PyBoy rolls no paralysis there, and
    TACKLE shows from 269. Paralysed at 268, the shake comes 38 frames late.
    The game stirs hRandomAdd every frame (to 200), so a write of it before
    the draw is undone; DRAW is what the next draw reads."""

    def __init__(self):
        super().__init__()
        self.drawn, self.reads = [], []

    def load(self, snapshot):
        super().load(snapshot)
        self.drawing = self.memory.pop("drawing", None)

    def save(self):
        e, memory = super().save()
        return e, {**memory, "drawing": getattr(self, "drawing", None)}

    def step(self):
        from scripts.sync_opening import DRAW

        v = self.e
        self.memory[0xFFD3] = 200
        for address, value in self.writes.get(v, ()):
            if address == DRAW:
                self.drawing = value
            else:
                self.memory[address] = value
        if "rolled" not in self.memory and v >= 200 and int(self.masks[v]) & A:
            read, self.drawing = (self.memory[0xFFD3] if getattr(self, "drawing", None) is None
                                  else self.drawing), None
            self.drawn.append(v)
            self.reads.append((v, read))
            self.memory["rolled"], self.memory[0xCFE8] = v, 0x40 if read < 26 else 0
        self.e += 1
        rolled = self.memory.get("rolled")
        # The shake: 2 pixels right for 2 frames, then left for 2.
        video = "calm" if v < 269 else f"shake {(v - 269) // 2 % 2}" if v < 299 else "text"
        if rolled is None or v <= rolled:
            shows = "calm"
        elif self.memory[0xCFE8]:
            start = rolled + 39
            shows = ("calm" if v < start else f"shake {(v - start) // 2 % 2}" if v < start + 30
                     else "text")
        else:
            shows = "tackle"
        return v, 1.0 if shows == video else 0.9, 0


def test_a_press_that_made_a_draw_moves_with_what_the_draw_read():
    # 219,161: no number the A's draw reads plays further, the kind that
    # paralyses shaking 38 frames late, and no edit alone does: the A moved
    # to where the video's player pressed it rolls a number it does not
    # paralyse with. Moved, with the paralysing number kept on its draw, it
    # plays on.
    from scripts.repair_labels import Search, repair

    n = 1000
    wall = _LeadWall()
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 200, 0xCFE8: 0}), n)
    masks = np.zeros(n, np.int64)
    masks[268:273] = A
    lost = search.base(masks, 0)
    assert lost == 269 and 268 in search.draws
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xFFD3, range(256)),),))
    assert lost == n
    assert edits[0]["edit"].startswith("lead a 268-273->230 + draw ")


def test_a_draws_kinds_go_to_the_edits_before_the_leads_behind_it_are_swept():
    # 167,637 in Mt. Moon: on the encounter check's draw PyBoy's player
    # meets a wild POKéMON the video's never does; out of the battle the
    # labels turn him down a step early, so no value plays further alone,
    # and the sweeps at leads 80 to 320 took the budget before the kind
    # without the battle was given the LEFT held a step longer.
    from scripts.repair_labels import Search, resync

    n = 1000
    search = Search(_TurnWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 6, 0xFFD4: 0, 0xC1A9: 0,
                                      0xB0: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    swept, handed = [], []

    def complete(partials, until=None):
        handed.extend(p.what for p in partials)
        return next((p for p in partials if p.what.startswith("write FFD3=")), None)

    found = resync(search, masks, lost, n,
                   (((0xFFD3, range(256)), (0xFFD4, range(256))), ((0xB0, range(2000)),)),
                   sweep=lambda *a, **k: swept.append(a[6]) or [], complete=complete)
    assert found is not None and found.what.endswith("@250")
    assert swept and min(swept) >= 250


def test_a_draws_kinds_that_play_no_further_leave_the_sweeps_half_the_budget():
    from scripts.repair_labels import Search, resync

    n = 1000
    now = [0.0]
    search = Search(_TurnWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 6, 0xFFD4: 0, 0xC1A9: 0,
                                      0xB0: 0}), n, clock=lambda: now[0])
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    search.deadline = 1000.0
    swept, untils = [], []

    def complete(partials, until=None):
        untils.append(until)
        now[0] = until if until is not None else now[0]    # its beams find nothing

    assert resync(search, masks, lost, n,
                  (((0xFFD3, range(256)), (0xFFD4, range(256))), ((0xB0, range(2000)),)),
                  sweep=lambda *a, **k: swept.append(a[6]) or [], complete=complete) is None
    assert untils[0] == 500.0
    assert min(swept) < 250                  # the leads behind the draw were still swept


class _PastWall(_TurnWall):
    """... and a byte (0xB1) that, written, puts the loss 2 frames on: a
    write that plays a little past it, and no further with any edit."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v, out = self.e, super().step()
        if out[2] and v < 302 and any(a == 0xB1 for f, w in self.writes.items() if f <= v
                                      for a, _ in w):
            return v, 1.0, 0
        return out


def test_writes_that_play_a_little_past_the_loss_leave_the_sweeps_half_the_budget():
    # 219,349: THUNDERSHOCK's turn over, "Enemy SHELLDER used WITHDRAW!" --
    # PyBoy's picked TACKLE on the draw as the turn began, 536 frames back.
    # Writes that put the loss 2 to 14 frames on were each given the beams,
    # each half of what was left, and the sweep of that draw never ran.
    from scripts.repair_labels import Search, resync

    n = 1000
    now = [0.0]
    search = Search(_PastWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 6, 0xFFD4: 0, 0xC1A9: 0,
                                      0xB0: 0, 0xB1: 0}), n, clock=lambda: now[0])
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    search.deadline = 1000.0
    swept, untils = [], []

    def complete(partials, until=None):
        untils.append(until)
        now[0] = search.deadline if until is None else until    # its beams find nothing

    resync(search, masks, lost, n,
           (((0xB1, range(2)),), ((0xFFD3, range(256)), (0xFFD4, range(256))),
            ((0xB0, range(2000)),)),
           sweep=lambda *a, **k: swept.append(a[6]) or [], complete=complete)
    assert untils[0] == 500.0
    assert swept                             # the sweeps had their half


class _ThreeDraws(_HiddenWall):
    """Draws at 150, 280 and 290; out of sync from 300 whatever is played."""

    def __init__(self):
        super().__init__()
        self.drawn = []

    def step(self):
        if self.e in (150, 280, 290):
            self.drawn.append(self.e)
        return super().step()


def test_hrandomadd_alone_is_swept_at_every_draw_before_the_rest():
    # 219,349: the trainer's move was drawn as the turn began, the draw
    # furthest back; each draw nearer the loss had both random bytes swept,
    # and its kinds, and the budget ran out on the one before it.
    import itertools

    from scripts.repair_labels import MARGIN, RANDOM_BYTES, Search, resync

    n = 1000
    now = [0.0]
    search = Search(_ThreeDraws(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0}), n,
                    clock=lambda: now[0])
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and {150, 280, 290} <= search.draws
    search.deadline = 500.0

    def sweep(rep, blob, cap, registers, workers, writes, at, *rest, **kw):
        now[0] += 100
        combos = itertools.product(*[list(values) for _, values in registers])
        return [(lost + MARGIN if at == 150 and c[0] == 7 else lost, c) for c in combos]

    found = resync(search, masks, lost, n, (tuple((a, range(256)) for a in RANDOM_BYTES),),
                   sweep=sweep)
    assert found is not None and found.what == "write FFD3=7 FFD4=0 @150"


def test_the_shown_tier_writes_the_members_a_party_menu_lists():
    # 81,221 in Viridian Forest: the video's party menu lists PIDGEY :L6
    # 21/21, the emulator's :L8 26/26 -- the one caught in the forest.
    from pathlib import Path

    from poke.party import species_by_name
    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    listed = [{"name": "NIDORAN♀", "level": 2, "hp": 14, "max_hp": 14, "status": None},
              {"name": "PIKACHU", "level": 10, "hp": 23, "max_hp": 28, "status": None},
              {"name": "PIDGEY", "level": 6, "hp": 21, "max_hp": 21, "status": "PAR"}]
    video = [None] * 50 + ["menu"] * 50
    shown = Shown(video, lambda f: None, rom, symbols, party=lambda f: listed if f == "menu" else None)
    species = species_by_name(rom, symbols)
    mon, nicks, size = symbols["wPartyMon1"][1], symbols["wPartyMonNicks"][1], 44
    memory = np.zeros(0x10000, np.uint8)
    memory[symbols["wPartyCount"][1]] = 3
    codes = {"N": 0x8D, "I": 0x88, "D": 0x83, "O": 0x8E, "R": 0x91, "A": 0x80, "♀": 0xF5, "P": 0x8F,
             "K": 0x8A, "C": 0x82, "H": 0x87, "U": 0x94, "G": 0x86, "E": 0x84, "Y": 0x98}
    for k, (name, level, hp) in enumerate((("NIDORAN♀", 2, 14), ("PIKACHU", 10, 23), ("PIDGEY", 8, 26))):
        at = mon + size * k
        memory[at] = species["NIDORAN♀" if k == 0 else name]
        memory[at + 1:at + 3] = (0, hp)
        memory[at + 3] = memory[at + 33] = level
        memory[at + 34:at + 36] = (0, {0: 14, 1: 28, 2: 26}[k])
        memory[nicks + 11 * k:nicks + 11 * k + len(name) + 1] = [codes[c] for c in name] + [0x50]
    shown.look(60)
    writes = dict((a, v) for a, (v,) in shown(memory))
    pidgey = mon + 2 * size
    assert writes[pidgey + 33] == 6 and writes[pidgey + 35] == 21
    assert mon + 33 not in writes and mon + size + 33 not in writes   # the others agree


def _party_memory(rom, symbols, members, in_battle=2, first_out=0, out=0):
    # A party of (name, level, hp, max_hp), in that order; `out` the member a
    # battle has out.
    from poke.party import MON_BYTES, NAME_BYTES, _encode, species_by_name

    ids = species_by_name(rom, symbols)
    species, mon = symbols["wPartySpecies"][1], symbols["wPartyMon1"][1]
    nicks = symbols["wPartyMonNicks"][1]
    memory = np.zeros(0x10000, np.uint8)
    memory[symbols["wPartyCount"][1]] = len(members)
    memory[species:species + len(members) + 1] = [ids[m[0]] for m in members] + [0xFF]
    for k, (name, level, hp, max_hp) in enumerate(members):
        at = mon + MON_BYTES * k
        memory[at] = ids[name]
        memory[at + 1:at + 3] = (0, hp)
        memory[at + 3] = memory[at + 33] = level
        memory[at + 34:at + 36] = (0, max_hp)
        memory[nicks + NAME_BYTES * k:nicks + NAME_BYTES * (k + 1)] = list(_encode(name))
    memory[symbols["wIsInBattle"][1]] = in_battle
    memory[symbols["wFirstMonsNotOutYet"][1]] = first_out
    memory[symbols["wPlayerMonNumber"][1]] = out
    return memory, ids


def _menu_lists(rom, symbols, listed, hud=None):
    from scripts.repair_labels import Shown

    menu = [{"name": n, "level": lv, "hp": hp, "max_hp": mx, "status": None} for n, lv, hp, mx in listed]
    shown = Shown([None] * 50 + ["menu"] * 50, lambda f: hud if f else None, rom, symbols,
                  party=lambda f: menu if f == "menu" else None)
    shown.look(60)
    return shown


def test_the_shown_tier_puts_the_members_in_the_order_a_party_menu_lists():
    # 128,784, the BUG CATCHER's second POKéMON: "Bring out which POKéMON?"
    # lists PIKACHU :L15, PIDGEY :L15 39/39, NIDORAN♀ :L15 46/46 -- the video
    # cut grinding and switched them. The emulator's has NIDORAN♀ :L14 43/43
    # second, PIDGEY :L12 33/33 third: the tier switches them to the menu's
    # order, as the menu's SWITCH does, and brings each to its level.
    from pathlib import Path

    from poke.party import MON_BYTES
    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _party_memory(rom, symbols, [("PIKACHU", 15, 35, 38), ("NIDORAN♀", 14, 43, 43),
                                               ("PIDGEY", 12, 33, 33)])
    shown = _menu_lists(rom, symbols, [("PIKACHU", 15, 35, 38), ("PIDGEY", 15, 39, 39),
                                       ("NIDORAN♀", 15, 46, 46)])
    for a, (v,) in shown(memory):
        memory[a] = v
    species, mon = symbols["wPartySpecies"][1], symbols["wPartyMon1"][1]
    assert memory[species:species + 3].tolist() == [ids["PIKACHU"], ids["PIDGEY"], ids["NIDORAN♀"]]
    assert [int(memory[mon + MON_BYTES * k + 33]) for k in range(3)] == [15, 15, 15]
    assert int(memory[mon + MON_BYTES + 35]) == 39 and int(memory[mon + 2 * MON_BYTES + 35]) == 46
    assert memory[symbols["wPartyMonNicks"][1] + 11] == 0x8F            # P of PIDGEY
    assert shown(memory) == ()                                          # the emulator agrees now


def test_the_shown_tier_orders_and_levels_the_members_a_tm_menu_lists():
    # 414,683: after a cut of grinding, a TM's menu lists NIDORINA :L25
    # first, PIKACHU :L23 -- no HP, ABLE or NOT ABLE in its place. The
    # emulator's has PIKACHU :L22 first, NIDORINA :L19. The tier switches
    # them to the menu's order and brings each to its level, the HP left to
    # the game's level-up.
    from pathlib import Path

    from poke.party import MON_BYTES, _stat
    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _party_memory(rom, symbols, [("PIKACHU", 22, 45, 45), ("NIDORINA", 19, 40, 60)],
                                in_battle=0)
    menu = [{"name": "NIDORINA", "level": 25, "hp": None, "max_hp": None, "status": None},
            {"name": "PIKACHU", "level": 23, "hp": None, "max_hp": None, "status": None}]
    shown = Shown([None] * 50 + ["menu"] * 50, lambda f: None, rom, symbols,
                  party=lambda f: menu if f == "menu" else None)
    shown.look(60)
    for a, (v,) in shown(memory):
        memory[a] = v
    species, mon = symbols["wPartySpecies"][1], symbols["wPartyMon1"][1]
    assert memory[species:species + 2].tolist() == [ids["NIDORINA"], ids["PIKACHU"]]
    assert [int(memory[mon + MON_BYTES * k + 33]) for k in range(2)] == [25, 23]
    nidorina = _stat(70, 0, 0, 25, hp=True)
    assert int(memory[mon + 35]) == nidorina and int(memory[mon + 2]) == 40 + nidorina - 60
    assert shown(memory) == ()                                          # the emulator agrees now


def test_the_shown_tier_evolves_the_members_a_party_menu_lists_evolved():
    # 462,994 on Route 2: after a cut of grinding the party menu lists
    # IVYSAUR, WARTORTLE :L25, CHARMELEON :L25, NIDOQUEEN, PIKACHU :L25,
    # PIDGEOTTO :L25. The emulator's has SQUIRTLE :L10 sixth -- it evolved
    # in the cut -- and the others in another order. The tier evolves it,
    # as the game does (species, types, the name it had from its species,
    # the POKéDEX), then orders and levels them all.
    from pathlib import Path

    from poke.party import MON_BYTES, _base, _decode
    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _party_memory(rom, symbols, [
        ("IVYSAUR", 23, 60, 65), ("PIDGEOTTO", 19, 56, 56), ("PIKACHU", 23, 54, 54),
        ("NIDOQUEEN", 26, 92, 92), ("CHARMELEON", 19, 52, 52), ("SQUIRTLE", 10, 29, 29)],
        in_battle=0)
    order = [("IVYSAUR", 23, 60, 65), ("WARTORTLE", 25, 72, 72), ("CHARMELEON", 25, 67, 67),
             ("NIDOQUEEN", 26, 92, 92), ("PIKACHU", 25, 58, 58), ("PIDGEOTTO", 25, 72, 72)]
    shown = _menu_lists(rom, symbols, order)
    for a, (v,) in shown(memory):
        memory[a] = v
    species, mon = symbols["wPartySpecies"][1], symbols["wPartyMon1"][1]
    nicks = symbols["wPartyMonNicks"][1]
    assert memory[species:species + 6].tolist() == [ids[n] for n, *_ in order]
    wartortle = mon + MON_BYTES
    base = _base(rom, symbols, ids["WARTORTLE"])
    assert int(memory[wartortle]) == ids["WARTORTLE"]
    assert (int(memory[wartortle + 5]), int(memory[wartortle + 6])) == (base[6], base[7])
    assert _decode(bytes(memory[nicks + 11:nicks + 22])) == "WARTORTLE"
    dex = base[0] - 1
    assert memory[symbols["wPokedexOwned"][1] + dex // 8] >> (dex % 8) & 1
    assert [int(memory[mon + MON_BYTES * k + 33]) for k in range(6)] == [23, 25, 25, 26, 25, 25]
    assert shown(memory) == ()                                          # the emulator agrees now


def test_the_shown_tier_leaves_a_nicknamed_member_unevolved():
    # A member with a nickname of its own keeps it when it evolves, so a
    # menu's species name is not that member: nothing is evolved for it.
    from pathlib import Path

    from poke.party import _encode
    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _party_memory(rom, symbols, [("PIKACHU", 23, 54, 54), ("SQUIRTLE", 10, 29, 29)],
                                in_battle=0)
    nick = symbols["wPartyMonNicks"][1] + 11
    memory[nick:nick + 11] = list(_encode("SHELLY"))
    shown = _menu_lists(rom, symbols, [("PIKACHU", 23, 54, 54), ("WARTORTLE", 25, 72, 72)])
    assert symbols["wPartyMon1"][1] + 44 not in dict((a, v) for a, (v,) in shown(memory))


def test_the_shown_tier_evolves_a_member_two_stages_in_a_cut():
    from pathlib import Path

    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _party_memory(rom, symbols, [("PIKACHU", 23, 54, 54), ("SQUIRTLE", 10, 29, 29)],
                                in_battle=0)
    shown = _menu_lists(rom, symbols, [("PIKACHU", 23, 54, 54), ("BLASTOISE", 36, 99, 99)])
    for a, (v,) in shown(memory):
        memory[a] = v
    assert int(memory[symbols["wPartyMon1"][1] + 44]) == ids["BLASTOISE"]
    assert shown(memory) == ()


def test_the_shown_tier_opens_the_party_menu_where_its_cursor_shows():
    # 414,683: the TM's menu opens on IVYSAUR, first after the cut's
    # switches; the emulator's opens on the fifth member, where its saved
    # cursor still is. The menu opens on the saved one.
    from pathlib import Path

    from poke.symbols import load
    from scripts.repair_labels import Shown

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _party_memory(rom, symbols, [("PIKACHU", 22, 45, 45)], in_battle=0)
    saved = symbols["wPartyAndBillsPCSavedMenuItem"][1]
    memory[saved] = 4
    shown = Shown([None] * 50 + ["menu"] * 50, lambda f: None, rom, symbols,
                  cursor=lambda f: 0 if f == "menu" else None)
    shown.look(60)
    assert dict((a, v) for a, (v,) in shown(memory)) == {saved: 0}
    memory[saved] = 0
    assert shown(memory) == ()                                          # the emulator agrees now


def test_the_shown_tier_moves_no_member_a_battle_has_out():
    # The member out in a battle stays where the battle has it: a menu
    # listing it elsewhere is not the order the tier writes.
    from pathlib import Path

    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _party_memory(rom, symbols, [("NIDORAN♀", 14, 43, 43), ("PIKACHU", 15, 35, 38)])
    writes = dict((a, v) for a, (v,) in _menu_lists(
        rom, symbols, [("PIKACHU", 15, 35, 38), ("NIDORAN♀", 14, 43, 43)])(memory))
    assert symbols["wPartySpecies"][1] not in writes and symbols["wPartyMon1"][1] not in writes


def test_the_shown_tier_orders_the_menus_members_after_switching_the_boxs_first():
    # Out of a battle, a box's member switched first and a menu's order
    # after it: the order the menu lists, each member whole.
    from pathlib import Path

    from poke.party import MON_BYTES, NAME_BYTES
    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    party = [("NIDORAN♀", 14, 43, 43), ("PIKACHU", 15, 38, 38), ("PIDGEY", 12, 33, 33)]
    memory, ids = _party_memory(rom, symbols, party, in_battle=0)
    before = memory.copy()
    shown = _menu_lists(rom, symbols, [party[1], party[2], party[0]],
                        hud={"name": "PIKACHU", "level": 15, "hp": 38, "max_hp": 38})
    for a, (v,) in shown(memory):
        memory[a] = v
    species = symbols["wPartySpecies"][1]
    assert memory[species:species + 3].tolist() == [ids["PIKACHU"], ids["PIDGEY"], ids["NIDORAN♀"]]
    for name, size in (("wPartyMon1", MON_BYTES), ("wPartyMonNicks", NAME_BYTES)):
        start = symbols[name][1]
        block = lambda m, k: m[start + size * k:start + size * (k + 1)].tolist()   # noqa: E731
        assert [block(memory, k) for k in range(3)] == [block(before, j) for j in (1, 2, 0)]


def test_the_shown_tier_deposits_the_members_a_party_menu_leaves_out():
    # 243,507, the trainer's second POKeMON: "Bring out which POKeMON?" lists
    # PIKACHU :L20, PIDGEY :L17, NIDORINA :L16 and BULBASAUR :L15 40/40 --
    # the video put MAGIKARP and PARAS in the PC and grew BULBASAUR in a cut.
    # The emulator's six: the tier keeps the menu's four in its order, puts
    # the others in the box, and brings BULBASAUR to its level.
    from pathlib import Path

    from poke.party import MON_BYTES
    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _party_memory(rom, symbols, [
        ("PIKACHU", 20, 42, 48), ("PIDGEY", 17, 43, 43), ("NIDORINA", 16, 53, 53),
        ("MAGIKARP", 5, 17, 17), ("PARAS", 11, 31, 31), ("BULBASAUR", 10, 30, 30)])
    memory[symbols["wBoxSpecies"][1]] = 0xFF
    shown = _menu_lists(rom, symbols, [("PIKACHU", 20, 42, 48), ("PIDGEY", 17, 43, 43),
                                       ("NIDORINA", 16, 53, 53), ("BULBASAUR", 15, 40, 40)])
    for a, (v,) in shown(memory):
        memory[a] = v
    species, mon = symbols["wPartySpecies"][1], symbols["wPartyMon1"][1]
    assert memory[symbols["wPartyCount"][1]] == 4
    assert memory[species:species + 5].tolist() == [ids[n] for n in ("PIKACHU", "PIDGEY", "NIDORINA",
                                                                      "BULBASAUR")] + [0xFF]
    assert int(memory[mon + 3 * MON_BYTES + 33]) == 15 and int(memory[mon + 3 * MON_BYTES + 35]) == 40
    box = symbols["wBoxSpecies"][1]
    assert memory[symbols["wBoxCount"][1]] == 2 and memory[box + 2] == 0xFF
    assert sorted(memory[box:box + 2].tolist()) == sorted([ids["MAGIKARP"], ids["PARAS"]])
    assert shown(memory) == ()                                          # the emulator agrees now


def test_the_shown_tier_swaps_a_member_for_the_box_one_a_party_menu_lists():
    # 1,319,080, the rival on Route 22: "Bring out which POKeMON?" lists
    # VENUSAUR, NIDOQUEEN, PIKACHU and ARTICUNO where the emulator's party
    # has PIDGEOT and its box ARTICUNO -- the video swapped them at a PC in
    # a cut. PIDGEOT goes to the box, ARTICUNO comes to the party, and the
    # menu's order follows; VENUSAUR, out in the battle, stays first.
    from pathlib import Path

    from poke.party import BOX_MON_BYTES, MON_BYTES, NAME_BYTES, _encode
    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _party_memory(rom, symbols, [
        ("VENUSAUR", 40, 126, 126), ("PIKACHU", 41, 94, 94), ("PIDGEOT", 38, 122, 122),
        ("NIDOQUEEN", 41, 142, 142)])
    box, box_mon = symbols["wBoxSpecies"][1], symbols["wBoxMon1"][1]
    memory[symbols["wBoxCount"][1]] = 2
    memory[box:box + 3] = (ids["ONIX"], ids["ARTICUNO"], 0xFF)
    for k, name in enumerate(("ONIX", "ARTICUNO")):
        at = box_mon + BOX_MON_BYTES * k
        memory[at], memory[at + 1:at + 5] = ids[name], (0, 150, 50, 0x40)    # caught paralysed
        at = symbols["wBoxMonNicks"][1] + NAME_BYTES * k
        memory[at:at + NAME_BYTES] = list(_encode(name))
    shown = _menu_lists(rom, symbols, [("VENUSAUR", 40, 126, 126), ("NIDOQUEEN", 41, 142, 142),
                                       ("PIKACHU", 41, 94, 94), ("ARTICUNO", 50, 150, 150)])
    for a, (v,) in shown(memory):
        memory[a] = v
    species = symbols["wPartySpecies"][1]
    assert memory[symbols["wPartyCount"][1]] == 4
    assert memory[species:species + 5].tolist() == [ids[n] for n in ("VENUSAUR", "NIDOQUEEN", "PIKACHU",
                                                                      "ARTICUNO")] + [0xFF]
    assert memory[symbols["wBoxCount"][1]] == 2
    assert memory[box:box + 3].tolist() == [ids["ONIX"], ids["PIDGEOT"], 0xFF]
    assert memory[symbols["wPartyMon1"][1] + 3 * MON_BYTES + 4] == 0     # healed since: no PAR
    assert shown(memory) == ()                                          # the emulator agrees now


def test_the_shown_tier_gives_each_member_the_status_a_party_menu_lists():
    # A menu with HP lists each member's status: PAR where the emulator's
    # has none, none where it has PSN; the member a battle has out keeps
    # the battle's.
    from pathlib import Path

    from poke.party import MON_BYTES
    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    party = [("PIKACHU", 20, 42, 48), ("PIDGEY", 17, 43, 43), ("PARAS", 11, 31, 31)]
    memory, ids = _party_memory(rom, symbols, party)
    mon = symbols["wPartyMon1"][1]
    memory[mon + 4], memory[mon + 2 * MON_BYTES + 4] = 0x10, 0x08       # out BRN; PARAS PSN
    shown = _menu_lists(rom, symbols, party)
    shown.menus[0][1]["status"] = "PAR"
    for a, (v,) in shown(memory):
        memory[a] = v
    assert [int(memory[mon + MON_BYTES * k + 4]) for k in range(3)] == [0x10, 0x40, 0]


def test_the_shown_tier_deposits_no_member_a_battle_has_out():
    # A menu that leaves out the member a battle has out is no deposit.
    from pathlib import Path

    from poke.symbols import load

    rom_path = Path("pokeyellow.gbc")
    if not rom_path.exists():
        pytest.skip("needs the ROM")
    rom, symbols = rom_path.read_bytes(), load()
    memory, ids = _party_memory(rom, symbols, [("PIKACHU", 20, 42, 48), ("PIDGEY", 17, 43, 43),
                                               ("PARAS", 11, 31, 31)], out=2)
    writes = dict((a, v) for a, (v,) in _menu_lists(
        rom, symbols, [("PIKACHU", 20, 42, 48), ("PIDGEY", 17, 43, 43)])(memory))
    assert symbols["wPartyCount"][1] not in writes and symbols["wBoxCount"][1] not in writes


def test_a_sweep_worker_judges_hp_bars_from_the_same_video_frame(monkeypatch):
    # 137,691: a worker counts video frames from its window's first, and the
    # HP bars judged from HP_BARS_FROM -- absolute -- were never judged
    # there. Random bytes that leave a bar wrong played 600 frames on in
    # the sweep, none in the search, and the same write won six times.
    import scripts.rng_sync as rs
    from scripts.sync_opening import HP_BARS_FROM

    monkeypatch.setattr(rs, "PyBoy", lambda *args, **kw: object())
    _, replayer = rs._worker(np.zeros((4, 3), np.uint8), np.zeros((10, 144, 160), np.uint8),
                             np.zeros(10, np.int64), (0, 5, 0, 0, 0), 2, 3, first=137_000)
    assert replayer.bars_from == HP_BARS_FROM - 137_000


def test_a_sweep_worker_judges_boulders_from_the_same_video_frame(monkeypatch):
    # As the HP bars (137,691): a worker counts video frames from its
    # window's first.
    import scripts.rng_sync as rs
    from scripts.sync_opening import BOULDERS_FROM

    monkeypatch.setattr(rs, "PyBoy", lambda *args, **kw: object())
    _, replayer = rs._worker(np.zeros((4, 3), np.uint8), np.zeros((10, 144, 160), np.uint8),
                             np.zeros(10, np.int64), (0, 5, 0, 0, 0), 2, 3, first=1_338_000)
    assert replayer.boulders_from == BOULDERS_FROM - 1_338_000


def test_a_winner_that_gains_nothing_when_replayed_is_not_taken_again(capsys):
    # 137,691: the sweep's reach for FFD3=27 FFD4=193 was not the search's,
    # and the same write was taken six times over, sync 137,691 -> 137,691.
    from scripts.repair_labels import RANDOM, Search, repair

    n, sizes = 1000, []
    search = Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0, 0xFFD3: 0, 0xFFD4: 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    sweep = _register_sweep(lambda c: lost + 600 if c == (5, 5) else lost, sizes)
    _, lost, _ = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                        max_edits=5, max_backtracks=1, max_window=300, tiers=(RANDOM,),
                        sweep=sweep)
    assert lost == 300
    taken = [line for line in capsys.readouterr().out.splitlines()
             if line.startswith("write FFD3=5 FFD4=5") and " sync " in line]
    assert len(taken) == 1, taken


class _RandomizedDamageWall(_HiddenWall):
    """137,691: PIDGEY's GUST on KAKUNA. The damage is worked out at 100,
    then scaled by a draw at 101 that leaves it as it was (15 -> 15), and
    taken off the HP at 120: a write at 101 is scaled over."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 100:
            self.memory[0xD0D7] = self.memory["raw"] = 6
        if v == 101:
            self.drawn.append(v)
            self.memory[0xD0D7] = self.memory["raw"]
        if v == 120:
            self.memory["hp"] = 10 - self.memory[0xD0D7]
        self.e += 1
        stuck = v >= 300 and self.memory.get("hp") != 2
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_the_damage_is_written_after_the_draw_that_scales_it():
    from scripts.repair_labels import Search, repair

    n = 1000
    wall = _RandomizedDamageWall()
    wall.drawn = []
    search = Search(wall, (0, {0xFFD8: 0, 0xD084: 0, 0xD0D7: 0, "raw": 0}), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300 and 101 in search.draws
    _, lost, edits = repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                            max_edits=5, max_backtracks=1, max_window=300,
                            tiers=(((0xD0D7, range(256)),),))
    assert lost == n and edits[0]["edit"] == "write D0D7=8 @102"


def _stale_cursor_search(n, up_from=285, up_to=300, run=range(301, 311), loss=700):
    """429,431: a move menu opens on MEGA PUNCH (the slot picked last turn);
    the video's player presses UP (`up_from`..`up_to`) to EMBER, then A at
    310. The labels miss the UP: the emulator's cursor stays on MEGA PUNCH,
    and each of the frames `run` passes only on the text check's slack (its
    tiles match the video's from before the UP). The A picks MEGA PUNCH,
    which shows only at `loss`, past a turn of frames near the video."""
    from scripts.repair_labels import RUN, Search

    up = BUTTONS.index("up")

    class Stale(Search):
        def play(self, snapshot, masks, stop_at, record=False, cost_from=None, **_):
            presses = sorted((s, k) for k in range(8) for s, _ in runs(masks, k))
            moved = any(k == up and up_from <= s <= up_to for s, k in presses)
            reach = stop_at if moved else loss
            for s, k in presses:
                if k == up and up_from <= s <= up_to:
                    continue
                if not (k == BUTTONS.index("a") and s == 310):
                    reach = min(reach, s + RUN)   # any other press loses sync
            reach = min(reach, stop_at)
            slacked = [] if moved else [v for v in run if v < reach]
            if record:
                self.base_cost.update({v: 0.0 for v in range(reach)})
                self.slacked.update(slacked)
            counted = [v for v in slacked if cost_from is None or v >= cost_from]
            self.last_cost = self.last_before = 0.0
            self.last_off, self.last_slack = 0, len(counted)
            return reach

    return Stale(_FakeReplayer(), None, n)


def test_a_cursor_the_text_slack_forgave_before_a_press_is_mended():
    # 429,431: the UP the labels missed, 380 frames before the loss and
    # beyond the beam's window; no frame was out of sync, the slack forgave
    # the stale cursor on every one, up to the A that picked from it.
    from scripts.repair_labels import repair

    n = 1200
    search = _stale_cursor_search(n)
    decoded = np.zeros(n, np.int64)
    decoded[310:310 + TAP_FRAMES] = A
    masks, lost, _ = repair(search, decoded, _held(n), np.zeros((n, 8), np.float32),
                            search.base(decoded, 0), n, max_edits=10, max_backtracks=1,
                            depth=1)
    assert lost == n
    assert runs(masks, BUTTONS.index("up"))[0][0] in range(285, 301)
    assert (masks[310:310 + TAP_FRAMES] == A).all()


def test_a_slack_run_no_press_ends_is_left_alone():
    # Text printed a few frames late passes on the slack all the time; only
    # a run a press ends (the press acted on what the emulator showed) is
    # a mend's.
    from scripts.repair_labels import mended

    n = 1200
    search = _stale_cursor_search(n, run=range(201, 211))
    decoded = np.zeros(n, np.int64)
    decoded[310:310 + TAP_FRAMES] = A
    search.base(decoded, 0)
    assert mended(search, decoded, 700, n) is None


def test_a_mended_cursor_drops_the_press_that_cancelled_its_pick():
    # 875,553: "Bring out which POKéMON?" -- the video's player tapped DOWN
    # to WARTORTLE and pressed A; the labels missed the DOWN and read A and
    # B at once, the B cancelling the pick of IVYSAUR (already out). The
    # DOWN alone plays no further, the B dropped alone loses sooner (the A
    # picks IVYSAUR), both play on.
    from scripts.repair_labels import MARGIN, RUN, Search, mended

    up, b = BUTTONS.index("up"), BUTTONS.index("b")

    class Cancelled(Search):
        def play(self, snapshot, masks, stop_at, record=False, cost_from=None, **_):
            presses = sorted((s, k) for k in range(8) for s, _ in runs(masks, k))
            moved = any(k == up and 285 <= s <= 300 for s, k in presses)
            cancel = any(k == b and s == 310 for s, k in presses)
            reach = stop_at if moved and not cancel else 700 if cancel else 330
            for s, k in presses:
                if not ((k == up and 285 <= s <= 300) or (k in (b, BUTTONS.index("a")) and s == 310)):
                    reach = min(reach, s + RUN)
            reach = min(reach, stop_at)
            slacked = [] if moved else [v for v in range(301, 311) if v < reach]
            if record:
                self.base_cost.update({v: 0.0 for v in range(reach)})
                self.slacked.update(slacked)
            counted = [v for v in slacked if cost_from is None or v >= cost_from]
            self.last_cost = self.last_before = 0.0
            self.last_off, self.last_slack = 0, len(counted)
            return reach

    n = 1200
    search = Cancelled(_FakeReplayer(), None, n)
    decoded = np.zeros(n, np.int64)
    decoded[310:310 + TAP_FRAMES] = A | 1 << b
    lost = search.base(decoded, 0)
    assert lost == 700
    found = mended(search, decoded, lost, n)
    assert found is not None and found.reach >= lost + MARGIN
    assert found.what.startswith("add up ") and found.what.endswith(" + drop b 310-315")
    assert (found.masks[310:310 + TAP_FRAMES] == A).all()


def _battle_memory(party_speed=50, battle_speed=50, enemy_speed=52, badges=3, mod=7, status=0):
    from collections import defaultdict

    m = defaultdict(int)
    m[0xD056] = 2                      # wIsInBattle: a trainer's
    m[0xCC2F] = 0                      # wPlayerMonNumber
    m[0xD355] = badges                 # wObtainedBadges
    m[0xD017] = status                 # wBattleMonStatus
    m[0xCD1C] = mod                    # wPlayerMonSpeedMod
    m[0xD193], m[0xD029], m[0xCFFA] = party_speed, battle_speed, enemy_speed
    return m


def test_the_player_mons_speed_is_a_tier_of_each_turn_order():
    # 433,342: a level read from a TM's menu (414,643) left NIDORINA's
    # stats worked out from the emulator's stat exp, short of the video's
    # six levels of battles; NIDOQUEEN's SPEED 50 to VOLTORB's 52 lets the
    # enemy move first, where the video's moves first. Only the order shows.
    from scripts.repair_labels import PLAYER_SPEED, parse_tiers

    assert parse_tiers("speed") == (PLAYER_SPEED,)
    (addresses, values), = PLAYER_SPEED(_battle_memory())
    # The party's copy and the battle's, one register.
    assert addresses == (0xD192, 0xD193, 0xD028, 0xD029)
    # The emulator's (after), then level (the game draws), then before.
    assert values == ((0, 50, 0, 50), (0, 52, 0, 52), (0, 53, 0, 53))
    assert PLAYER_SPEED({0xD056: 0}) == ()


def test_the_player_speed_tier_keeps_the_soulbadge_boost_and_skips_a_changed_speed():
    from scripts.repair_labels import PLAYER_SPEED

    # The SOULBADGE (bit 4) boosts the battle's SPEED by an eighth:
    # 47 shows as 52, level with the enemy; 48 as 54.
    (_, values), = PLAYER_SPEED(_battle_memory(party_speed=44, battle_speed=49, badges=0x1F))
    assert values == ((0, 44, 0, 49), (0, 47, 0, 52), (0, 48, 0, 54))
    # A speed a move raised or lowered, or paralysis quartered, is left alone.
    assert PLAYER_SPEED(_battle_memory(mod=6)) == ()
    assert PLAYER_SPEED(_battle_memory(status=0x40)) == ()


def test_a_sweeps_joint_register_is_written_to_each_of_its_addresses():
    # 433,342: PLAYER_STATS's registers (the party's copy and the battle's)
    # went to the workers' sweep, which wrote each as one address.
    from scripts.rng_sync import _pairs, _plain

    addresses = ((0xD192, 0xD193, 0xD028, 0xD029), 0xFFD3)
    combo = ((0, 53, 0, 53), 7)
    assert _pairs(addresses, combo) == ((0xD192, 0), (0xD193, 53), (0xD028, 0), (0xD029, 53),
                                        (0xFFD3, 7))
    assert _plain(combo) == ((0, 53, 0, 53), 7)


class _SlowerWall(_HiddenWall):
    """433,342 against a gym trainer's VOLTORB: the labels back out of the
    move menu, and play on to 500, the menu's frames 300 to 309 off
    (forgiven). An A from 280 to 290 picks DOUBLE KICK, the box in sync --
    and who moves first is the speeds' as the turn starts (310): out of
    sync from 320 unless the player's battle speed is over the enemy's 52
    (the emulator's NIDOQUEEN has 50, short of the video's stat exp)."""

    def __init__(self):
        super().__init__()
        self.memory.update({0xFFD3: 0, 0xFFD4: 0, 0xD056: 2, 0xCD1C: 7, 0xD017: 0,
                            0xCC2F: 0, 0xD355: 3, 0xD192: 0, 0xD193: 50, 0xD028: 0,
                            0xD029: 50, 0xCFF9: 0, 0xCFFA: 52})

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if 280 <= v < 290 and int(self.masks[v]) & A:
            self.memory["picked"] = 1
        if v == 310:
            self.memory["first"] = int(self.memory[0xD029] > self.memory[0xCFFA])
        self.e += 1
        if self.memory.get("picked"):
            stuck = v >= 320 and not self.memory.get("first")
        else:
            stuck = v >= 500 or 300 <= v < 310
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_small_tier_made_from_memory_is_given_to_an_edit_before_the_sweeps(monkeypatch):
    # 433,342: the A that picks DOUBLE KICK loses sooner, where VOLTORB
    # moves first; the speed that moves NIDOQUEEN first is one of 3 values,
    # but a tier made from memory went after the random bytes' sweeps, which
    # took the budget at every edit.
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    wall = _SlowerWall()
    search = rl.Search(wall, wall.save(), n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 500
    held_p = np.full((n, 8), 0.1, np.float32)
    held_p[280:290, BUTTONS.index("a")] = 0.9
    _, lost, edits = rl.repair(search, masks, held_p, np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2500,
                               tiers=(rl.RANDOM, rl.PLAYER_SPEED), sweep=_playing_sweep(charged))
    assert lost == n
    assert "add a" in edits[0]["edit"] and "write D192+D193+D028+D029=" in edits[0]["edit"]


class _TiedSpeedWall(_SlowerWall):
    """433,342 as the beam saw it: the A where the labels have a B (the
    video's pick of DOUBLE KICK) loses sync where the labels' B does, no
    nearer the video -- the enemy moving first shows there, as the B's
    FIGHT menu does -- and plays on only once the player's speed is over
    the enemy's."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if 280 <= v < 290 and int(self.masks[v]) & A:
            self.memory["picked"] = 1
        if v == 310:
            self.memory["first"] = int(self.memory[0xD029] > self.memory[0xCFFA])
        self.e += 1
        stuck = v >= 500 and not (self.memory.get("picked") and self.memory.get("first"))
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_an_edit_that_ties_the_labels_is_given_the_small_tiers(monkeypatch):
    import scripts.repair_labels as rl

    charged = [0.0]
    monkeypatch.setattr(rl, "children_cpu", lambda: charged[0])
    n = 1000
    wall = _TiedSpeedWall()
    search = rl.Search(wall, wall.save(), n, clock=lambda: 0.0)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 500
    held_p = np.full((n, 8), 0.1, np.float32)
    held_p[280:290, BUTTONS.index("a")] = 0.9
    _, lost, edits = rl.repair(search, masks, held_p, np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2500,
                               tiers=(rl.RANDOM, rl.PLAYER_SPEED), sweep=_playing_sweep(charged))
    assert lost == n
    assert "add a" in edits[0]["edit"] and "write D192+D193+D028+D029=" in edits[0]["edit"]


class _TiedWaterWall(_HiddenWall):
    """438,968 outside Vermilion's gym: the water's turn (FFD8) is off from
    300 unless it is 7, and the player, stuck behind Pikachu for want of an
    UP 15 frames sooner (an A from 306 here, past the edits a beam at the
    first loss tries), from 320 -- which hides the
    water's direction (D084), off from 325 unless it is 3. Every D084 ties
    where the player sticks, the emulator's 0 the nearest change."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        self.e += 1
        turned = bool((self.masks[306:316] & A).any())
        stuck = ((v >= 300 and self.memory[0xFFD8] != 7) or (v >= 320 and not turned)
                 or (v >= 325 and self.memory[0xD084] != 3))
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_writes_tied_short_of_the_margin_each_get_a_round_before_a_deep_beam(monkeypatch):
    # 438,968: two water writes tie where the player sticks; the first, the
    # nearer change, was handed the deep beams and half the budget, and the
    # one whose single press plays on never had a round.
    import scripts.repair_labels as rl

    n, now = 1000, [0.0]
    search = rl.Search(_TiedWaterWall(), (0, {0xFFD8: 0, 0xD084: 0}), n, clock=lambda: now[0])
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    narrow = rl.beam

    def beam(search, masks, held_p, onset_p, lost, limit, width=4, depth=12, *args, **kw):
        found = narrow(search, masks, held_p, onset_p, lost, limit, width, depth, *args, **kw)
        if depth > 1 and found is None:
            now[0] += 400       # a deep beam that finds nothing: its rounds take minutes
        return found

    monkeypatch.setattr(rl, "beam", beam)
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2400,
                               tiers=(rl.TILE_ANIMATION,))
    assert lost == n
    assert "FFD8=7 D084=3" in edits[0]["edit"] and "add a" in edits[0]["edit"]


class _WriteThenPressWall(_HiddenWall):
    """1,127,675 in the party menu: the cursor written where the video's is
    (CC26) plays on, short of the margin, and two presses complete it, a
    round each -- out of sync from 300 unless FFD8 holds 7, from 320 unless
    an A from 306 to 316, and from 335 unless a B from 325 to 335."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        self.e += 1
        picked = bool((self.masks[306:316] & A).any())
        closed = bool((self.masks[325:335] & B).any())
        stuck = ((v >= 300 and self.memory[0xFFD8] != 7) or (v >= 320 and not picked)
                 or (v >= 335 and not closed))
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_the_taps_after_a_write_leave_the_beam_half_of_its_time(monkeypatch):
    # 1,127,675: the taps after the cursor's write took 925 of the 2,400
    # CPU-s, the beam after them 24 s, then the budget was gone; the beam
    # alone finds the press in a few rounds. The taps get half the write's
    # time, the beam the rest.
    import scripts.repair_labels as rl

    n, now = 1000, [0.0]
    search = rl.Search(_WriteThenPressWall(), (0, {0xFFD8: 0, 0xD084: 0}), n,
                       clock=lambda: now[0])
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300

    def tapped(search, *args, **kw):
        if search.deadline is not None:
            now[0] = max(now[0], search.deadline + 1)     # every frame tried: all its time
        return None

    monkeypatch.setattr(rl, "tapped", tapped)
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2400,
                               tiers=(rl.TILE_ANIMATION,))
    assert lost == n
    assert "FFD8=7" in edits[0]["edit"] and "add a" in edits[0]["edit"] and "add b" in edits[0]["edit"]


def test_the_trash_tier_is_the_vermilion_gym_locks_cans():
    from scripts.repair_labels import TRASH, parse_tiers

    gym = {0xD35D: 92, 0xD742: 0, 0xD743: 0, 0xD772: 0x1C}
    assert TRASH(gym) == ((0xD742, range(15)), (0xD743, range(15)))
    assert TRASH({**gym, 0xD35D: 5}) == ()
    # 448,048: both locks open (D772 bits 1 and 0), the cans hide nothing,
    # and the tier took the budget at every edit in the bag by LT.SURGE.
    assert TRASH({**gym, 0xD772: 0x1E}) == ((0xD743, range(15)),)
    assert TRASH({**gym, 0xD772: 0xDF}) == ()
    assert TRASH in parse_tiers("trash")


class _TrashWall(_HiddenWall):
    """439,338 in Vermilion's gym: the can the video's player checks has the
    first switch, which the game hid in a can drawn as the player came in --
    out of sync from 300 unless wFirstLockTrashCanIndex is 4."""

    def __init__(self):
        super().__init__()
        self.memory.update({0xD35D: 92, 0xD742: 0, 0xD743: 0, 0xD772: 0})

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        self.e += 1
        return v, 1.0, TEXT_LIMIT if v >= 300 and self.memory[0xD742] != 4 else 0


def test_the_can_with_the_first_switch_is_written_where_the_video_finds_it():
    import scripts.repair_labels as rl

    n = 1000
    wall = _TrashWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.TRASH,))
    assert lost == n
    assert "D742=4" in edits[0]["edit"]


def test_the_repel_tier_is_the_steps_left_near_the_emulators():
    from scripts.repair_labels import REPEL, REPEL_SPAN, parse_tiers

    assert REPEL({0xD0DA: 0}) == ()
    assert REPEL({0xD0DA: 30}) == ((0xD0DA, range(30 - REPEL_SPAN, 30 + REPEL_SPAN + 1)),)
    assert REPEL({0xD0DA: 1}) == ((0xD0DA, range(1, 1 + REPEL_SPAN + 1)),)
    assert REPEL.small and REPEL in parse_tiers("repel")


class _RepelWall(_HiddenWall):
    """534,152 in Cerulean: "REPEL's effect wore off." one step sooner in
    the emulator than in the video. A step every 50 frames; the video's
    REPEL wears off at 350, the emulator's at 300."""

    def __init__(self):
        super().__init__()
        self.memory.update({0xD0DA: 6})

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v and v % 50 == 0 and self.memory[0xD0DA]:
            self.memory[0xD0DA] -= 1
        self.e += 1
        off = (self.memory[0xD0DA] == 0) != (v >= 350)
        return v, 1.0, TEXT_LIMIT if v >= 300 and off else 0


def test_the_repel_steps_are_written_where_the_video_wears_it_off_later():
    import scripts.repair_labels as rl

    n = 1000
    wall = _RepelWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.REPEL,))
    assert lost == n
    assert "D0DA=" in edits[0]["edit"]


def test_where_the_replay_went_off_is_the_last_forgiven_runs_first_frame():
    from scripts.repair_labels import went_off

    class S:
        unsynced = {700, 701, 850, 851, 852, 853}
    assert went_off(S, 900, 300) == 850
    assert went_off(S, 900, 49) == 851            # only the window
    assert went_off(S, 900, 10) is None


class _StartWaterWall(_HiddenWall):
    """476,855 on Route 11, by bike into Vermilion: the labels' START (290)
    opens the menu where the video's player rides on, and the water's turn
    is off unless FFD8 is 7 -- each alone out of sync from 300. With both
    right, the ride stops at 315 for want of LEFT held on (the labels' run
    ends at 316; the IDM read RIGHT there)."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        self.e += 1
        start, left = 1 << BUTTONS.index("start"), 1 << BUTTONS.index("left")
        stuck = ((v >= 300 and ((self.masks[285:300] & start).any() or self.memory[0xFFD8] != 7))
                 or (v >= 315 and not (self.masks[316:345] & left).all()))
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_write_after_an_edit_that_ties_is_completed_by_the_beam():
    # 476,855: dropping the START ties, the water write ties; the two gain 15
    # frames, under MARGIN, and LEFT held on plays past. A tied set got only
    # the tiers made from memory, and a write short of MARGIN was dropped.
    import scripts.repair_labels as rl

    n = 1000
    search = rl.Search(_StartWaterWall(), (0, {0xFFD8: 0, 0xD084: 0}), n)
    masks = np.zeros(n, np.int64)
    masks[290:295] |= 1 << BUTTONS.index("start")
    masks[200:316] |= 1 << BUTTONS.index("left")
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300, stuck_budget=2400,
                               tiers=(rl.TILE_ANIMATION,))
    assert lost == n
    assert len(edits) == 1                      # the beam's LEFT kept in the labels
    assert "start" in edits[0]["edit"] and "FFD8=7" in edits[0]["edit"] and "left" in edits[0]["edit"]


def test_the_enemy_move_tier_is_its_other_moves_in_a_battle():
    # 544,967: the video's VULPIX used EMBER, the emulator's ROAR. No write
    # of the random bytes near the turn's start played further; the move
    # the enemy picked, written before its turn runs, does.
    from scripts.repair_labels import ENEMY_MOVE, parse_tiers

    battle = {0xD056: 2, 0xCCDD: 46, 0xCFEC: 52, 0xCFED: 39, 0xCFEE: 98, 0xCFEF: 46}
    assert ENEMY_MOVE(battle) == ((0xCCDD, (52, 39, 98)),)
    assert ENEMY_MOVE({**battle, 0xCFEE: 0, 0xCFEF: 0}) == ((0xCCDD, (52, 39)),)
    assert ENEMY_MOVE({**battle, 0xD056: 0}) == ()
    assert ENEMY_MOVE.small and ENEMY_MOVE in parse_tiers("enemymove")


class _PickedMoveWall(_HiddenWall):
    """The enemy picks its move at 100 (wEnemySelectedMove) and uses it at
    250; its name shows from 300: the video's is the second of its moves."""

    def __init__(self):
        super().__init__()
        self.memory.update({0xD056: 2, 0xCCDD: 0, 0xCFEC: 10, 0xCFED: 20, 0xCFEE: 0, 0xCFEF: 0})

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 100:
            self.memory[0xCCDD] = 10
        if v == 250:
            self.memory["used"] = self.memory[0xCCDD]
        self.e += 1
        return v, 1.0, TEXT_LIMIT if v >= 300 and self.memory.get("used") != 20 else 0


def test_the_enemy_move_is_written_before_its_turn_runs():
    import scripts.repair_labels as rl

    n = 1000
    wall = _PickedMoveWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.ENEMY_MOVE,))
    assert lost == n
    assert "CCDD=20" in edits[0]["edit"]


def test_the_missed_tier_is_whether_the_move_in_flight_missed():
    # 895,287: the video's WEEZING used SMOG and missed, no animation; the
    # emulator's hit.
    from scripts.repair_labels import MOVE_MISSED, parse_tiers

    battle = {0xD056: 1, 0xD05E: 0}
    assert MOVE_MISSED(battle) == ((0xD05E, (1,)),)
    assert MOVE_MISSED({**battle, 0xD05E: 1}) == ((0xD05E, (0,)),)
    assert MOVE_MISSED({**battle, 0xD056: 0}) == ()
    assert MOVE_MISSED.small and MOVE_MISSED in parse_tiers("missed")


class _MissedMoveWall(_PickedMoveWall):
    """895,287: the enemy's move hits at 280 (wMoveMissed 0); its name shows
    from 300 and the video's, the second, missed: no animation from 310."""

    def __init__(self):
        super().__init__()
        self.memory[0xD05E] = 0

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        if v == 280:
            self.memory[0xD05E] = 0
        v, share, text = super().step()
        if v >= 310 and self.memory.get(0xD05E) != 1:
            return v, share, TEXT_LIMIT
        return v, share, text


def test_a_move_that_missed_is_written_after_the_move_picked():
    import scripts.repair_labels as rl

    n = 1000
    wall = _MissedMoveWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.ENEMY_MOVE, rl.MOVE_MISSED))
    assert lost == n
    assert "CCDD=20" in edits[0]["edit"] and "D05E=1" in edits[0]["edit"]


def test_a_battles_small_tiers_are_written_and_completed_before_the_taps(monkeypatch):
    # 895,287: WEEZING's SMOG written played 7 frames on, to its miss; the
    # taps and the mends used the whole budget before any battle tier.
    import itertools

    import scripts.repair_labels as rl

    def burn(search, *args, **kwargs):
        while not search.out_of_time():
            pass
        return None

    monkeypatch.setattr(rl, "tapped", burn)
    monkeypatch.setattr(rl, "mended", burn)
    n = 1000
    wall = _MissedMoveWall()
    ticks = itertools.count()
    search = rl.Search(wall, wall.save(), n, clock=lambda: next(ticks) / 10)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.ENEMY_MOVE, rl.MOVE_MISSED), stuck_budget=2000)
    assert lost == n
    assert "CCDD=20" in edits[0]["edit"] and "D05E=1" in edits[0]["edit"]


def _menu_tiles(top_y: int, top_x: int, items: int, single: bool = False) -> dict:
    """A memory's menu of `items` items listed from (top_y, top_x), a letter
    after each one's cursor place, every other tile of the screen map's 0."""
    memory = {0xC3A0 + i: 0 for i in range(18 * 20)}
    memory.update({0xCC24: top_y, 0xCC25: top_x, 0xFFFA: 2 if single else 0})
    for item in range(items):
        memory[0xC3A0 + (top_y + item * (1 if single else 2)) * 20 + top_x + 2] = 0x80
    return memory


def test_the_menu_item_tier_is_the_other_items_of_the_menu_open():
    from scripts.repair_labels import MENU_ITEM, parse_tiers

    assert MENU_ITEM({0xCC26: 2, 0xCC28: 5, **_menu_tiles(2, 11, 6)}) == ((0xCC26, (0, 1, 3, 4, 5)),)
    assert MENU_ITEM({0xCC26: 0, 0xCC28: 0, **_menu_tiles(2, 11, 1)}) == ()
    assert MENU_ITEM({0xCC26: 0, 0xCC28: 2, **_menu_tiles(4, 5, 3, single=True)}) == ((0xCC26, (1, 2)),)
    assert MENU_ITEM.small and MENU_ITEM in parse_tiers("item")


def test_the_menu_item_tier_is_only_the_items_the_menu_lists():
    """1,037,603: the Safari Zone's start menu, its last item 7 but EXIT 6,
    the cursor written to 7 drawn under the box (the arrow too small to
    lose sync), and the menu opened again there, not on ITEM."""
    from scripts.repair_labels import MENU_ITEM

    assert MENU_ITEM({0xCC26: 2, 0xCC28: 7, **_menu_tiles(2, 11, 7)}) == ((0xCC26, (0, 1, 3, 4, 5, 6)),)


class _PickedItemWall(_HiddenWall):
    """897,302: a party menu open from 100, its cursor at 0, picked by the A
    at 150; what was picked shows from 400, the video's the fourth."""

    def __init__(self):
        super().__init__()
        self.memory.update({0xCC26: 0, 0xCC28: 0, **_menu_tiles(0, 0, 6)})

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 100:
            self.memory.update({0xCC26: 0, 0xCC28: 5})
        if self.masks is not None and v < len(self.masks) and self.masks[v] & A \
                and "picked" not in self.memory and self.memory[0xCC28]:
            self.memory["picked"] = self.memory[0xCC26]
            self.memory[0xCC28] = 0
        self.e += 1
        return v, 1.0, TEXT_LIMIT if v >= 400 and self.memory.get("picked") != 3 else 0


def test_a_menus_item_is_written_at_the_a_that_picked_it():
    import scripts.repair_labels as rl

    n = 1000
    wall = _PickedItemWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    masks[150:153] = A
    lost = search.base(masks, 0)
    assert lost == 400
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.MENU_ITEM,))
    assert lost == n
    assert "CC26=3" in edits[0]["edit"]


class _SoonerPickWall(_HiddenWall):
    """1,037,304: the Safari Zone's start menu, the labels' DOWN 10 frames
    late (out of sync on 230 to 239, under RUN); the video's DOWN loses
    sooner, at 290, where the menu opened at 255 shows what its A at 270
    picked, unless that is the fourth. The labels' DOWN loses at 400
    whatever is picked."""

    def __init__(self):
        super().__init__()
        self.memory.update({0xCC26: 0, 0xCC28: 0, **_menu_tiles(0, 0, 6)})

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        held = self.masks[v] if self.masks is not None and v < len(self.masks) else 0
        if held & DOWN and 225 <= v < 240:
            self.memory["early"] = 1
        if v == 255:
            self.memory.update({0xCC26: 0, 0xCC28: 5})
        if held & A and "picked" not in self.memory and self.memory[0xCC28]:
            self.memory["picked"] = self.memory[0xCC26]
            self.memory[0xCC28] = 0
        self.e += 1
        early = "early" in self.memory
        out = (not early and (230 <= v < 240 or v >= 400)) or \
            (early and v >= 290 and self.memory.get("picked") != 3)
        return v, 1.0, TEXT_LIMIT if out else 0


def test_a_menus_item_is_written_at_the_a_after_an_edit_that_lost_sync_sooner():
    import scripts.repair_labels as rl

    n = 1000
    wall = _SoonerPickWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    masks[240:251] = DOWN
    masks[270:273] = A
    lost = search.base(masks, 0)
    assert lost == 400
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.MENU_ITEM,), stuck_budget=600)
    assert lost == n
    assert "CC26=3 @270" in edits[0]["edit"] and "down" in edits[0]["edit"]


class _CancelledItemWall(_PickedItemWall):
    """904,815: the labels' A+B in the party menu, the B cancelling it; the
    video's A picked the fourth."""

    def step(self):
        v = self.e
        if self.masks is not None and v < len(self.masks) and self.memory[0xCC28] \
                and self.masks[v] & B:
            self.memory.update({0xCC28: 0, "picked": None})
        return super().step()


def test_a_menus_item_is_written_with_the_b_dropped_where_an_a_b_cancelled_it():
    import scripts.repair_labels as rl

    n = 1000
    wall = _CancelledItemWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    masks[150:153] = A | B
    lost = search.base(masks, 0)
    assert lost == 400
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=100,
                               tiers=(rl.MENU_ITEM,))
    assert lost == n
    assert "CC26=3" in edits[0]["edit"] and "drop b 150" in edits[0]["edit"]


class _CancelledRightItemWall(_CancelledItemWall):
    """1,081,029: the party menu's cursor already on the fourth (the video's
    and the emulator's arrow on NIDOQUEEN), the labels' A+B cancelling the
    pick; any other item written at the A plays on to a later loss."""

    def step(self):
        if self.e == 101:
            self.memory[0xCC26] = 3
        v, share, text = super().step()
        picked = self.memory.get("picked")
        return v, share, 0 if picked not in (3, None) and v < 700 else text


def test_a_dropped_b_that_plays_on_alone_is_taken_before_any_item_written():
    import scripts.repair_labels as rl

    n = 1000
    wall = _CancelledRightItemWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    masks[150:153] = A | B
    lost = search.base(masks, 0)
    assert lost == 400
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=0, max_window=100,
                               tiers=(rl.MENU_ITEM,))
    assert lost == n
    assert edits[0]["edit"] == "drop b 150-153"


def test_the_player_move_tier_is_its_other_moves_with_their_slots_in_a_battle():
    # 823,413: the video's PIDGEOTTO used FLY, three DOWN taps down the move
    # menu; the labels' held DOWN and SELECT picked GUST, 230 frames before
    # its turn runs. The move, with the slot its PP comes from, is written.
    from scripts.repair_labels import PLAYER_MOVE, parse_tiers

    battle = {0xD056: 2, 0xCCDC: 16, 0xCC2E: 0, 0xD01B: 16, 0xD01C: 28, 0xD01D: 98, 0xD01E: 19}
    assert PLAYER_MOVE(battle) == (((0xCCDC, 0xCC2E), ((28, 1), (98, 2), (19, 3))),)
    assert PLAYER_MOVE({**battle, 0xD01D: 0, 0xD01E: 0}) == (((0xCCDC, 0xCC2E), ((28, 1),)),)
    assert PLAYER_MOVE({**battle, 0xD056: 0}) == ()
    assert PLAYER_MOVE.small and PLAYER_MOVE in parse_tiers("playermove")


class _PlayerPickWall(_HiddenWall):
    """The player picks its move at 100 (wPlayerSelectedMove, from slot
    wPlayerMoveListIndex) and uses it at 250; its name and its PP show from
    300: the video's is the fourth of its moves."""

    def __init__(self):
        super().__init__()
        self.memory.update({0xD056: 2, 0xCCDC: 0, 0xCC2E: 0,
                            0xD01B: 10, 0xD01C: 20, 0xD01D: 30, 0xD01E: 40})

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v == 100:
            self.memory[0xCCDC], self.memory[0xCC2E] = 10, 0
        if v == 250:
            self.memory["used"] = (self.memory[0xCCDC], self.memory[0xCC2E])
        self.e += 1
        return v, 1.0, TEXT_LIMIT if v >= 300 and self.memory.get("used") != (40, 3) else 0


def test_the_player_move_is_written_before_its_turn_runs():
    import scripts.repair_labels as rl

    n = 1000
    wall = _PlayerPickWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.PLAYER_MOVE,))
    assert lost == n
    assert "CCDC+CC2E=40/3" in edits[0]["edit"]


def test_the_enemy_hp_tier_is_its_hp_near_the_emulators_in_a_battle():
    from scripts.repair_labels import ENEMY_HP_NOW, HP_SPAN, parse_tiers

    battle = {0xD056: 1, 0xCFE5: 0, 0xCFE6: 33, 0xCFF3: 0, 0xCFF4: 35}
    assert ENEMY_HP_NOW({**battle, 0xD056: 0}) == ()
    assert ENEMY_HP_NOW({**battle, 0xCFE6: 0}) == ()                  # fainted
    assert ENEMY_HP_NOW(battle) == ((0xCFE6, tuple(v for v in range(33 - HP_SPAN, 36) if v != 33)),)
    assert ENEMY_HP_NOW({**battle, 0xCFE6: 1}) == ((0xCFE6, tuple(range(2, 2 + HP_SPAN))),)
    assert ENEMY_HP_NOW.small and ENEMY_HP_NOW in parse_tiers("enemyhp")


def test_the_sleep_tier_is_each_sleeping_sides_turns_left():
    from scripts.repair_labels import SLEEP, parse_tiers

    assert SLEEP({0xD056: 1, 0xD017: 0, 0xCFE8: 16}) == ()           # burned, awake
    assert SLEEP({0xD056: 0, 0xD017: 3, 0xCFE8: 0}) == ()
    assert SLEEP({0xD056: 1, 0xD017: 3, 0xCFE8: 0}) == ((0xD017, (1, 2, 4, 5, 6, 7)),)
    assert SLEEP.small and SLEEP in parse_tiers("sleep")


class _BurnSleepWall(_HiddenWall):
    """594,942: WEEPINBELL hurt by the burn to 32 HP in the video, 33 in
    the emulator (EMBER's damage, 850 frames back, 30 not 29); then
    "CHARMELEON woke up!" in the video at 595,033, its sleep a turn
    longer in the emulator. HP shown from 300, the wake at 400; a turn
    every 100 frames."""

    def __init__(self):
        super().__init__()
        self.memory.update({0xD056: 1, 0xCFE5: 0, 0xCFE6: 33, 0xCFF3: 0, 0xCFF4: 66,
                            0xD017: 7, 0xCFE8: 16})

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v and v % 100 == 0 and self.memory[0xD017] & 7:
            self.memory[0xD017] -= 1
        self.e += 1
        off = ((v >= 300 and self.memory[0xCFE6] != 32)
               or (v >= 400 and (self.memory[0xD017] & 7) != 0))
        return v, 1.0, TEXT_LIMIT if off else 0


def test_the_enemy_hp_and_the_sleep_are_written_where_the_video_shows_them():
    import scripts.repair_labels as rl

    n = 1000
    wall = _BurnSleepWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.ENEMY_HP_NOW, rl.SLEEP))
    assert lost == n
    assert "CFE6=32" in edits[0]["edit"] and "D017=" in edits[1]["edit"]


def test_the_trapping_tier_is_the_attacks_left_of_a_side_using_a_multi_turn_move():
    from scripts.repair_labels import TRAPPING, parse_tiers

    calm = {0xD056: 1, 0xD061: 0, 0xD069: 0, 0xD066: 0, 0xD06E: 0}
    assert TRAPPING(calm) == ()
    assert TRAPPING({**calm, 0xD056: 0, 0xD066: 32}) == ()
    assert TRAPPING({**calm, 0xD066: 32, 0xD06E: 1}) == ((0xD06E, (0, 2, 3, 4)),)   # WRAP
    assert TRAPPING({**calm, 0xD061: 2, 0xD069: 2}) == ((0xD069, (0, 1, 3, 4)),)   # THRASH
    assert TRAPPING.small and TRAPPING in parse_tiers("trapping")


def test_the_confused_tier_is_the_turns_of_confusion_left_of_a_confused_side():
    from scripts.repair_labels import CONFUSED, parse_tiers

    calm = {0xD056: 1, 0xD061: 0, 0xD06A: 0, 0xD066: 0, 0xD06F: 0}
    assert CONFUSED(calm) == ()
    assert CONFUSED({**calm, 0xD056: 0, 0xD061: 128, 0xD06A: 1}) == ()
    # 880,576: PIKACHU "is confused!" in the video, "confused no more!" due
    # in the emulator, its counter at 1.
    assert CONFUSED({**calm, 0xD061: 128, 0xD06A: 1}) == ((0xD06A, (2, 3, 4, 5)),)
    assert CONFUSED({**calm, 0xD066: 128 | 2, 0xD06F: 3}) == ((0xD06F, (1, 2, 4, 5)),)
    assert CONFUSED.small and CONFUSED in parse_tiers("confused")


class _ConfusedWall(_HiddenWall):
    """880,576: PIKACHU confused a turn longer in the video than in the
    emulator, whose counter runs out at 300; the video's at 500, shown from
    320."""

    def __init__(self):
        super().__init__()
        self.memory.update({0xD056: 1, 0xD061: 128, 0xD06A: 2, 0xD066: 0, 0xD06F: 0})

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v and v % 100 == 0 and self.memory[0xD06A]:
            self.memory[0xD06A] -= 1
            if not self.memory[0xD06A]:
                self.memory["ended"] = v
        self.e += 1
        off = v >= 320 and ("ended" in self.memory) != (v >= 500)
        return v, 1.0, TEXT_LIMIT if off else 0


def test_the_turns_of_confusion_left_are_written_where_the_videos_goes_on():
    import scripts.repair_labels as rl

    n = 1000
    wall = _ConfusedWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 320
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.CONFUSED,))
    assert lost == n
    assert "D06A=" in edits[0]["edit"]


class _ConfusedCancelWall(_ConfusedWall):
    """880,576 whole: the labels' A+B on THUNDERBOLT cancels the pick, out of
    sync from 300; with the B dropped, the turn plays on to where PIKACHU's
    confusion shows, 20 frames on, short of MARGIN."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v, share, text = super().step()
        if 300 <= v and (self.masks[295:306] & 1 << 5).any():
            return v, share, TEXT_LIMIT
        return v, share, text


def test_a_battles_counters_are_written_after_an_edit_past_the_loss_before_the_taps(monkeypatch):
    # 880,576: the B dropped from the A+B on THUNDERBOLT played 6 frames on,
    # to "PIKACHU is confused!" where the emulator's counter ran out; the
    # taps used the whole budget before the write after the edit.
    import itertools

    import scripts.repair_labels as rl

    def burn(search, *args, **kwargs):
        while not search.out_of_time():
            pass
        return None

    monkeypatch.setattr(rl, "tapped", burn)
    monkeypatch.setattr(rl, "mended", burn)
    n = 1000
    wall = _ConfusedCancelWall()
    ticks = itertools.count()
    search = rl.Search(wall, wall.save(), n, clock=lambda: next(ticks))
    masks = np.zeros(n, np.int64)
    masks[300:305] = 1 << 4 | 1 << 5
    lost = search.base(masks, 0)
    assert lost == 300
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               stuck_budget=5000, tiers=(rl.CONFUSED,))
    assert lost == n
    assert "drop b" in edits[0]["edit"] and "D06A=" in edits[0]["edit"]


def test_what_the_screens_show_that_plays_no_further_leaves_the_rest_their_time(monkeypatch):
    # 880,576: the party box's write, read from the video, played to the
    # loss and no further at each lead; completing each, the taps used the
    # whole budget before the counters were written after the dropped B.
    import itertools

    import scripts.repair_labels as rl

    class Box:
        def look(self, lost):
            pass

        def __call__(self, memory):
            return ((0xD084, (1,)),)

    def burn(search, *args, **kwargs):
        while not search.out_of_time():
            pass
        return None

    monkeypatch.setattr(rl, "tapped", burn)
    monkeypatch.setattr(rl, "mended", burn)
    n = 1000
    wall = _ConfusedCancelWall()
    ticks = itertools.count()
    search = rl.Search(wall, wall.save(), n, clock=lambda: next(ticks))
    masks = np.zeros(n, np.int64)
    masks[300:305] = 1 << 4 | 1 << 5
    lost = search.base(masks, 0)
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               stuck_budget=5000, tiers=(Box(), rl.CONFUSED))
    assert lost == n
    assert "D06A=" in edits[0]["edit"]


def test_the_disabled_tier_is_the_turns_a_disabled_move_has_left():
    from scripts.repair_labels import DISABLED, parse_tiers

    calm = {0xD056: 1, 0xD06C: 0, 0xD071: 0}
    assert DISABLED(calm) == ()
    assert DISABLED({**calm, 0xD056: 0, 0xD06C: 0x33}) == ()
    # 883,877: "WARTORTLE's disabled no more!" in the video, 3 turns left
    # of its third move's in the emulator.
    assert DISABLED({**calm, 0xD06C: 0x33}) == ((0xD06C, (0x31, 0x32, 0x34, 0x35, 0x36, 0x37, 0x38)),)
    assert DISABLED({**calm, 0xD071: 0x18}) == ((0xD071, tuple(range(0x11, 0x18))),)
    assert DISABLED.small and DISABLED in parse_tiers("disabled")


class _CountThenCloseWall(_HiddenWall):
    """891,402: the bag back after a SUPER POTION, its count (0xD324) 4 in
    the video, 3 in the emulator, out of sync from 300; with the count
    written, from 310 unless a B from 305 to 309 closes the bag."""

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        self.e += 1
        closed = (self.masks[305:310] >> 5 & 1).any()
        stuck = (v >= 300 and self.memory[0xD324] != 4) or (v >= 310 and not closed)
        return v, 1.0, TEXT_LIMIT if stuck else 0


def test_a_write_of_what_the_screen_shows_that_plays_on_is_kept_where_nothing_completes_it(
        monkeypatch):
    # 891,402: the SUPER POTIONs' count the bag shows, written, played 5
    # frames on; the UP and the B closing the bag after it took the beam
    # more than the step had. Kept, the next loss is the beam's.
    import itertools

    import scripts.repair_labels as rl

    class Bag:
        def look(self, lost):
            pass

        def __call__(self, memory):
            return ((0xD324, (4,)),)

    def burn(search, *args, **kwargs):
        while not search.out_of_time():
            pass
        return None

    monkeypatch.setattr(rl, "tapped", burn)
    monkeypatch.setattr(rl, "mended", burn)
    monkeypatch.setattr(rl, "READ_FIRST", 2)
    n = 1000
    wall = _CountThenCloseWall()
    wall.memory[0xD324] = 3
    ticks = itertools.count()
    search = rl.Search(wall, wall.save(), n, clock=lambda: next(ticks) / 10)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               stuck_budget=5000, tiers=(Bag(),))
    assert lost == n
    assert edits[0]["edit"].startswith("write D324=4") and " + " not in edits[0]["edit"]
    assert "b 30" in edits[1]["edit"]


def test_the_trapping_tier_is_also_the_hits_left_of_a_multi_hit_move():
    """783,047: enemy MANKEY's FURY SWIPES hit 4 times in the video, 3 in
    the emulator; the count is drawn as the move begins. Its hits left
    (w(Player|Enemy)NumAttacksLeft) go with its hits in all
    (w(Player|Enemy)NumHits), which the "Hit N times!" text reads."""
    from scripts.repair_labels import TRAPPING

    calm = {0xD056: 1, 0xD061: 0, 0xD069: 0, 0xD066: 0, 0xD06E: 0, 0xCD05: 0, 0xD073: 0}
    swipes = {**calm, 0xD066: 4, 0xD06E: 2, 0xCD05: 3}   # ATTACKING_MULTIPLE_TIMES, a hit done
    assert TRAPPING(swipes) == (((0xD06E, 0xCD05), ((0, 1), (1, 2), (3, 4), (4, 5))),)
    assert TRAPPING({**calm, 0xD061: 4, 0xD069: 1, 0xD073: 2}) == (
        ((0xD069, 0xD073), ((0, 1), (2, 3), (3, 4), (4, 5))),)


class _SwipesWall(_HiddenWall):
    """783,047: a hit every 100 frames, the hits left at D06E; the
    emulator's last hit at 300, the video's at 400, shown from 320."""

    def __init__(self):
        super().__init__()
        self.memory.update({0xD056: 1, 0xD061: 0, 0xD069: 0, 0xD066: 4, 0xD06E: 3,
                            0xCD05: 3, 0xD073: 0})

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v and v % 100 == 0 and self.memory[0xD06E]:
            self.memory[0xD06E] -= 1
            if not self.memory[0xD06E]:
                self.memory["ended"] = (v, self.memory[0xCD05])
        self.e += 1
        ended = self.memory.get("ended")
        off = v >= 320 and (ended or v >= 420) and ended != (400, 4)
        return v, 1.0, TEXT_LIMIT if off else 0


def test_the_hits_left_are_written_where_the_videos_multi_hit_move_goes_on():
    import scripts.repair_labels as rl

    n = 1000
    wall = _SwipesWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 320
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.TRAPPING,))
    assert lost == n
    assert "D06E+CD05=" in edits[0]["edit"]


class _WrapWall(_HiddenWall):
    """595,976: "Enemy WEEPINBELL's attack continues!" in the video, WRAP
    a turn longer than the emulator's, whose player is back at the move
    menu. A turn every 100 frames; the video's WRAP ends at 500, the
    emulator's at 300, shown from 320."""

    def __init__(self):
        super().__init__()
        self.memory.update({0xD056: 1, 0xD061: 0, 0xD069: 0, 0xD066: 32, 0xD06E: 2})

    def step(self):
        from scripts.sync_opening import TEXT_LIMIT

        v = self.e
        for address, value in self.writes.get(v, ()):
            self.memory[address] = value
        if v and v % 100 == 0 and self.memory[0xD06E]:
            self.memory[0xD06E] -= 1
            if not self.memory[0xD06E]:
                self.memory["ended"] = v
        self.e += 1
        off = v >= 320 and ("ended" in self.memory) != (v >= 500)
        return v, 1.0, TEXT_LIMIT if off else 0


def test_the_attacks_left_are_written_where_the_videos_wrap_goes_on():
    import scripts.repair_labels as rl

    n = 1000
    wall = _WrapWall()
    search = rl.Search(wall, wall.save(), n)
    masks = np.zeros(n, np.int64)
    lost = search.base(masks, 0)
    assert lost == 320
    _, lost, edits = rl.repair(search, masks, _held(n), np.zeros((n, 8), np.float32), lost, n,
                               max_edits=5, max_backtracks=1, max_window=300,
                               tiers=(rl.TRAPPING,))
    assert lost == n
    assert "D06E=" in edits[0]["edit"]
