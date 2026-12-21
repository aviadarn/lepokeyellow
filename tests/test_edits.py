import numpy as np

from poke.synth import BUTTONS
from scripts.edits import LENGTHS, candidates, prior, screen
from scripts.label_video import TAP_FRAMES

KINDS = ("add", "drop", "start", "end", "length", "split", "swap")
RIGHT, DOWN, A, UP = (BUTTONS.index(b) for b in ("right", "down", "a", "up"))


def _probs(n, value=0.5):
    return np.full((n, 8), value, np.float32), np.zeros((n, 8), np.float32)


def _kind_and_button(what):
    kind, rest = what.split(" ", 1)
    return kind, rest.split(" ")[0].split("->")[0]


def test_every_kind_is_proposed_for_every_button():
    n = 2000
    masks = np.zeros(n, np.int64)
    for k in range(8):
        masks[1000 + 20 * k:1010 + 20 * k] |= 1 << k
    held_p, onset_p = _probs(n)
    found = {_kind_and_button(c.what) for c in candidates(masks, held_p, onset_p, 1180, 300)}
    for name in BUTTONS:
        for kind in KINDS:
            assert (kind, name) in found, (kind, name)


def test_a_long_hold_can_become_a_tap():
    n = 10_000
    masks = np.zeros(n, np.int64)
    masks[9120:9277] = 1 << RIGHT
    held_p, onset_p = _probs(n)
    found = {c.what: c for c in candidates(masks, held_p, onset_p, 9143, 300)}
    tap = found[f"length right 9120-9277->{TAP_FRAMES}"]
    held = np.flatnonzero(tap.masks >> RIGHT & 1)
    assert held.min() == 9120 and held.max() == 9120 + TAP_FRAMES - 1
    assert tap.first == 9120 + TAP_FRAMES


def test_presses_starting_before_the_window_are_editable():
    n, lost = 5000, 3000
    masks = np.zeros(n, np.int64)
    masks[lost - 400:lost - 100] = 1 << DOWN
    held_p, onset_p = _probs(n)
    ends = [c for c in candidates(masks, held_p, onset_p, lost, 300)
            if c.what.startswith("end down")]
    assert ends
    shorter = next(c for c in ends if c.what == f"end down {lost - 100}->{lost - 116}")
    assert shorter.first == lost - 116
    assert not (shorter.masks[lost - 116:lost - 100] >> DOWN & 1).any()


def test_edits_are_clipped_at_both_ends_of_the_labels():
    n = 400
    masks = np.zeros(n, np.int64)
    masks[0:3] = 1 << A
    masks[n - 2:n] = 1 << DOWN
    held_p, onset_p = _probs(n)
    for c in candidates(masks, held_p, onset_p, n - 1, 2 * n):
        edited = c.masks
        assert len(edited) == n and 0 <= c.first < n
        assert (edited >= 0).all()


def test_prior_prefers_what_the_model_believes():
    n = 400
    masks = np.zeros(n, np.int64)
    held_p, onset_p = _probs(n, 0.05)
    held_p[100:106, A] = 0.9
    # An onset peak at 102 for both buttons, so both adds are proposed. With
    # onset_p all zero the peaks are argsort ties, whose order differs between
    # numpy builds (Linux x86 CI never proposed 102; the Macs did).
    onset_p[102, [A, BUTTONS.index("b")]] = 0.5
    found = {c.what: c for c in candidates(masks, held_p, onset_p, 120, 60)}
    assert found["add a 102"].prior > found["add b 102"].prior


def test_candidate_priors_are_the_prior_of_their_masks():
    n = 600
    rng = np.random.default_rng(1)
    masks = np.zeros(n, np.int64)
    masks[300:340] = 1 << RIGHT
    masks[350:355] = 1 << A
    held_p = rng.uniform(0, 1, (n, 8)).astype(np.float32)
    onset_p = np.zeros((n, 8), np.float32)
    for c in candidates(masks, held_p, onset_p, 360, 120)[::25]:
        assert np.isclose(c.prior, prior(masks, c.masks, held_p, 0, n), atol=1e-4), c.what


def test_screen_keeps_every_kind():
    n = 3000
    masks = np.zeros(n, np.int64)
    for k in range(8):
        masks[1500 + 30 * k:1512 + 30 * k] |= 1 << k
    held_p, onset_p = _probs(n)
    cands = candidates(masks, held_p, onset_p, 1800, 600)
    assert len(cands) >= 1000
    from scripts.edits import _group

    before = {_kind_and_button(c.what) for c in cands}
    kept = screen(cands, 48 * 2)
    assert {_kind_and_button(c.what) for c in kept} == before
    assert len(kept) <= max(96, 2 * len({_group(c) for c in cands}))
    assert LENGTHS[0] == TAP_FRAMES


def test_screen_keeps_edits_near_the_loss_when_the_prior_says_nothing():
    # A flat prior ranks nothing: closeness to the loss must, or a tap 20
    # frames before it is crowded out by taps 300 frames before.
    n = 1200
    masks = np.zeros(n, np.int64)
    held_p, onset_p = _probs(n)
    cands = candidates(masks, held_p, onset_p, 320, 300)
    kept = {c.what for c in screen(cands, 200, lost=320)}
    assert "add a 300" in kept and "add down 315" in kept
    assert "add a 24" not in kept


def test_adds_near_the_loss_start_on_every_phase_of_two_and_three_frames():
    # 132,762: a battle's "Will RED change POKéMON?" takes a B tap that starts
    # on two frames in three (132,739-40, 132,742-43, ...); one starting on
    # the third plays 20 frames on. Every add on a 6-frame grid started there.
    n, lost = 1200, 900
    held_p, onset_p = _probs(n)
    starts = {c.first for c in candidates(np.zeros(n, np.int64), held_p, onset_p, lost, 300)
              if c.what.startswith("add b ") and lost - 30 <= c.first < lost}
    for period in (2, 3):
        assert {t % period for t in starts} == set(range(period)), period


def test_a_swaps_target_is_part_of_its_kind():
    from scripts.edits import Candidate, _group

    assert _group(Candidate("swap down->up 74660-74665")) == ("swap", "down->up")
    assert _group(Candidate("end down 74665->74669")) == ("end", "down")
    assert _group(Candidate("start a 74373->74357")) == ("start", "a")


def test_screen_keeps_the_edit_next_to_the_loss_the_model_was_sure_against():
    # 74,665 in Viridian Forest: the labels hold DOWN at 74,660-74,665
    # (held_p 0.95), the video's player walks on up. Swapping it to UP plays
    # 70 frames further, but its prior (-8.6) came last of the swaps of DOWN
    # to UP near the loss, and 400 other edits filled the screen.
    from scripts.edits import Candidate

    lost = 74665
    near = [Candidate(f"swap down->up {s}-{s + 2}", first=s, prior=p)
            for s, p in ((74650, 2.99), (74657, 2.25), (74652, 0.13))]
    near.append(Candidate("swap down->up 74660-74665", first=74660, prior=-8.6))
    fill = [Candidate(f"add a {t}", first=t, prior=10.0) for t in range(74400, 74660)]
    fill += [Candidate(f"add b {t}", first=t, prior=10.0) for t in range(74400, 74660)]
    kept = {c.what for c in screen(near + fill, 400, lost=lost)}
    assert "swap down->up 74660-74665" in kept


def test_screen_keeps_a_tap_at_every_start_across_the_band_next_to_the_loss():
    # 132,762: the B that answers "Will RED change POKéMON?" is 17-22 frames
    # before the box closes; the two places "add b" had next to the loss
    # went to 132,760, as a tap and as a 20-frame hold, too late to show.
    from scripts.edits import Candidate

    lost = 900
    near = [Candidate(f"add b {t}" + x, first=t, prior=p)
            for t in range(lost - 25, lost, 5) for x, p in (("", -20.0), ("x20", -40.0))]
    fill = [Candidate(f"add {b} {t}", first=t, prior=10.0)
            for b in ("a", "up") for t in range(600, lost - 30)]
    kept = {c.what for c in screen(near + fill, 400, lost=lost)}
    assert {f"add b {t}" for t in range(lost - 25, lost, 5)} <= kept


def test_screen_keeps_each_new_start_of_a_press_next_to_the_loss():
    # 167,794 in Mt. Moon: the video's player steps off the ladder 6 frames
    # after PyBoy's; the RIGHT's start moved 8 later plays on, but every
    # later start of the press changes its first frame, 167,770, and the
    # band next to the loss kept one edit per first frame: the likeliest,
    # 1 later.
    from scripts.edits import Candidate

    lost = 900
    near = [Candidate(f"start right 876->{876 + d}", first=876, prior=-float(d))
            for d in (1, 2, 4, 8, 16)]
    fill = [Candidate(f"add {b} {t}", first=t, prior=10.0)
            for b in ("a", "up") for t in range(600, lost - 30)]
    kept = {c.what for c in screen(near + fill, 400, lost=lost)}
    assert {c.what for c in near} <= kept


def _burst(n, lost):
    # 181,914 in Mt. Moon: after the Super Nerd's battle the IDM reads A and
    # START at 0.8 for 100 frames, and the labels hold 3 UPs and 5 STARTs
    # the video's player never pressed. Each dropped alone plays a few
    # frames on, so the beam took four rounds and 1,270 CPU-s.
    start = BUTTONS.index("start")
    masks = np.zeros(n, np.int64)
    for k, s, e in ((A, lost - 25, lost - 21), (UP, lost - 16, lost - 15), (start, lost - 16, lost - 11),
                    (UP, lost - 10, lost - 1), (start, lost - 1, lost + 4), (UP, lost, lost + 6),
                    (start, lost + 6, lost + 11), (start, lost + 22, lost + 27), (start, lost + 38, lost + 43)):
        masks[s:e] |= 1 << k
    return masks


def test_a_burst_of_presses_can_all_go_at_once():
    n, lost = 1200, 900
    masks = _burst(n, lost)
    held_p, onset_p = _probs(n)
    found = {c.what: c for c in candidates(masks, held_p, onset_p, lost, 300)}
    quiet = found[f"quiet all {lost - 16}x64"]
    assert quiet.first == lost - 16
    assert not quiet.masks[lost - 16:].any()
    assert (quiet.masks[:lost - 16] == masks[:lost - 16]).all()     # the A before it stays
    assert f"quiet all {lost - 25}x8" not in found                 # one press: a drop already


def test_screen_keeps_a_burst_dropped_whole_next_to_the_loss():
    from scripts.edits import Candidate, _group

    n, lost = 1200, 900
    held_p, onset_p = _probs(n, 0.8)
    kept = {c.what for c in screen(candidates(_burst(n, lost), held_p, onset_p, lost, 300), 400, lost=lost)}
    assert f"quiet all {lost - 16}x64" in kept
    assert _group(Candidate("quiet all 181898x64")) == ("quiet x64", "all")


def test_a_press_shorter_than_a_tap_swaps_into_a_tap_of_the_other_too():
    # 137,123: the IDM's 1-frame UP where the video's cursor goes down, and
    # a 1-frame DOWN the game does not read.
    up = BUTTONS.index("up")
    n = 400
    masks = np.zeros(n, np.int64)
    masks[200] = 1 << up
    held_p, onset_p = _probs(n)
    found = {c.what: c for c in candidates(masks, held_p, onset_p, 260, 100)}
    assert "swap up->down 200-201" in found
    tap = found[f"swap up->down 200-201x{TAP_FRAMES}"]
    assert np.flatnonzero(tap.masks >> DOWN & 1).tolist() == list(range(200, 200 + TAP_FRAMES))
    assert not (tap.masks >> up & 1).any() and tap.first == 200


def test_the_edits_where_a_difference_began_come_on_top_of_the_windows():
    # 263,750: DOUBLE KICK's second "It's super effective!" -- the video's
    # player's A came 125 frames before the loss, an edit the window's
    # screen keeps; with the edits where the difference began, 850 frames
    # back, 800 likelier ones took its place.
    from scripts.edits import screened

    n, lost, also = 3000, 2000, (1100, 1220)
    masks = np.zeros(n, np.int64)
    held_p, onset_p = _probs(n, 0.1)
    held_p[also[0]:also[1]] = 0.9      # every add where it began likelier
    alone = {c.what for c in screen(candidates(masks, held_p, onset_p, lost, 300), 400, lost=lost)}
    crowded = {c.what for c in screen(candidates(masks, held_p, onset_p, lost, 300, also), 400,
                                      lost=lost)}
    assert not alone <= crowded
    both = {c.what for c in screened(masks, held_p, onset_p, lost, 300, also, 400)}
    assert alone <= both and crowded <= both


def test_a_split_cuts_up_to_two_frames_either_side_of_an_onset_peak():
    # 351,501: UP held through the move menu, the video's player pressing
    # it again at 351,275 -- the IDM's onset peak is at 351,273, its top
    # flat over 351,271-351,275. Cut at the peak, the cursor stays on
    # GROWL; at 351,275 it goes on to TACKLE.
    n = 600
    masks = np.zeros(n, np.int64)
    masks[200:290] = 1 << UP
    held_p, onset_p = _probs(n)
    onset_p[230, UP] = 0.4
    splits = {c.what for c in candidates(masks, held_p, onset_p, 400, 300)
              if c.what.startswith("split up 200-290@")}
    for t in range(228, 233):
        assert f"split up 200-290@{t}" in splits, t


def test_screen_keeps_every_cut_around_the_peak_of_a_split_it_keeps():
    # 351,501: the prior leans to the cut where the IDM was least sure the
    # UP was held (351,271), which says nothing of where it came again
    # (351,275): the cuts around one peak are tried together.
    n = 600
    masks = np.zeros(n, np.int64)
    masks[200:290] = 1 << UP
    held_p, onset_p = _probs(n)
    held_p[200:290, UP] = 0.95
    held_p[220:240, UP] = np.linspace(0.6, 0.95, 20)
    onset_p[230, UP] = 0.4
    kept = {c.what for c in screen(candidates(masks, held_p, onset_p, 400, 300), 10, lost=400)}
    cuts = {t for t in range(228, 233) if f"split up 200-290@{t}" in kept}
    assert cuts and cuts == set(range(228, 233))


def test_again_makes_an_added_press_later_by_what_it_gained():
    # 355,908: a shop's quantity counts up one an UP tap, each tap playing
    # 9-15 frames further; the next tap is as far after the last.
    from scripts.edits import again

    assert again("add up 300", ((UP, 300, 300 + TAP_FRAMES, True),), 12) == (
        "add up 312", ((UP, 312, 312 + TAP_FRAMES, True),))
    assert again("add a 300x60", ((A, 300, 360, True),), 9) == (
        "add a 309x60", ((A, 309, 369, True),))
    assert again("end a 355119->355151", ((A, 355119, 355151, True),), 5) is None


def test_a_direction_swaps_into_the_other_held_from_later_in_its_run():
    # 448,048: in the bag the IDM read UP from 448,000 to 448,055 where the
    # video's player held DOWN from 448,016: the whole swap moves the cursor
    # too soon and loses sooner (448,036), the beam never expanding it; the
    # swap held from 16 frames later plays on (448,061).
    up = BUTTONS.index("up")
    n = 400
    masks = np.zeros(n, np.int64)
    masks[200:255] = 1 << up
    held_p, onset_p = _probs(n)
    found = {c.what: c for c in candidates(masks, held_p, onset_p, 260, 100)}
    late = found["late up->down 200-255@216"]
    assert np.flatnonzero(late.masks >> DOWN & 1).tolist() == list(range(216, 255))
    assert not (late.masks >> up & 1).any() and late.first == 200
    # Only the d-pad's directions, into one another.
    masks[300:330] = 1 << A
    found = {c.what for c in candidates(masks, held_p, onset_p, 340, 100)}
    assert not any(w.startswith(("late a->", "late up->a")) for w in found)


def test_a_late_swap_is_screened_as_its_own_kind_where_its_press_starts():
    # 448,048: the late swaps shared the swaps' places, the IDM's prior
    # ranking them below its whole swaps -- none was screened in.
    from scripts.edits import Candidate, _band, _group, _place

    late = Candidate("late up->down 448000-448055@448016", first=448000)
    # Each run's late swaps their own group: another run's took the places.
    assert _group(late) == ("late", "up->down 448000-448055")
    assert _place(late) == 448016
    assert _band(late, 448048) == 1 and _band(Candidate("late up->down 448000-448055@448032",
                                                        first=448000), 448048) == 0


def test_every_move_of_a_press_where_the_replay_first_went_off_is_screened():
    # 474,053 on Route 2: "IVYSAUR hacked away with CUT!" stays 17 frames
    # past the A that closes it, the video's box gone at 474,004 -- the
    # judge forgave the 17 frames, and sync was lost 50 frames later where
    # the player walked. The A pressed 16 frames sooner plays on, but its
    # start was 66 frames before the loss and the screen kept that group's
    # likeliest one or two there.
    from scripts.edits import screened

    n, lost, went_off = 1200, 900, 851
    masks = np.zeros(n, np.int64)
    masks[850:855] |= 1 << A
    for t in range(600, 840, 12):                       # other presses: many edits
        masks[t:t + 4] |= 1 << UP
        masks[t + 6:t + 8] |= 1 << A
    held_p, onset_p = _probs(n)
    held_p[800:850, A] = 0.05                           # the IDM read no A there
    without = {c.what for c in screened(masks, held_p, onset_p, lost, 300, None, 60)}
    assert "start a 850->834" not in without
    kept = {c.what for c in screened(masks, held_p, onset_p, lost, 300, None, 60, went_off=went_off)}
    for d in (1, 2, 4, 8, 16, 32):
        assert f"start a 850->{850 - d}" in kept and f"end a 855->{855 + d}" in kept
    assert without <= kept


def test_a_direction_the_idm_reads_held_in_a_menu_is_tapped_in_a_rhythm():
    # 474,881 in Diglett's Cave: the bag's cursor goes up a row every 16-26
    # frames, and the IDM reads UP held at 0.8-0.97 for 200 frames; the
    # labels held DOWN, LEFT and SELECT there. All released and UP tapped
    # every 24 frames from 474,835 plays to 474,957.
    from scripts.edits import screened

    n, lost = 1200, 900
    masks = np.zeros(n, np.int64)
    masks[700:960] |= 1 << DOWN
    held_p, onset_p = _probs(n, 0.1)
    held_p[700:1000, UP] = 0.9
    found = {c.what: c for c in candidates(masks, held_p, onset_p, lost, 300)}
    train = found["taps up 835x128/24"]
    edited = train.masks
    ups = [t for t in range(835, 835 + 128) if edited[t] >> UP & 1]
    assert ups[0] == 835 and ups[TAP_FRAMES] == 835 + 24 and len(ups) == 6 * TAP_FRAMES
    assert not (edited[835:835 + 128] & ~(1 << UP)).any()            # all else released
    assert (edited[:835] == masks[:835]).all() and (edited[963:] == masks[963:]).all()
    kept = {c.what for c in screened(masks, held_p, onset_p, lost, 300, None, 40)}
    assert "taps up 835x128/24" in kept
    # Where the labels hold it as the IDM reads it -- walking -- no train.
    masks[700:960] = 1 << UP
    assert not [c for c in candidates(masks, held_p, onset_p, lost, 300) if c.what.startswith("taps ")]


def test_a_gap_between_two_holds_of_a_direction_is_bridged():
    # 478,516 in the Underground Path, walking up a corridor whose floor
    # repeats: the labels' UP broke off for 22 frames (478,271-478,293), a
    # DOWN in the gap, and the emulator fell a tile behind, which showed
    # only at the stairs 220 frames on. UP held through it, the DOWN
    # dropped, plays on.
    from scripts.edits import screened

    n, lost = 1200, 1000
    masks = np.zeros(n, np.int64)
    masks[600:771] |= 1 << UP
    masks[773:777] |= 1 << DOWN
    masks[793:1100] |= 1 << UP
    held_p, onset_p = _probs(n, 0.1)
    found = {c.what: c for c in candidates(masks, held_p, onset_p, lost, 300)}
    bridge = found["bridge up 771-793"]
    assert (bridge.masks[771:793] == 1 << UP).all()
    assert (bridge.masks[:771] == masks[:771]).all() and (bridge.masks[793:] == masks[793:]).all()
    assert "bridge up 771-793" in {c.what for c in screened(masks, held_p, onset_p, lost, 300, None, 40)}
    masks[793:1100] &= ~(1 << UP)
    masks[850:900] |= 1 << UP                          # a gap of 79: two walks, not one
    assert not [c for c in candidates(masks, held_p, onset_p, lost, 300) if c.what.startswith("bridge ")]


def test_a_press_broken_in_pieces_is_dropped_whole():
    # 1,115,312 in the party menu: the video's cursor went two rows down;
    # the labels held B with the DOWN in two pieces (1,115,311-1,115,320 and
    # 1,115,324-1,115,329), either one cancelling the menu, so neither
    # dropped alone played on. Every piece dropped at once, one edit.
    from scripts.edits import screened

    b = BUTTONS.index("b")
    n, lost = 1200, 1000
    masks = np.zeros(n, np.int64)
    masks[990:1006] |= 1 << DOWN
    masks[990:999] |= 1 << b
    masks[1003:1008] |= 1 << b
    held_p, onset_p = _probs(n, 0.1)
    found = {c.what: c for c in candidates(masks, held_p, onset_p, lost, 300)}
    whole = found["drop pieces b 990-1008"]
    assert not (whole.masks >> b & 1).any()
    assert (whole.masks == masks & ~(1 << b)).all()
    assert "drop pieces b 990-1008" in {c.what for c in screened(masks, held_p, onset_p, lost, 300, None, 40)}
    masks[1003:1008] &= ~(1 << b)
    masks[1040:1045] |= 1 << b                      # a gap of 41: two presses, not one
    assert not [c for c in candidates(masks, held_p, onset_p, lost, 300) if c.what.startswith("drop pieces ")]


def test_the_first_or_last_pieces_of_a_broken_press_are_dropped_alone():
    # 1,127,675 in the party menu: the labels' B in two pieces under the
    # DOWN (1,127,675-1,127,680 and 1,127,685-1,127,690), then the video's
    # own Bs closing the SURF menu and the party (1,127,719 and 1,127,739),
    # each under BRIDGE frames from the next: dropping the whole chain drops
    # those too. The first pieces alone, and the last alone, are edits.
    b = BUTTONS.index("b")
    n, lost = 1200, 1070
    masks = np.zeros(n, np.int64)
    for s, e in ((1000, 1005), (1010, 1015), (1044, 1051), (1064, 1069)):
        masks[s:e] |= 1 << b
    held_p, onset_p = _probs(n, 0.1)
    found = {c.what: c for c in candidates(masks, held_p, onset_p, lost, 300)}
    assert "drop pieces b 1000-1069" in found
    first = found["drop pieces b 1000-1015"]
    assert not (first.masks[1000:1015] >> b & 1).any()
    assert (first.masks[1044:1069] == masks[1044:1069]).all()
    assert "drop pieces b 1044-1069" in found
    assert "drop pieces b 1010-1051" not in found      # inner runs: too many


def test_a_directions_presses_in_pieces_are_flipped_whole():
    # 1,117,372 in the bag: the video's cursor went seven items down to
    # POKe FLUTE; the labels read UP in six pieces (LEFTs between), the
    # cursor never moving. Every piece turned DOWN at once, one edit.
    from scripts.edits import screened

    n, lost = 1400, 1000
    masks = np.zeros(n, np.int64)
    for s, e in ((970, 975), (1001, 1003), (1008, 1018), (1040, 1061), (1072, 1091)):
        masks[s:e] |= 1 << UP
    masks[975:1001] |= 1 << BUTTONS.index("left")
    held_p, onset_p = _probs(n, 0.1)
    found = {c.what: c for c in candidates(masks, held_p, onset_p, lost, 300)}
    flip = found["flip up 970-1091"]
    assert not (flip.masks >> UP & 1).any()
    assert ((flip.masks >> DOWN & 1) == (masks >> UP & 1)).all()
    assert ((flip.masks & ~(1 << DOWN)) == (masks & ~(1 << UP))).all()
    assert "flip up 970-1091" in {c.what for c in screened(masks, held_p, onset_p, lost, 300, None, 40)}
    masks[1040:1100] = 0
    masks[1140:1150] |= 1 << UP                     # a gap of 122: another press, not a piece
    assert "flip up 970-1018" in {c.what for c in candidates(masks, held_p, onset_p, lost, 300)}
    assert not [c for c in candidates(masks, held_p, onset_p, lost, 300)
                if c.what.startswith("flip up") and c.what.endswith("-1150")]


def test_a_turn_and_an_a_where_the_player_stands_are_one_edit():
    # 536,717 in a house: the video's player turns LEFT to the POKéMON
    # beside them and talks to it; the labels have neither. The turn alone
    # changes a sprite, the A alone talks to nothing: neither plays on
    # alone. The tap and the A after it, as one edit, where no direction
    # and no A is held up to the loss.
    from scripts.edits import TALK_BEFORE, TALK_GAPS, screened

    left = BUTTONS.index("left")
    n, lost = 1200, 1000
    masks = np.zeros(n, np.int64)
    masks[900:960] |= 1 << UP
    held_p, onset_p = _probs(n, 0.1)
    found = {c.what: c for c in candidates(masks, held_p, onset_p, lost, 300)}
    gap = TALK_GAPS[0]
    talk = found[f"talk left 970/{gap}"]
    assert (talk.masks[970:970 + TAP_FRAMES] == 1 << left).all()
    assert (talk.masks[970 + gap:970 + gap + TAP_FRAMES] == 1 << A).all()
    assert (talk.masks[:970] == masks[:970]).all()
    assert not [w for w in found if w.startswith("talk ") and int(w.split()[2].split("/")[0]) < 960]
    assert all(lost - TALK_BEFORE <= int(w.split()[2].split("/")[0]) for w in found if w.startswith("talk "))
    assert f"talk left 970/{gap}" in {c.what for c in screened(masks, held_p, onset_p, lost, 300, None, 40)}


def test_a_turn_and_an_a_where_an_a_is_held_let_it_go_first():
    # 663,672 in the party menu: the video's player tapped DOWN to IVYSAUR
    # and A on it; the edit before held A on through the loss. The tap and
    # the A after it, the A held from the tap to the loss let go.
    from scripts.edits import TALK_GAPS

    down = BUTTONS.index("down")
    n, lost = 1200, 1000
    masks = np.zeros(n, np.int64)
    masks[900:1100] |= 1 << A
    held_p, onset_p = _probs(n, 0.1)
    found = {c.what: c for c in candidates(masks, held_p, onset_p, lost, 300)}
    gap = TALK_GAPS[1]
    talk = found[f"talk down 980/{gap}"]
    assert (talk.masks[980:980 + TAP_FRAMES] == 1 << down).all()
    assert (talk.masks[980 + TAP_FRAMES:980 + gap] == 0).all()
    assert (talk.masks[980 + gap:980 + gap + TAP_FRAMES] == 1 << A).all()
    assert (talk.masks[:980] == masks[:980]).all()
    assert (talk.masks[lost:] == masks[lost:]).all()


def test_a_turn_and_an_a_where_a_direction_is_held_through_the_loss_let_it_go_first():
    # 856,975 in the bag: DOWN read held from 856,928 on, through USE/TOSS
    # opening; the video's player let go, tapped DOWN to TOSS and pressed A.
    # The DOWN let go alone is nearer by a cursor, too little to be kept;
    # the A alone uses the item. The held direction let go from 2 frames
    # before the tap to the loss, the tap and the A after it.
    from scripts.edits import TALK_GAPS, screened

    down = BUTTONS.index("down")
    n, lost = 1200, 1000
    masks = np.zeros(n, np.int64)
    masks[900:1100] |= 1 << DOWN
    held_p, onset_p = _probs(n, 0.1)
    found = {c.what: c for c in candidates(masks, held_p, onset_p, lost, 300)}
    gap = TALK_GAPS[0]
    talk = found[f"talk down 980/{gap}"]
    assert (talk.masks[978:980] == 0).all()
    assert (talk.masks[980:980 + TAP_FRAMES] == 1 << down).all()
    assert (talk.masks[980 + TAP_FRAMES:980 + gap] == 0).all()
    assert (talk.masks[980 + gap:980 + gap + TAP_FRAMES] == 1 << A).all()
    assert (talk.masks[980 + gap + TAP_FRAMES:lost] == 0).all()
    assert (talk.masks[:978] == masks[:978]).all() and (talk.masks[lost:] == masks[lost:]).all()
    assert f"talk down 980/{gap}" in {c.what for c in screened(masks, held_p, onset_p, lost, 300, None, 40)}
    # ... the other directions' taps let it go too.
    assert (found[f"talk up 980/{gap}"].masks[978:lost] >> DOWN & 1 == 0).all()


def test_a_press_start_and_end_move_by_three_frames_too():
    # 604,845: the A that closes a talk on Route 24 came 3 frames sooner in
    # the video; 2 or 4 sooner the box closes on another beat of the game's
    # 3-frame text cadence.
    from scripts.edits import candidates

    n = 400
    masks = np.zeros(n, np.int64)
    a = BUTTONS.index("a")
    masks[300:305] = 1 << a
    names = {c.what for c in candidates(masks, np.zeros((n, 8), np.float32),
                                        np.zeros((n, 8), np.float32), 320, 100)}
    assert {"start a 300->297", "start a 300->303", "end a 305->302", "end a 305->308"} <= names
