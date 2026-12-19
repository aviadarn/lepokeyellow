import numpy as np

from poke.video import Snapper
from scripts.sync_opening import Replayer, rows_from_writes, writes_from_rows

COLOURS = np.array([(0, 0, 0), (8, 8, 8), (248, 248, 0), (248, 248, 248)], np.uint8)


class _Memory(dict):
    def __init__(self, ticks):
        super().__init__()
        self.ticks, self.log = ticks, []

    def __setitem__(self, address, value):
        self.log.append((self.ticks[0], address, value))
        super().__setitem__(address, value)


class _Screen:
    ndarray = np.full((144, 160, 4), 248, np.uint8)


class _FakePyBoy:
    def __init__(self):
        self.ticks = [0]
        self.memory = _Memory(self.ticks)
        self.memory.update({0xFF43: 0, 0xFF42: 0, 0xFF40: 0xE3, 0xFF4A: 144, 0xFF4B: 7})
        self.screen = _Screen()

    def tick(self, *args):
        self.ticks[0] += 1

    def button_press(self, name):
        pass

    def button_release(self, name):
        pass

    def save_state(self, buffer):
        buffer.write(b"state")

    def load_state(self, buffer):
        pass


def _replayer(writes):
    pyboy = _FakePyBoy()
    video = np.full((20, 144, 160), 3, np.uint8)
    replayer = Replayer(pyboy, Snapper(COLOURS), video, np.zeros(20, np.int64), 0)
    replayer.writes = writes
    return replayer, pyboy


def test_writes_round_trip_through_rows():
    writes = {13008: ((0xFFD8, 0), (0xD084, 1)), 900: ((0xFFD3, 77),)}
    rows = rows_from_writes(writes)
    assert rows.dtype == np.int32 and rows.shape == (3, 3)
    assert rows[:, 0].tolist() == [900, 13008, 13008]
    assert writes_from_rows(rows) == writes
    assert writes_from_rows(np.zeros((0, 3), np.int32)) == {}


def test_a_write_applies_once_on_its_frame():
    replayer, pyboy = _replayer({3: ((0xFFD8, 7),)})
    for _ in range(6):
        replayer.step()
    assert pyboy.memory.log == [(3, 0xFFD8, 7)]     # before the tick that draws frame 3


def test_a_write_before_the_snapshot_is_not_replayed():
    replayer, pyboy = _replayer({3: ((0xFFD8, 7),)})
    for _ in range(5):
        replayer.step()
    snapshot = replayer.save()
    pyboy.memory.log.clear()
    replayer.load(snapshot)
    for _ in range(4):
        replayer.step()
    assert pyboy.memory.log == []


def test_a_shift_skips_the_video_frames_the_capture_took_longer_over():
    # 119,023: the video's game took 7 frames longer than PyBoy's from the A
    # on DOUBLE KICK to ONIX's SCREECH, which shakes the screen. A SHIFT on a
    # frame moves the replay that many video frames on; the frames it skips
    # write nothing, and SHIFT itself is no address.
    from scripts.sync_opening import SHIFT

    replayer, pyboy = _replayer({3: ((SHIFT, 4),), 5: ((0xFFD8, 1),), 8: ((0xFFD8, 2),)})
    seen = [replayer.step() for _ in range(5)]
    assert [None if s is None else s[0] for s in seen] == [None, None, 2, 7, 8]
    assert replayer.offset == 4
    assert pyboy.memory.log == [(4, 0xFFD8, 2)]


def test_a_negative_shift_plays_the_frames_the_capture_dropped():
    # 194,838: the video's NIDORINA shows 6 frames before PyBoy's, the
    # frames between dropped from the capture. A negative SHIFT on a frame
    # ticks that many frames more before it, the buttons held as they are;
    # the replay stays on the video frame, and its writes apply once.
    from scripts.sync_opening import SHIFT

    replayer, pyboy = _replayer({3: ((SHIFT, -4), (0xFFD8, 1)), 5: ((0xFFD8, 2),)})
    pressed = []
    pyboy.button_press = lambda name: pressed.append((pyboy.ticks[0], name))
    replayer.masks[1] = replayer.masks[3] = 1 << 4          # A on 1 (held to 2), and on 3
    replayer.masks[2] = 1 << 4
    seen = [replayer.step() for _ in range(6)]
    assert [None if s is None else s[0] for s in seen] == [None, None, 2, 3, 4, 5]
    assert replayer.offset == -4
    assert pyboy.memory.log == [(7, 0xFFD8, 1), (9, 0xFFD8, 2)]
    assert pressed == [(1, "a")]                             # held through, no new press


class _MidRandom(_FakePyBoy):
    """61,663: in a battle, 195 of 400 frames end with Random_ (bank 3D)
    between loading hRandomAdd and storing it back, at `pc`. A tick stores
    the value loaded before the frame ended, plus one, then returns into
    Random."""

    def __init__(self, pc):
        from types import SimpleNamespace

        super().__init__()
        dict.update(self.memory, {0xFFD3: 10, 0xFFB8: 0x3D})
        self.register_file = SimpleNamespace(PC=pc)
        self.hooks, self.loaded = {}, 10

    def hook_register(self, bank, address, callback, context):
        self.hooks[(bank, address)] = (callback, context)

    def tick(self, *args):
        from scripts.sync_opening import RANDOM_RESUME, RANDOM_WINDOWS

        super().tick()
        if self.register_file.PC in RANDOM_WINDOWS[0xFFD3]:
            dict.__setitem__(self.memory, 0xFFD3, (self.loaded + 1) & 255)
        callback, context = self.hooks.get(RANDOM_RESUME, (None, None))
        if callback:
            callback(context)
        self.loaded = self.memory[0xFFD3]


def _mid_random(pc, writes):
    pyboy = _MidRandom(pc)
    replayer = Replayer(pyboy, Snapper(COLOURS), np.full((20, 144, 160), 3, np.uint8),
                        np.zeros(20, np.int64), 0)
    replayer.writes = writes
    return replayer, pyboy


def test_a_random_write_the_frames_end_would_lose_is_made_again():
    # A write between frames, with Random_ holding the old hRandomAdd, was
    # stored over: the random tier changed nothing at 61,714.
    replayer, pyboy = _mid_random(0x67E1, {3: ((0xFFD3, 99),)})
    for _ in range(4):
        replayer.step()
    assert pyboy.memory[0xFFD3] == 99
    assert [w for w in pyboy.memory.log if w[1] == 0xFFD3] == [(3, 0xFFD3, 99), (4, 0xFFD3, 99)]


def test_a_random_write_outside_the_window_is_made_once():
    replayer, pyboy = _mid_random(0x67E4, {3: ((0xFFD3, 99),)})     # stored already
    for _ in range(4):
        replayer.step()
    assert [w for w in pyboy.memory.log if w[1] == 0xFFD3] == [(3, 0xFFD3, 99)]


def test_a_video_window_reads_only_its_frames_by_absolute_index():
    import pytest

    from scripts.sync_opening import VideoWindow, video_frames

    refs = np.repeat(np.arange(50), 2).astype(np.int32)          # 100 frames, 50 unique
    uframes = np.arange(50, dtype=np.uint8)[:, None, None] * np.ones((1, 144, 160), np.uint8)
    h5 = {"frame_ref": refs, "uframes": uframes}
    full = video_frames(h5, 0, 100)
    window = VideoWindow(h5, 60, 30)
    assert len(window) == 90
    assert np.array_equal(window[75], full[75])
    assert np.array_equal(window[62:70], full[62:70])
    with pytest.raises(IndexError):
        window[59]


def test_a_video_window_holds_each_distinct_frame_once():
    # From power-on to 300,000 the frames are 6.9 GB, the 100,593 distinct
    # ones 2.3 GB: holding both on the way, the run's 9.3 GB tripped the
    # watchdog's 8 GB at its start.
    from scripts.sync_opening import VideoWindow, video_frames

    refs = np.repeat(np.arange(50), 4).astype(np.int32)          # 200 frames, 50 distinct
    uframes = np.arange(50, dtype=np.uint8)[:, None, None] * np.ones((1, 144, 160), np.uint8)
    h5 = {"frame_ref": refs, "uframes": uframes}
    window = VideoWindow(h5, 0, 200)
    held = sum(a.nbytes for a in vars(window).values() if isinstance(a, np.ndarray))
    assert held <= uframes.nbytes + 200 * 16
    full = video_frames(h5, 0, 200)
    assert np.array_equal(window[0:200], full) and np.array_equal(window[123], full[123])


def _noisy_window(first=0, count=20):
    from scripts.sync_opening import SNAP_BAD_MAX, VideoWindow

    refs = np.arange(20, dtype=np.int32)
    uframes = np.full((20, 144, 160), 3, np.uint8)
    bad = np.zeros(20, np.float32)
    bad[8], bad[9] = 0.39, SNAP_BAD_MAX
    return VideoWindow({"frame_ref": refs, "uframes": uframes, "snap_bad": bad}, first, count)


def test_a_frame_whose_video_did_not_snap_is_not_judged():
    # 23,952: the first wild battle's flash and wipe starved the encoder, up
    # to 39 % of a frame's pixels far from every palette colour; the judge
    # forgives 2 %.
    window = _noisy_window()
    assert window.unjudged(8) and not window.unjudged(9) and not window.unjudged(7)
    replayer = Replayer(_FakePyBoy(), Snapper(COLOURS), window, np.zeros(20, np.int64), 0)
    out = [replayer.step() for _ in range(12)]
    assert out[8] == (8, None, None)
    assert out[7][:2] == (7, 1.0) and out[9][:2] == (9, 1.0)


def test_a_long_run_of_frames_the_palette_lacks_is_judged_on_the_rest():
    # 671,743: the Game Corner's slot machine, its yellow and reds in no
    # palette colour, 8.5 % of 780 video frames far from them. Judged on the
    # emulator's pixels the palette has: the emulator's lag on the bet
    # shows, and so does an emulator that left the machine (a B played on
    # unjudged). A flash, a few frames, is not judged, nor a run before
    # OFF_PALETTE_FROM.
    from scripts.sync_opening import LONG_UNJUDGED, OFF_PALETTE_FROM, VideoWindow

    def played(first, run, magenta_rows, grey=False):
        n = 40
        bad = np.zeros(first + n + LONG_UNJUDGED, np.float32)
        bad[first + 8 - run + 1:first + 9] = 0.2       # a run ending at frame first + 8
        window = VideoWindow({"frame_ref": np.zeros(len(bad), np.int32),
                              "uframes": np.full((1, 144, 160), 3, np.uint8),
                              "snap_bad": bad}, first - 4, n + 4)
        assert window.unjudged(first + 8)
        pyboy = _FakePyBoy()
        screen = np.full((144, 160, 4), 0 if grey else 248, np.uint8)
        screen[:magenta_rows, :, :3] = (248, 0, 248)     # far from every palette colour
        pyboy.screen = type("S", (), {"ndarray": screen})()
        replayer = Replayer(pyboy, Snapper(COLOURS), window, np.zeros(len(bad), np.int64), first)
        out = [replayer.step() for _ in range(12)]
        return next(o for o in out if o is not None and o[0] == first + 8)

    first = OFF_PALETTE_FROM + 2 * LONG_UNJUDGED
    judged = played(first, LONG_UNJUDGED, 30)           # in sync, but for the magenta
    assert judged[1] == 1.0 and judged[2] is not None
    assert played(first, LONG_UNJUDGED, 0, grey=True)[1] == 0.0   # off the machine
    assert played(first, 5, 30) == (first + 8, None, None)        # a flash
    early = OFF_PALETTE_FROM - 4 * LONG_UNJUDGED
    assert played(early, LONG_UNJUDGED, 30) == (early + 8, None, None)


def test_a_rebased_video_window_keeps_which_frames_are_not_judged():
    window = _noisy_window(5, 15)
    part = window.rebased(6, 14)
    assert len(part) == 8
    assert np.array_equal(part[0], window[6]) and np.array_equal(part[7], window[13])
    assert part.unjudged(2) and not part.unjudged(3)


def test_a_window_without_snap_figures_judges_every_frame():
    from scripts.sync_opening import VideoWindow

    refs = np.arange(10, dtype=np.int32)
    window = VideoWindow({"frame_ref": refs, "uframes": np.zeros((10, 144, 160), np.uint8)}, 0, 10)
    assert not any(window.unjudged(v) for v in range(10))


def test_colours_one_step_apart_are_one_colour_to_the_judge():
    # 44,414, the Town Map: every pixel the judge counted wrong was the
    # emulator's (8, 8, 8) against the video's (0, 0, 0).
    from scripts.sync_opening import colour_classes

    colours = np.array([(0, 0, 0), (8, 8, 8), (248, 136, 0), (248, 144, 0), (248, 152, 0),
                        (0, 168, 248), (0, 136, 248), (24, 24, 24)], np.uint8)
    same = colour_classes(colours)
    assert same[0] == same[1]
    assert same[2] == same[3] == same[4]                 # a chain of single steps
    assert same[255] == 255


def test_a_maps_palette_change_is_one_colour_to_the_judge():
    # 71,127, Viridian into Route 2: PyBoy recolours the grass at once, the
    # video's emulator tile row by tile row as it is redrawn, a few hundred
    # frames. The two greens are the same shade of two maps' palettes.
    from scripts.sync_opening import colour_classes

    colours = np.array([(128, 248, 32), (152, 248, 0), (0, 136, 248), (0, 168, 248),
                        (88, 184, 248), (0, 0, 0), (64, 64, 64)], np.uint8)
    same = colour_classes(colours)
    assert same[0] == same[1] and same[2] == same[3]     # up to 32 apart: one colour
    assert same[2] != same[4] and same[5] != same[6]     # 88 and 64 apart: two


def test_the_judge_matches_near_black_with_black():
    pyboy = _FakePyBoy()
    pyboy.screen = type("Black", (), {"ndarray": np.zeros((144, 160, 4), np.uint8)})()
    video = np.full((20, 144, 160), 1, np.uint8)          # (8, 8, 8): codec-dark black
    replayer = Replayer(pyboy, Snapper(COLOURS), video, np.zeros(20, np.int64), 0)
    out = [replayer.step() for _ in range(6)]
    assert out[4][1] == 1.0


class _Draws(_FakePyBoy):
    """Random is called from the VBlank handler every frame, and on frame 3
    from a battle's accuracy check too (its return address elsewhere)."""

    def __init__(self):
        from types import SimpleNamespace

        super().__init__()
        dict.update(self.memory, {0xFFD3: 0})
        self.register_file = SimpleNamespace(PC=0, SP=0xDFC3)
        self.hooks = {}

    def hook_register(self, bank, address, callback, context):
        self.hooks[(bank, address)] = (callback, context)

    def tick(self, *args):
        from scripts.sync_opening import ENCOUNTER_READ, RANDOM_ENTRY, VBLANK_RANDOM_RETURN

        callback, context = self.hooks[RANDOM_ENTRY]
        for caller in [VBLANK_RANDOM_RETURN] + ([0x6790] if self.ticks[0] == 3 else []):
            dict.update(self.memory, {0xDFC3: caller & 255, 0xDFC4: caller >> 8})
            callback(context)
        if self.ticks[0] == 4:                   # a step in the grass ends
            callback, context = self.hooks[ENCOUNTER_READ]
            callback(context)
        super().tick()


def test_the_frames_the_game_draws_a_random_number_are_noted():
    # 61,714: the miss the video shows was drawn at 61,663, 51 frames
    # before the loss; the VBlank handler's own call each frame is not a draw.
    pyboy = _Draws()
    replayer = Replayer(pyboy, Snapper(COLOURS), np.full((20, 144, 160), 3, np.uint8),
                        np.zeros(20, np.int64), 0)
    for _ in range(6):
        replayer.step()
    assert replayer.drawn == [3, 4]


def test_the_wild_encounter_check_is_a_draw():
    # 80,656 in Viridian Forest: the video's step in the grass ended in a
    # battle. TryDoWildEncounter reads hRandomAdd itself, calling no Random,
    # so its frame (80,644) was no draw; written just before, 25 of 256
    # values give the encounter.
    from scripts.sync_opening import ENCOUNTER_READ

    assert ENCOUNTER_READ == (0x04, 0x788F)


def test_the_replayer_counts_an_hp_bar_filled_otherwise_as_text():
    from scripts.sync_opening import TEXT_LIMIT

    def bar(frame, fill):
        frame[18, 32:80] = frame[21, 32:80] = 0
        frame[19:21, 31] = frame[19:21, 80] = 0
        frame[19:21, 32:32 + fill] = 2
        return frame

    pyboy = _FakePyBoy()
    rgba = np.full((144, 160, 4), 255, np.uint8)
    rgba[..., :3] = COLOURS[bar(np.full((144, 160), 3, np.uint8), 13)]
    pyboy.screen = type("Battle", (), {"ndarray": rgba})()
    video = np.stack([bar(np.full((144, 160), 3, np.uint8), 8)] * 40)
    replayer = Replayer(pyboy, Snapper(COLOURS), video, np.zeros(40, np.int64), 0)
    out = [replayer.step() for _ in range(20)]
    assert out[15][1] >= 0.98 and out[15][2] < TEXT_LIMIT       # before HP_BARS_FROM
    replayer = Replayer(pyboy, Snapper(COLOURS), video, np.zeros(40, np.int64), 0)
    replayer.bars_from = 0
    out = [replayer.step() for _ in range(20)]
    assert out[15][1] >= 0.98 and out[15][2] >= TEXT_LIMIT


def test_the_replayer_counts_a_boulder_the_video_does_not_show_as_text():
    # 1,338,872: a boulder's box under the share's slack (see
    # boulder_mismatch), judged from BOULDERS_FROM on.
    from scripts.sync_opening import BOULDERS_FROM, TEXT_LIMIT

    assert BOULDERS_FROM <= 1_338_872
    pyboy = _FakePyBoy()
    pyboy.memory.update({0xD4E3 + 2 * (j - 1): 0 for j in range(1, 15)})
    for j in range(1, 16):
        pyboy.memory.update({0xC100 + 16 * j: 0, 0xC102 + 16 * j: 0xFF, 0xC104 + 16 * j: 0,
                             0xC106 + 16 * j: 0})
    pyboy.memory.update({0xD4E3 + 4: 0x10, 0xC130: 4, 0xC132: 0, 0xC134: 40, 0xC136: 48})
    frame = np.full((144, 160), 3, np.uint8)
    frame[40:56, 48:64] = 2
    rgba = np.full((144, 160, 4), 255, np.uint8)
    rgba[..., :3] = COLOURS[frame]
    pyboy.screen = type("Cave", (), {"ndarray": rgba})()
    video = np.full((40, 144, 160), 3, np.uint8)
    replayer = Replayer(pyboy, Snapper(COLOURS), video, np.zeros(40, np.int64), 0)
    out = [replayer.step() for _ in range(20)]
    assert out[15][1] >= 0.98 and out[15][2] < TEXT_LIMIT       # before BOULDERS_FROM
    replayer = Replayer(pyboy, Snapper(COLOURS), video, np.zeros(40, np.int64), 0)
    replayer.boulders_from = 0
    out = [replayer.step() for _ in range(20)]
    assert out[15][1] >= 0.98 and out[15][2] >= TEXT_LIMIT


class _Reads(_FakePyBoy):
    """Random called from the VBlank handler every frame (stirring
    hRandomAdd by 7), and by the game on DRAWS -- a battle's effect, whose
    number is what Random reads back where it resumes; on frame 4 the wild
    encounter check reads hRandomAdd itself. What each draw read: `read`."""

    DRAWS = (3, 6)

    def __init__(self):
        from types import SimpleNamespace

        super().__init__()
        dict.update(self.memory, {0xFFD3: 0, 0xFFB8: 0x01})
        self.register_file = SimpleNamespace(PC=0, SP=0xDFC3)
        self.hooks, self.read = {}, []

    def hook_register(self, bank, address, callback, context):
        self.hooks[(bank, address)] = (callback, context)

    def _random(self, caller):
        from scripts.sync_opening import RANDOM_ENTRY, RANDOM_RESUME

        dict.update(self.memory, {0xDFC3: caller & 255, 0xDFC4: caller >> 8})
        self.hooks[RANDOM_ENTRY][0](None)
        dict.__setitem__(self.memory, 0xFFD3, (self.memory[0xFFD3] + 7) & 255)
        self.hooks[RANDOM_RESUME][0](None)
        return self.memory[0xFFD3]

    def tick(self, *args):
        from scripts.sync_opening import ENCOUNTER_READ, VBLANK_RANDOM_RETURN

        self._random(VBLANK_RANDOM_RETURN)
        if self.ticks[0] in self.DRAWS:
            self.read.append((self.ticks[0], self._random(0x72D5)))
        if self.ticks[0] == 4:
            self.hooks[ENCOUNTER_READ][0](None)
            self.read.append((4, self.memory[0xFFD3]))
        super().tick()


def _reads(writes):
    pyboy = _Reads()
    replayer = Replayer(pyboy, Snapper(COLOURS), np.full((20, 144, 160), 3, np.uint8),
                        np.zeros(20, np.int64), 0)
    replayer.writes = writes
    return replayer, pyboy


def test_a_draw_write_is_the_number_the_next_draw_reads():
    # 219,161: THUNDERSHOCK's paralysis is rolled at the A on "It's super
    # effective!", and the video's A came 38 frames before the labels'. A
    # write of hRandomAdd on a frame is stirred by the VBlank handler and
    # rDIV before a draw elsewhere reads it; DRAW is what the game's next
    # draw from that frame on reads, wherever the A puts it.
    from scripts.sync_opening import DRAW

    replayer, pyboy = _reads({1: ((DRAW, 42),)})
    for _ in range(8):
        replayer.step()
    assert pyboy.read[0] == (3, 42)
    assert pyboy.read[1] == (4, 49)                  # stirred on from it
    assert DRAW not in pyboy.memory
    assert replayer.reads == pyboy.read              # what each draw read, noted


def test_a_draw_write_waits_for_the_wild_encounter_check():
    from scripts.sync_opening import DRAW

    replayer, pyboy = _reads({4: ((DRAW, 9),)})
    for _ in range(8):
        replayer.step()
    assert (4, 9) in pyboy.read


def test_a_draw_write_waits_through_a_snapshot():
    from scripts.sync_opening import DRAW

    replayer, pyboy = _reads({1: ((DRAW, 42),)})
    replayer.step(), replayer.step()
    snapshot = replayer.save()
    replayer.step(), replayer.step()
    replayer.load(snapshot)
    pyboy.ticks[0], pyboy.read = 2, []
    replayer.step(), replayer.step()
    assert pyboy.read == [(3, 42)]
