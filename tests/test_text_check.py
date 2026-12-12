import numpy as np

from scripts.sync_opening import (SYNC_SHARE, TEXT_LIMIT, _patch_sums, in_sync, match,
                                  text_classes, text_mismatch, text_mismatch_near)

# Snapper order (sorted): black, near-black ink, yellow art, white paper.
COLOURS = np.array([(0, 0, 0), (8, 8, 8), (248, 248, 0), (248, 248, 248)], np.uint8)
INK, INK2, ART, PAPER = 0, 1, 2, 3
K = ["X...X..", "X..X...", "X.X....", "XX.....", "X.X....", "X..X...", "X...X.."]
R = ["XXXX...", "X...X..", "X...X..", "XXXX...", "X.X....", "X..X...", "X...X.."]


def screen(glyph=None, colour=INK, at=(120, 40)):
    frame = np.full((144, 160), PAPER, np.uint8)
    if glyph:
        y, x = at
        for dy, row in enumerate(glyph):
            for dx, c in enumerate(row):
                if c == "X":
                    frame[y + dy, x + dx] = colour
    return frame


def test_paper_ink_and_everything_else():
    classes = text_classes(COLOURS)
    assert classes[[INK, INK2, ART, PAPER]].tolist() == [1, 1, 2, 0]
    assert classes[255] == 2          # a pixel the snap could not place is not text


def test_a_wrong_letter_is_a_mismatch_the_pixel_share_misses():
    classes = text_classes(COLOURS)
    video, emulator = screen(R), screen(K)
    assert match(emulator, video) >= SYNC_SHARE
    assert text_mismatch(emulator, video, classes) >= TEXT_LIMIT
    assert not in_sync(match(emulator, video), text_mismatch(emulator, video, classes))


def test_the_same_letter_in_another_ink_shade_matches():
    classes = text_classes(COLOURS)
    assert text_mismatch(screen(K, INK), screen(K, INK2), classes) == 0


def test_coloured_art_is_not_judged_as_text():
    # Title Pikachu's face and wandering sprites differ in colours that are
    # not paper and ink: the pixel share judges them, not the text check.
    classes = text_classes(COLOURS)
    assert text_mismatch(screen(K, ART), screen(R, ART), classes) == 0


def test_a_letter_printed_a_few_frames_early_is_timing_not_content():
    classes = text_classes(COLOURS)
    video = np.stack([screen(K) if t >= 10 else screen() for t in range(40)])
    emulator = screen(K)
    assert text_mismatch(emulator, video[5], classes) >= TEXT_LIMIT
    assert text_mismatch_near(emulator, video, 5, classes, slack=12) == 0
    assert text_mismatch_near(emulator, video, 5, classes, slack=3) >= TEXT_LIMIT
    # A wrong letter matches no frame, however far the search looks.
    assert text_mismatch_near(screen(R), video, 20, classes, slack=12) >= TEXT_LIMIT


class _ScriptedReplayer:
    """Replays nothing: step() reports the text mismatch scripted per frame."""

    def __init__(self, text):
        self.text, self.e, self.offset, self.masks = text, 0, 0, None

    def save(self):
        return 0

    def load(self, snapshot):
        self.e = snapshot

    def step(self):
        v = self.e
        self.e += 1
        return v, 1.0, int(self.text[v]) if v < len(self.text) else 0


def test_repair_search_loses_sync_on_wrong_text():
    from scripts.repair_labels import RUN, Search

    text = np.zeros(400, np.int64)
    text[50:50 + RUN] = TEXT_LIMIT           # a wrong name, on screen RUN frames
    text[200:200 + RUN - 1] = TEXT_LIMIT     # shorter than RUN: not a loss
    search = Search(_ScriptedReplayer(text), 0, 400)
    assert search.play(0, None, 400) == 50
    text[50:50 + RUN] = 0
    assert search.play(0, None, 400) == 400


def _reference_text_mismatch(a, b, classes):
    """text_mismatch as first written: the patch maximum, always computed."""
    ca, cb = classes[a], classes[b]
    judged = _patch_sums((ca == 2) | (cb == 2)) == 0
    if not judged.any():
        return 0
    return int(_patch_sums(ca != cb)[judged].max())


def _random_screen(rng):
    frame = screen()
    for _ in range(rng.integers(0, 4)):
        glyph = (K, R)[rng.integers(2)]
        colour = (INK, INK2, ART, 255)[rng.integers(4)]
        at = (int(rng.integers(0, 136)), int(rng.integers(0, 152)))
        y, x = at
        for dy, row in enumerate(glyph):
            for dx, c in enumerate(row):
                if c == "X" and y + dy < 144 and x + dx < 160:
                    frame[y + dy, x + dx] = colour
    return frame


def test_fast_text_check_agrees_with_the_full_one():
    classes = text_classes(COLOURS)
    rng = np.random.default_rng(0)
    for _ in range(200):
        a, b = _random_screen(rng), _random_screen(rng)
        assert (text_mismatch(a, b, classes) >= TEXT_LIMIT) == \
            (_reference_text_mismatch(a, b, classes) >= TEXT_LIMIT)


class _Watched:
    """A video that records which frames are read."""

    def __init__(self, frames):
        self.frames, self.read = frames, set()

    def __len__(self):
        return len(self.frames)

    def __getitem__(self, u):
        self.read.add(int(u))
        return self.frames[u]


def test_near_stops_once_every_patch_has_a_match():
    classes = text_classes(COLOURS)
    frames = np.stack([screen() for _ in range(30)])
    frames[16] = screen(K)
    video = _Watched(frames)
    assert text_mismatch_near(screen(K), video, 15, classes) == 0
    assert video.read <= {14, 15, 16}          # v, then v-1, v+1: no further


def test_letters_shown_in_other_batches_match_patch_by_patch():
    # The game copies the screen a third at a time, so the capture emulator
    # can show "K", then "K R K" where PyBoy shows "K R": no single video
    # frame equals it, but every letter matches some frame.
    classes = text_classes(COLOURS)
    one = screen(K, at=(120, 40))
    three = screen(K, at=(120, 40))
    for x, g in ((48, R), (56, K)):
        three = np.minimum(three, screen(g, at=(120, x)))
    video = np.stack([screen()] * 5 + [one] * 2 + [three] * 10)
    emulator = np.minimum(screen(K, at=(120, 40)), screen(R, at=(120, 48)))
    assert min(text_mismatch(emulator, f, classes) for f in video) >= TEXT_LIMIT
    assert text_mismatch_near(emulator, video, 6, classes) < TEXT_LIMIT


def test_a_wrong_letter_fails_patch_by_patch_too():
    classes = text_classes(COLOURS)
    video = np.stack([screen(K, at=(120, 40))] * 30)
    assert text_mismatch_near(screen(R, at=(120, 40)), video, 15, classes) >= TEXT_LIMIT


class _FakeScreen:
    def __init__(self, rgb):
        self.ndarray = np.concatenate([rgb, np.full(rgb.shape[:2] + (1,), 255, np.uint8)], -1)


class _FakePyBoy:
    def __init__(self, rgb):
        self.screen = _FakeScreen(rgb)

    def tick(self, *args):
        pass

    def button_press(self, name):
        pass

    def button_release(self, name):
        pass


def test_text_is_not_judged_when_the_share_failed():
    from poke.video import Snapper
    from scripts.sync_opening import Replayer

    snapper = Snapper(COLOURS)
    left_half = np.full((144, 160, 3), 248, np.uint8)
    left_half[:, :80] = 0                    # half black: share 0.5 against white
    video = np.stack([screen()] * 10)
    replayer = Replayer(_FakePyBoy(left_half), snapper, video, np.zeros(10, np.int64), 0)
    replayer.e = 4
    v, share, text = replayer.step()
    assert share < SYNC_SHARE and text is None
    assert not in_sync(share, text) and not in_sync(0.99, None)


def test_off_grid_text_gets_the_whole_frame_check_only():
    # Text the screen has scrolled off the tile grid splits a wrong letter
    # across tiles, each under the limit: tile-by-tile slack would pass it
    # even with the video frame-for-frame the same.
    classes = text_classes(COLOURS)
    video = np.stack([screen(K, at=(121, 43))] * 30)
    wrong = screen(R, at=(121, 43))
    assert text_mismatch_near(wrong, video, 15, classes, tiled=False) >= TEXT_LIMIT


def test_tiles_count_only_when_the_scroll_is_on_the_grid():
    from scripts.sync_opening import tile_aligned

    class Memory(dict):
        pass

    class Fake:
        def __init__(self, scx, scy, lcdc=0xE3, wy=144, wx=7):
            self.memory = Memory({0xFF43: scx, 0xFF42: scy, 0xFF40: lcdc, 0xFF4A: wy, 0xFF4B: wx})

    assert tile_aligned(Fake(0, 0)) and tile_aligned(Fake(16, 8))
    assert not tile_aligned(Fake(3, 0)) and not tile_aligned(Fake(0, 6))
    # 133,346: LEER's shake leaves the background at SCX 2, but the window
    # (WX 7, WY 0) covers the screen, and the text is on its grid.
    assert tile_aligned(Fake(2, 0, wy=0))
    assert not tile_aligned(Fake(2, 0, wy=96))                # the background shows above it
    assert not tile_aligned(Fake(2, 0, lcdc=0xC3, wy=0))      # window off


def battle(enemy=None, player=None):
    """A battle screen's HP bars, filled `enemy` and `player` pixels of 48:
    ink borders above and below, ink end caps, coloured fill."""
    frame = screen()
    for fill, (top, first, last) in ((enemy, (18, 32, 79)), (player, (74, 96, 143))):
        if fill is None:
            continue
        frame[top, first:last + 1] = frame[top + 3, first:last + 1] = INK
        frame[top + 1:top + 3, first - 1] = frame[top + 1:top + 3, last + 1] = INK
        frame[top + 1:top + 3, first:first + fill] = ART
    return frame


def test_an_hp_bar_filled_otherwise_is_a_mismatch_text_and_share_miss():
    # 127,826: WEEDLE's bar stops at 8 pixels in the video, 13 in the
    # emulator (24 damage against 21); 600 frames on, the video's faints at a
    # QUICK ATTACK the emulator's lives through.
    from scripts.sync_opening import hp_bar_mismatch, hp_bars

    classes = text_classes(COLOURS)
    video = np.stack([battle(8, 44)] * 30)
    emulator = battle(13, 44)
    assert hp_bars(emulator, classes) == (13, 44) and hp_bars(screen(), classes) == (None, None)
    assert match(emulator, video[15]) >= SYNC_SHARE
    assert text_mismatch_near(emulator, video, 15, classes) < TEXT_LIMIT
    assert hp_bar_mismatch(emulator, video, 15, classes)
    assert not hp_bar_mismatch(battle(8, 44), video, 15, classes)


def test_an_hp_bar_the_video_drains_a_few_frames_off_is_timing():
    from scripts.sync_opening import hp_bar_mismatch

    classes = text_classes(COLOURS)
    video = np.stack([battle(13, 44)] * 10 + [battle(8, 44)] * 20)
    assert not hp_bar_mismatch(battle(13, 44), video, 15, classes)     # 13 at 9, within 12
    assert hp_bar_mismatch(battle(13, 44), video, 25, classes)


def test_an_hp_bar_one_side_does_not_show_is_not_judged():
    from scripts.sync_opening import hp_bar_mismatch

    classes = text_classes(COLOURS)
    video = np.stack([battle(None, 44)] * 30)          # the enemy's box slid away
    assert not hp_bar_mismatch(battle(13, 44), video, 15, classes)


def test_a_fill_inside_the_videos_drain_is_timing():
    # 126,874: the two emulators drain a bar 3 pixels in 2 steps of 3
    # frames, each skipping a fill the other shows (the video 45, PyBoy 44).
    from scripts.sync_opening import hp_bar_mismatch

    classes = text_classes(COLOURS)
    fills = [47] * 10 + [46, 46, 46, 44, 44, 44, 43, 43, 43, 41, 41, 41] + [41] * 20
    video = np.stack([battle(f, 44) for f in fills])
    assert not hp_bar_mismatch(battle(45, 44), video, 14, classes)
    assert hp_bar_mismatch(battle(45, 44), video, 40, classes)          # the drain is over


def test_a_patch_a_sprite_covers_is_left_to_the_share():
    # 383,251: the Game Corner's gamblers are white and black, paper and
    # ink, and one the random bytes turned the other way in the video was a
    # wrong "letter"; sprites are left to the share.
    from scripts.sync_opening import unsprited

    classes = text_classes(COLOURS)
    video = screen(K, at=(64, 40))
    wrong = screen(R, at=(64, 40))
    oam = {0xFF40: 0x87}                         # objects on, 8x16
    for i in range(40):
        oam.update({0xFE00 + 4 * i: 0, 0xFE01 + 4 * i: 0})
    assert text_mismatch(unsprited(wrong, oam), video, classes) >= TEXT_LIMIT    # none shown
    oam.update({0xFE00: 64 + 16, 0xFE01: 40 + 8})                                # one over it
    assert text_mismatch(unsprited(wrong, oam), video, classes) < TEXT_LIMIT
    oam[0xFF40] = 0x85                                                           # objects off
    assert text_mismatch(unsprited(wrong, oam), video, classes) >= TEXT_LIMIT


def _waves():
    # Art that changes across x, so a row shifted sideways no longer matches.
    frame = np.full((144, 160), PAPER, np.uint8)
    frame[:, ::5] = ART
    frame[:, 2::7] = INK
    wavy = frame.copy()
    for y in range(144):
        wavy[y] = np.roll(frame[y], int(round(4 * np.sin(y / 6))))
    return frame, wavy


def test_rows_shifted_sideways_match_row_by_row():
    # 959,587: PSYWAVE's wavy screen, each line scrolled its own way; the
    # video's ran ~100 frames longer than PyBoy's.
    from scripts.sync_opening import rows_shifted

    frame, wavy = _waves()
    assert match(frame, wavy) < SYNC_SHARE
    assert rows_shifted(frame, wavy, 8) >= SYNC_SHARE
    other = frame.copy()
    other[60:100, 40:100] = INK                  # something else on the screen
    assert rows_shifted(other, wavy, 8) < SYNC_SHARE


class _BattlePyBoy(_FakePyBoy):
    def __init__(self, rgb, battle):
        super().__init__(rgb)
        # Yellow's wIsInBattle; the byte after it (wPartyGainExpFlags) stays
        # set on the overworld after a battle.
        self.memory = {0xD056: battle, 0xD057: 1}


def test_a_battles_wavy_screen_is_judged_row_by_row_and_only_a_battles():
    from poke.video import Snapper
    from scripts.sync_opening import Replayer

    frame, wavy = _waves()
    rgb = COLOURS[frame]
    video = np.stack([wavy] * 30)
    for battle, synced in ((1, True), (0, False)):
        replayer = Replayer(_BattlePyBoy(rgb, battle), Snapper(COLOURS), video,
                            np.zeros(30, np.int64), 0)
        replayer.e = 15
        v, share, text = replayer.step()
        assert in_sync(share, text) == synced


def _boulder_memory(k=3, y=40, x=48, movement=0x10, image=0):
    """A map whose sprite k is a boulder (movement byte 2 BOULDER in
    wMapSpriteData) drawn at screen pixel y, x (wSpriteStateData1)."""
    memory = {0xD4E3 + 2 * (j - 1): 0 for j in range(1, 15)}
    for j in range(1, 16):
        memory.update({0xC100 + 16 * j: 0, 0xC102 + 16 * j: 0xFF, 0xC104 + 16 * j: 0, 0xC106 + 16 * j: 0})
    memory[0xD4E3 + 2 * (k - 1)] = movement
    memory.update({0xC100 + 16 * k: 4, 0xC102 + 16 * k: image, 0xC104 + 16 * k: y, 0xC106 + 16 * k: x})
    return memory


def _boulder_at(y, x):
    """A boulder's box at screen pixel y, x: half its pixels art, as a
    sprite's mix of shades and the floor showing through."""
    frame = screen()
    rows, cols = np.mgrid[0:144, 0:160]
    box = (rows >= y) & (rows < y + 16) & (cols >= x) & (cols < x + 16) & ((rows + cols) % 2 == 0)
    frame[box] = ART
    return frame


def test_a_boulder_the_video_does_not_show_where_the_emulator_has_it_is_a_mismatch():
    # 1,338,872 in Victory Road: the labels let go of UP before the video's
    # second push; the emulator's boulder stayed a tile short of the
    # video's. Its 16x16 box is under 1 % of the screen, under the share's
    # slack, and the replay stayed "in sync" 1,450 frames, to 1,340,329.
    from scripts.sync_opening import boulder_mismatch

    classes = lambda frames: (lambda u: frames[u])
    emulator = _boulder_at(40, 48)
    elsewhere = np.stack([_boulder_at(24, 48)] * 30)
    assert match(emulator, elsewhere[15]) >= SYNC_SHARE
    assert boulder_mismatch(emulator, classes(elsewhere), 15, _boulder_memory())
    assert not boulder_mismatch(emulator, classes(np.stack([emulator] * 30)), 15, _boulder_memory())


def test_a_boulder_the_video_moves_a_frame_or_two_off_is_timing():
    from scripts.sync_opening import boulder_mismatch

    video = np.stack([_boulder_at(24, 48)] * 17 + [_boulder_at(40, 48)] * 13)
    assert not boulder_mismatch(_boulder_at(40, 48), lambda u: video[u], 15, _boulder_memory())
    assert boulder_mismatch(_boulder_at(40, 48), lambda u: video[u], 14, _boulder_memory())


def test_only_a_shown_boulder_mostly_on_screen_is_judged():
    from scripts.sync_opening import boulder_mismatch

    video = np.stack([screen()] * 30)
    frame = _boulder_at(40, 48)
    assert not boulder_mismatch(frame, lambda u: video[u], 15, _boulder_memory(movement=0xFF))
    assert not boulder_mismatch(frame, lambda u: video[u], 15, _boulder_memory(image=0xFF))
    assert not boulder_mismatch(_boulder_at(-12, 48), lambda u: video[u], 15, _boulder_memory(y=256 - 12))
    assert boulder_mismatch(_boulder_at(-4, 48), lambda u: video[u], 15, _boulder_memory(y=256 - 4))
    assert not boulder_mismatch(frame, lambda u: video[u], 15, {})        # no such bytes: no map
