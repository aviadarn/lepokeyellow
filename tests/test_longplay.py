"""The longplay replay that saves real game states (poke/longplay.py)."""

from pathlib import Path

import h5py
import numpy as np
import pytest

from poke.games import resolve
from poke.profile import ROM

VIDEO, LABELS = Path("data/longplay/video.h5"), Path("data/longplay/labels.h5")
needs_longplay = pytest.mark.skipif(not (VIDEO.exists() and LABELS.exists() and Path(ROM).exists()),
                                    reason="needs the longplay video, its labels and the ROM")


@needs_longplay
def test_rolling_video_matches_video_window_across_window_edges():
    from poke.longplay import RollingVideo
    from scripts.sync_opening import VideoWindow

    with h5py.File(VIDEO) as h5:
        whole = VideoWindow(h5, 0, 5000)
        rolling = RollingVideo(h5, window=700, margin=16)
        assert len(rolling) == len(h5["frame_ref"])
        for v in list(range(0, 5000, 97)) + [699, 700, 701, 1400, 1399]:
            assert np.array_equal(rolling[v], whole[v]), v
            assert rolling.unjudged(v) == whole.unjudged(v)
            assert rolling.off_palette(v) == whole.off_palette(v)
        assert np.array_equal(rolling[690:712], whole[690:712])
        assert np.array_equal(rolling[3:9], whole[3:9])     # back before the window


def _replayers(frames, masks):
    from poke.video import Snapper
    from scripts.sync_opening import Replayer, VideoWindow, align, boot, writes_from_rows

    with h5py.File(VIDEO) as h5, h5py.File(LABELS) as labels:
        snapper = Snapper(h5["colours"][:])
        writes = writes_from_rows(labels["state_writes"][:])
        offset, _ = align(h5, snapper)
        video = VideoWindow(h5, 0, frames + 8)

    def make():
        rep = Replayer(boot(), snapper, video, masks.copy(), offset)
        rep.writes = writes
        return rep
    return make, writes


def _masks(frames):
    with h5py.File(LABELS) as labels:
        return labels["buttons_repaired"][:frames + 8].astype(np.int64)


@needs_longplay
@pytest.mark.parametrize("broken", [False, True])
def test_replay_loses_sync_where_search_play_does(broken):
    from poke.longplay import replay
    from scripts.repair_labels import RUN, Search

    frames = 9000
    masks = _masks(frames)
    if broken:
        masks[7000:] = 0
        masks[7000::12] = 1 << 6      # START, again and again: the replay must lose sync
    make, writes = _replayers(frames, masks)
    rep = make()
    search = Search(rep, rep.save(), frames, RUN, 150)
    search.writes = writes
    expected = search.play(rep.save(), masks, frames)
    seen = []
    got = replay(make(), frames, judge_from=150, on_frame=lambda v, share, text: seen.append(v))
    assert got == expected
    assert (got < frames) == broken
    assert seen and seen[-1] <= frames


@needs_longplay
def test_probe_memory_matches_the_collectors_probe():
    from poke.dreamer import probe
    from poke.env import PokeEnv
    from poke.longplay import MemoryView, probe_ram

    env = PokeEnv(ROM, "states/cgb/pikachu.state", color=True) if Path(
        "states/cgb/pikachu.state").exists() else None
    if env is None:
        pytest.skip("needs states/cgb/pikachu.state")
    try:
        env.reset()
        want = probe(env)
        got = probe_ram(MemoryView(env.pyboy, resolve(ROM)))
    finally:
        env.close()
    assert set(got) == set(want) - {"obs"}
    for key, value in got.items():
        assert np.array_equal(np.asarray(value), np.asarray(want[key])), key


@needs_longplay
def test_saved_state_reloads_to_the_same_next_frame():
    """A state the pass saves, loaded into another emulator, plays the next
    frame exactly as the replay does (PyBoy states have lost the input latch
    before): what `StateSaver` checks on every state it keeps."""
    from poke.longplay import StateSaver, replay
    from scripts.sync_opening import boot

    frames = 2400
    make, _ = _replayers(frames, _masks(frames))
    live, checker = make(), make()
    saver = StateSaver(live, checker, every=600, first=600)
    reach = replay(live, frames, judge_from=150, on_frame=saver.on_frame)
    assert reach == frames
    assert [row["mark"] for row in saver.rows] == [600, 1200, 1800]
    for row in saver.rows:
        assert row["video_frame"] >= row["mark"] and row["in_sync"]
        assert row["reload_ok"], row
        assert len(row["blob"]) > 1000
    # The blob is a plain PyBoy state: a fresh emulator loads it.
    fresh = boot()
    import io
    fresh.load_state(io.BytesIO(saver.rows[0]["blob"]))
    fresh.stop(save=False)
