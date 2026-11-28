"""The search's sets played on worker processes (`ReachPool`)."""
import numpy as np

from poke.synth import BUTTONS

A = 1 << BUTTONS.index("a")
RIGHT = 1 << BUTTONS.index("right")


class Girl:
    """2:32 as an 'emulator' the workers can build (see test_repair's
    _EnablingEdit): the A that opens the girl's text works only once RIGHT
    is no longer held. Its state is the last 6 frames of buttons, so a set
    the game shrugs off rejoins the recorded path; every 7th frame is a
    little off the video, and the bump's frames less so after a write at
    9,130; and each frame works the CPU a little."""

    def __init__(self):
        self.e, self.offset, self.masks, self.writes = 0, 0, None, {}

    def save(self):
        return self.e

    def load(self, snapshot):
        self.e = snapshot

    def state_key(self):
        return self.masks[max(self.e - 6, 0):self.e].tobytes()

    def step(self):
        v = self.e
        self.e += 1
        sum(range(200))
        m = self.masks
        bumping = bool((m[9126:9140] & RIGHT).any())
        pressed = bool((m[9136:9146] & A).any()) and not (m[9130:9136] & A).any()
        if v < 9100 or (pressed and not bumping):
            return v, 1.0 if v % 7 else 0.99, 0
        if v < 9143:
            return v, 0.999 if 9130 in self.writes else 0.985 if bumping else 0.995, 0
        return v, 0.5, None


def girls(lo, hi):
    return Girl()


N = 10_000


def _labels():
    decoded = np.zeros(N, np.int64)
    decoded[9120:9143] = RIGHT     # up to the loss: through it, `talk` fixes it in one edit
    return decoded


def _sets(decoded, lost):
    from scripts.repair_labels import patch

    tap = decoded.copy()
    tap[9122:9277] = 0
    talk = tap.copy()
    talk[9140:9143] = A
    early = decoded.copy()
    early[9140:9143] = A
    shrugged = decoded.copy()
    shrugged[8000:8003] = A
    out = []
    for edited, first, writes in ((tap, 9122, None), (talk, 9122, None), (early, 9140, None),
                                  (shrugged, 8000, None), (tap, 9122, {9130: ((0xFFD3, 1),)}),
                                  (decoded, 9000, None)):
        change, last = patch(decoded, edited)
        out.append((change, first, lost, N, last, writes, lost - 40))
    return out


def test_workers_play_each_set_as_the_search_does():
    from scripts.reach_pool import ReachPool
    from scripts.repair_labels import Search

    decoded = _labels()
    search = Search(Girl(), 0, N)
    lost = search.base(decoded, 0)
    assert lost == 9143
    tasks = _sets(decoded, lost)
    here = search.reaches(decoded, tasks)
    assert len(set(here)) >= 4 and here[4] != here[0]     # the write tells
    assert here[3][0] == lost                              # the shrugged one rejoins
    played = search.played
    with ReachPool(girls, workers=2) as pool:
        search.pool = pool
        assert search.reaches(decoded, tasks) == here
    assert search.played > played


def test_the_beam_on_workers_takes_the_set_it_takes_in_process():
    from scripts.reach_pool import ReachPool
    from scripts.repair_labels import MARGIN, Search, beam

    decoded = _labels()
    onset = np.zeros((N, 8), np.float32)
    onset[9140, BUTTONS.index("a")] = 0.3
    held = np.full((N, 8), 0.5, np.float32)
    found = []
    for workers in (0, 3):
        search = Search(Girl(), 0, N)
        lost = search.base(decoded, 0)
        with ReachPool(girls, workers=max(workers, 1)) as pool:
            search.pool = pool if workers else None
            found.append(beam(search, decoded, held, onset, lost, N))
    assert found[0].reach >= lost + MARGIN and "add a" in found[0].what
    assert (found[1].what, found[1].reach, found[1].cost) == (found[0].what, found[0].reach,
                                                              found[0].cost)


def test_the_workers_cpu_is_charged_to_the_budget():
    # As a sweep's is: the budget is CPU-s, whoever spends them.
    from scripts.reach_pool import ReachPool
    from scripts.repair_labels import Search

    decoded = _labels()
    search = Search(Girl(), 0, N, clock=lambda: 0.0)
    lost = search.base(decoded, 0)
    tasks = _sets(decoded, lost) * 8
    search.deadline = 1e-9
    with ReachPool(girls, workers=1) as pool:
        search.pool = pool
        played = search.reaches(decoded, tasks)
    assert played[0] is not None and played[-1] is None
    assert search.out_of_time()


def hidden(lo, hi):
    from tests.test_repair import _HiddenWall

    return _HiddenWall()


def test_a_small_tier_is_played_on_the_workers_as_in_process():
    # 448,048: the small tiers' replays (225 values of D742 D743 at each
    # lead) took 1,354 s of the wall's 1,500 on one core, the workers idle.
    from scripts.reach_pool import ReachPool
    from scripts.repair_labels import TILE_ANIMATION, Search, resync
    from tests.test_repair import _HiddenWall

    n = 1000
    found, charged = [], []
    for workers in (0, 2):
        search = Search(_HiddenWall(), (0, {0xFFD8: 0, 0xD084: 0}), n)
        masks = np.zeros(n, np.int64)
        lost = search.base(masks, 0)
        with ReachPool(hidden, workers=max(workers, 1)) as pool:
            search.pool = pool if workers else None
            got = resync(search, masks, lost, n, (TILE_ANIMATION,), small=True)
        found.append((got.what, got.reach, got.writes))
        charged.append(search.charged)
    assert found[0][0].startswith("write FFD8=7")
    assert found[1] == found[0]
    assert charged[0] == 0 and charged[1] > 0


def test_a_phase_that_sets_the_budget_back_keeps_the_workers_cpu():
    # The search gives a phase part of the budget and sets the whole back
    # after it (`complete`, `find`): what the workers spent in the phase is
    # spent, as a sweep's is -- not given back with the deadline. 429,431
    # took 1,500 s on 12 workers to be called stuck.
    from scripts.reach_pool import ReachPool
    from scripts.repair_labels import Search

    decoded = _labels()
    search = Search(Girl(), 0, N, clock=lambda: 0.0)
    lost = search.base(decoded, 0)
    full = 1e-9
    search.deadline = full / 2
    with ReachPool(girls, workers=1) as pool:
        search.pool = pool
        search.reaches(decoded, _sets(decoded, lost))
    search.deadline = full
    assert search.out_of_time()
