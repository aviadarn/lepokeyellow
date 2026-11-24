"""A search's sets played on worker processes, each with its own emulator.

The beam replays each round's sets one after another -- hundreds of them,
each from the snapshot before its first edit to where it loses sync or
HORIZON frames past the loss -- on one core: at 428,326 one edit took 873
CPU-s. `ReachPool` plays them on workers. Each is handed the search's
bookkeeping near the loss (the snapshots the sets start from, the recorded
path's state digests, costs and frames out of sync) and plays each set with
the search's own `reach`, so a set's reach and nearness are what the search
would have found playing it itself. The sets go as changes to the labels
(`patch`), the bookkeeping once a batch as a file the workers read.
"""
from __future__ import annotations

import os
import pickle
import shutil
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from multiprocessing import get_context
from pathlib import Path

import numpy as np

BACK, AHEAD = 2048, 4096    # video frames a worker's window holds before / past what a batch needs
EDGE = 64                   # ... and at least, around it: the offset tracker's and text check's slack
CHUNKS = 3                  # chunks of a batch per worker: the slow ones even out
KEEP = 3                    # batch files kept: a chunk still running reads its own


class VideoReplayers:
    """Replayers on video frames [lo, hi) of the video file at `video`, each
    on a new emulator: what a worker plays its sets on."""

    def __init__(self, video: str):
        self.video = str(Path(video).resolve())

    def __call__(self, lo: int, hi: int):
        import h5py

        from poke.video import Snapper
        from scripts.sync_opening import Replayer, VideoWindow, boot

        with h5py.File(self.video, "r") as h5:
            snapper = Snapper(h5["colours"][:])
            window = VideoWindow(h5, lo, hi - lo)
        return Replayer(boot(), snapper, window, np.zeros(0, np.int64), 0)


_worker: dict = {}


def _start(factory) -> None:
    _worker.update(factory=factory, version=None, context=None, replayer=None, covers=(0, -1))


def _play(job) -> tuple[list, float, int]:
    """A chunk's sets played: their (reach, last_cost, last_before,
    last_off), the CPU-s it took and the frames it played."""
    from scripts.repair_labels import Search

    path, version, chunk = job
    began = time.process_time()
    w = _worker
    if w["version"] != version:
        with open(path, "rb") as f:
            w["context"], w["version"] = pickle.load(f), version
    c = w["context"]
    lo, hi = c["need"]
    if w["replayer"] is None or not (w["covers"][0] <= lo and hi <= w["covers"][1]):
        old = getattr(w["replayer"], "pyboy", None)
        if old is not None:
            old.stop(save=False)
        w["covers"] = (max(lo - BACK, 0), hi + AHEAD)
        w["replayer"] = w["factory"](*w["covers"])
    search = Search(w["replayer"], c["snapshots"][0][1], c["limit"], c["run"], c["judge_from"])
    search.snapshots, search.keys = c["snapshots"], c["keys"]
    search.base_cost, search.unsynced, search.writes = c["base_cost"], c["unsynced"], c["writes"]
    base, out = c["base"], []
    for (at, values), first, lost, cap, last, writes, cost_from in chunk:
        kept = base[at:at + len(values)].copy()
        base[at:at + len(values)] = values
        try:
            reach = search.reach(base, first, lost, cap, last, writes, cost_from)
        finally:
            base[at:at + len(values)] = kept
        out.append((reach, search.last_cost, search.last_before, search.last_off))
    return out, time.process_time() - began, search.played


class ReachPool:
    """`workers` processes playing a search's sets (`Search.reaches`), each
    on a replayer `factory(lo, hi)` makes for video frames [lo, hi)."""

    def __init__(self, factory, workers: int):
        self.factory, self.workers = factory, workers
        self._executor = None
        self._dir = tempfile.mkdtemp(prefix="reach-")
        self._version = 0
        self._broken = False

    def __enter__(self) -> "ReachPool":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def close(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=True, cancel_futures=True)
            self._executor = None
        shutil.rmtree(self._dir, ignore_errors=True)

    def _pool(self) -> ProcessPoolExecutor:
        if self._executor is None:
            self._executor = ProcessPoolExecutor(self.workers, mp_context=get_context("spawn"),
                                                 initializer=_start, initargs=(self.factory,))
        return self._executor

    def _context(self, search, base: np.ndarray, tasks: list) -> dict:
        """What the workers need of `search` to play `tasks` as it would:
        the snapshots they start from, and the recorded path from the
        earliest frame any of them looks back to (the run out of sync a
        snapshot is in, the cost from `cost_from`) on."""
        from scripts.repair_labels import COST_SPAN, latest

        starts = {}
        for _, first, lost, *_ in tasks:
            snapshot = latest(search.snapshots, min(first, lost))
            starts[snapshot[0]] = snapshot
        lo = min([min(starts) - 4 * search.run - 2]
                 + [t[1] for t in tasks]
                 + [t[2] - COST_SPAN if t[6] is None else t[6] for t in tasks])
        return {"base": base, "snapshots": [starts[f] for f in sorted(starts)],
                "keys": {v: k for v, k in search.keys.items() if v >= lo},
                "base_cost": {v: c for v, c in search.base_cost.items() if v >= lo},
                "unsynced": {v for v in search.unsynced if v >= lo},
                "writes": search.writes, "limit": search.limit, "run": search.run,
                "judge_from": search.judge_from,
                "need": (max(min(starts) - EDGE, 0), max(t[3] for t in tasks) + EDGE)}

    def reaches(self, search, base: np.ndarray, tasks: list) -> list:
        """`Search.reaches` on the workers: their CPU-s are charged to the
        search's budget, as a sweep's are, and once it is spent the sets
        not yet played are None."""
        if not tasks:
            return []
        if self._broken:
            pool, search.pool = search.pool, None
            try:
                return search.reaches(base, tasks)
            finally:
                search.pool = pool
        out: list = [None] * len(tasks)
        if search.out_of_time():
            return out
        self._version += 1
        path = os.path.join(self._dir, f"{self._version}.pkl")
        with open(path, "wb") as f:
            pickle.dump(self._context(search, base, tasks), f, protocol=pickle.HIGHEST_PROTOCOL)
        old = os.path.join(self._dir, f"{self._version - KEEP}.pkl")
        if os.path.exists(old):
            os.remove(old)
        size = max(1, -(-len(tasks) // (self.workers * CHUNKS)))
        try:
            pool = self._pool()
            futures = [pool.submit(_play, (path, self._version, tasks[i:i + size]))
                       for i in range(0, len(tasks), size)]
        except BrokenProcessPool:
            futures = None
        try:
            for i, future in enumerate(futures or ()):
                got, cpu, played = future.result()
                if search.deadline is not None:
                    search.deadline -= cpu
                search.played += played
                out[i * size:i * size + len(got)] = got
                if search.out_of_time():
                    break
        except BrokenProcessPool:
            futures = None
        finally:
            for future in futures or ():
                future.cancel()
        if futures is None:
            # A worker died (an emulator crashed): the sets are played here
            # from now on, as before there were workers.
            print("reach pool broke: the beam plays its sets in-process from here", flush=True)
            self._broken = True
            if self._executor is not None:
                self._executor.shutdown(wait=False, cancel_futures=True)
                self._executor = None
            return self.reaches(search, base, tasks)
        return out
