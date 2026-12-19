"""Replay a verified longplay once and keep real game states along it.

From power-on, the labels (`buttons_repaired` and the recorded state writes)
are replayed exactly as scripts/repair_labels.py verified them, the video read
in a sliding window (poke/longplay.py). On the way:

  * a save state every `--every` video frames, at the first judged frame in
    sync with the video at or after each mark, each checked to reload (another
    emulator loaded with it draws the next frame the same);
  * the RAM probes of every video frame (`--probes`, h5), which the video
    export lacked: map, x, y, facing, battle, text box, badges, party count,
    HP, max HP, levels and event-flag count;
  * a manifest (`<out>/states.json`): per state its mark, video frame, judge
    result, reload check and what the game held (map, place, party, badges,
    event flags).

The game is POKE_GAME's (poke/profile.py); video, labels and ROM are
arguments. A replay that loses sync is a bug, reported, not data.

  nice -n 19 .venv/bin/python -m scripts.longplay_states --every 600
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import h5py
import numpy as np

from poke.games import resolve
from poke.longplay import PROBES, MemoryView, RollingVideo, StateSaver, probe_ram, replay
from poke.profile import GAME, ROM, addr
from poke.script.quiet import TraceWriter, before_jump, quiet, trace_row
from poke.video import Snapper
from scripts.sync_opening import Replayer, align, boot, writes_from_rows

SETTLE = 150         # scripts/repair_labels --settle: boot frames not judged


def describe_factory(game):
    species_at = addr("wPartySpecies")

    def describe(rep) -> dict:
        view = MemoryView(rep.pyboy, game)
        fields = probe_ram(view)
        count = int(fields["party_counts"])
        row = {k: (v.tolist() if isinstance(v, np.ndarray) else
                   bool(v) if isinstance(v, (bool, np.bool_)) else int(v))
               for k, v in fields.items()}
        row["party_species"] = [int(rep.pyboy.memory[species_at + k]) for k in range(min(count, 6))]
        return row
    return describe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default="data/longplay/video.h5")
    parser.add_argument("--labels", default="data/longplay/labels.h5")
    parser.add_argument("--every", type=int, default=600, help="video frames between states")
    parser.add_argument("--limit", type=int, default=None, help="stop at this video frame")
    parser.add_argument("--window", type=int, default=50_000, help="video frames held in memory")
    parser.add_argument("--out", default=None, help="default states/longplay/<game>")
    parser.add_argument("--probes", default=None, help="default data/longplay/probes_<game>.h5")
    parser.add_argument("--quiet", action="store_true",
                        help="keep each state at the first quiet point at or after its mark "
                             "(poke.script.quiet) and mark the rows quiet")
    parser.add_argument("--trace", default=None,
                        help="h5 of per-video-frame RAM (poke.script.quiet.TRACE_FIELDS)")
    parser.add_argument("--avoid-jumps", default=None, metavar="TRACE",
                        help="with --quiet: an earlier trace of the same replay; a frame whose "
                             "position next jumps on the same map (poke.script.quiet.before_jump: "
                             "mid-warp) is not quiet. The new trace's quiet column is this predicate")
    args = parser.parse_args()

    out = Path(args.out or f"states/longplay/{GAME}")
    out.mkdir(parents=True, exist_ok=True)
    probes_path = Path(args.probes or f"data/longplay/probes_{GAME}.h5")
    game = resolve(ROM)
    started = time.time()

    h5 = h5py.File(args.video)
    with h5py.File(args.labels) as labels:
        masks = labels["buttons_repaired"][:].astype(np.int64)
        writes = writes_from_rows(labels["state_writes"][:])
    snapper = Snapper(h5["colours"][:])
    offset, _ = align(h5, snapper)
    video = RollingVideo(h5, window=args.window)
    limit = min(args.limit or len(masks), len(video))
    print(f"{GAME}: replaying video frames 0-{limit:,} (offset {offset}), "
          f"{len(writes):,} frames with state writes, a state every {args.every}", flush=True)

    def make():
        rep = Replayer(boot(), snapper, video, masks, offset)
        rep.writes = writes
        return rep

    live, checker = make(), make()
    describe = describe_factory(game)
    when = None
    now = {"v": -1}
    jumps = None
    if args.avoid_jumps:
        with h5py.File(args.avoid_jumps) as f:
            jumps = before_jump(f["map"][:], f["y"][:], f["x"][:])
        print(f"avoid jumps: {int(jumps.sum()):,} frames before a same-map jump "
              f"(from {args.avoid_jumps})", flush=True)

    def saver_quiet() -> bool:
        v = now["v"]
        return quiet(view) and not (jumps is not None and 0 <= v < len(jumps) and jumps[v])

    if args.quiet:
        def when() -> bool:
            return saver_quiet()

        def describe(rep, _base=describe) -> dict:
            return {**_base(rep), "quiet": True}
    saver = StateSaver(live, checker, every=args.every, first=args.every,
                       describe=describe, when=when)
    n = len(video)
    columns = {k: np.full((n,) + shape, unknown, dtype) for k, (dtype, shape, unknown)
               in PROBES.items()}
    probed = np.zeros(n, bool)
    view = MemoryView(live.pyboy, game)
    trace = (TraceWriter(args.trace, n, game=GAME, labels=str(args.labels))
             if args.trace else None)
    written = 0
    last_note = time.time()

    def on_frame(v: int, share, text) -> None:
        nonlocal written, last_note
        for key, value in probe_ram(view).items():
            columns[key][v] = value
        probed[v] = True
        now["v"] = v
        if trace is not None:
            trace.record(v, trace_row(view, live.pad.held,
                                      saver_quiet() if jumps is not None else None))
        saver.on_frame(v, share, text)
        # Write each state once its reload check is in.
        while written < len(saver.rows) and saver.rows[written]["reload_ok"] is not None:
            row = saver.rows[written]
            row["file"] = f"s{written:05d}_v{row['video_frame']}.state"
            (out / row["file"]).write_bytes(row.pop("blob"))
            written += 1
        if time.time() - last_note > 60:
            last_note = time.time()
            rate = v / max(time.time() - started, 1e-9)
            print(f"  video frame {v:,} ({v / limit:.1%}), {written} states, "
                  f"{rate:,.0f} frames/s", flush=True)

    reach = replay(live, limit, judge_from=SETTLE, on_frame=on_frame)
    h5.close()
    if trace is not None:
        print(f"trace: {trace.close(limit):,} rows -> {args.trace}", flush=True)
    rows = saver.rows[:written]
    # Video frames the replay passed without drawing (a SHIFT write moved on):
    # the probes of the frame before.
    idx = np.where(probed, np.arange(n), 0)
    np.maximum.accumulate(idx, out=idx)
    with h5py.File(probes_path, "w") as f:
        for key, column in columns.items():
            f[key] = column[idx]
        f["probed"] = probed
        f.attrs.update(game=GAME, reach=reach, labels=str(args.labels))

    marks = list(range(args.every, limit, args.every))
    kept = {row["mark"] for row in rows}
    missing = [m for m in marks if m not in kept and m < reach]
    bad_reload = [row["file"] for row in rows if not row["reload_ok"]]
    summary = {"game": GAME, "reach": reach, "limit": limit, "every": args.every,
               "states": len(rows), "marks": len(marks), "marks_without_state": missing[:200],
               "n_marks_without_state": len(missing), "reload_failures": bad_reload,
               "probed_frames": int(probed.sum()),
               "seconds": round(time.time() - started, 1), "rows": rows}
    (out / "states.json").write_text(json.dumps(summary, indent=1))
    print(f"reach {reach:,} of {limit:,}; {len(rows)} states for {len(marks)} marks "
          f"({len(missing)} marks without one), {len(bad_reload)} reload failures; "
          f"{summary['seconds']:.0f} s", flush=True)
    if reach < limit:
        print(f"LOST SYNC at video frame {reach:,}: a bug, not data", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
