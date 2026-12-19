"""A driver: the scripted player on every leg up to badge 2, several attempts each.

One job per (leg, attempt); seed = leg * 100 + attempt; one numpy Generator per
attempt, used for Pace.sample (from the default Pace) and run_leg. Writes
`<out>/episodes/leg_XXXX_aY.npz` and `<out>/legs.json` (a list of rows
{leg, attempt, cls, success, reason, frames, controller_share, pace, ...}), then
packs the episodes into PokeDreamer chunks.

Every attempt runs under a CPU-time guard (reason `timeout`: max(120, budget / 200)
CPU seconds) and a try/except (reason `error`, traceback in `<out>/errors.log`):
one attempt never kills or hangs the driver. Resumable: (leg, attempt) pairs
already in legs.json are skipped.

  nice -n 19 .venv/bin/python -m scripts.script_legs --from 0 --to 225 --attempts 3 \
      --workers 2 --out data/scripted/legs_badge2
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
import traceback
from multiprocessing import Pool
from pathlib import Path

import numpy as np

LEGS = "data/scripted/legs.json"
PLANS = "data/scripted/plans"
GRAPH = "data/scripted/walkgraph.npz"
LABELS = "data/human/labels_yellow.h5"
STATES = "states/longplay/yellow_quiet"


class AttemptTimeout(Exception):
    pass


def seed_of(leg: int, attempt: int) -> int:
    return leg * 100 + attempt


def cpu_limit(budget: int) -> float:
    """CPU seconds an attempt may use: ~200 frames per CPU second is the slowest
    pace seen, so this is a few times what a whole budget needs."""
    return max(120.0, budget / 200)


class cpu_guard:
    """Raise AttemptTimeout in the main thread after `seconds` of process CPU time."""

    def __init__(self, seconds: float):
        self.seconds = seconds

    def __enter__(self):
        def fire(signum, frame):
            raise AttemptTimeout(f"over {self.seconds:.0f} CPU s")
        self.old = signal.signal(signal.SIGPROF, fire)
        signal.setitimer(signal.ITIMER_PROF, self.seconds)
        return self

    def __exit__(self, *exc):
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, self.old)
        return False


_CTX: dict = {}


def context(root: str = ".") -> dict:
    """Per-process tables (leg table, walk graph, human labels), loaded once."""
    if not _CTX:
        import h5py

        from poke.script.nav import WalkGraph

        meta = json.loads(Path(LEGS).read_text())
        with h5py.File(LABELS, "r") as f:
            last = max(leg["f1"] for leg in meta["legs"] if leg["k"] < meta["BADGE2_LEG"])
            _CTX["buttons"] = f["buttons_repaired"][:last + 1]
            _CTX["writes"] = f["state_writes"][:]
        _CTX.update(legs=meta["legs"], graph=WalkGraph.load(GRAPH))
    return _CTX


def episode_path(out: str, leg: int, attempt: int) -> Path:
    return Path(out) / "episodes" / f"leg_{leg:04d}_a{attempt}.npz"


def play(leg: dict, nxt: dict, attempt: int, ctx: dict, env=None, info=None):
    """One attempt of one leg: (success, reason, arrays)."""
    from poke.script.exec import human_windows, leg_budget, run_leg
    from poke.script.pace import Pace
    from poke.script.plan import Phase

    k = leg["k"]
    rng = np.random.default_rng(seed_of(k, attempt))
    pace = Pace().sample(rng)
    phases = [Phase(**p) for p in json.loads((Path(PLANS) / f"leg_{k:04d}.json").read_text())["phases"]]
    if info is not None:
        info["plan_battles"] = {foe: sum(1 for p in phases if p.kind == "battle" and p.foe == foe)
                                for foe in ("trainer", "wild")}
    state = Path(STATES) / leg["state"]
    windows = ({} if leg["cls"] == "pregame" else
               human_windows(state, phases, ctx["buttons"], env=env, writes=ctx["writes"]))
    return run_leg(state, phases, leg["target"], pace, rng, leg_budget(leg["f1"] - leg["f0"]),
                   ctx["graph"], windows=windows, target_state=Path(STATES) / nxt["state"],
                   leg_id=k, attempt_id=attempt, env=env, leg_cls=leg["cls"], info=info)


def attempt_row(leg: dict, attempt: int) -> dict:
    return {"leg": leg["k"], "attempt": attempt, "cls": leg["cls"],
            "badges_at_end": leg.get("badges_at_end"), "human_frames": leg["f1"] - leg["f0"],
            "success": False, "reason": None, "frames": 0, "steps": 0, "cpu_seconds": 0.0,
            "controller_share": {}, "pace": None}


def run_attempt(job) -> dict:
    """One (leg, attempt) job -> its legs.json row. Never raises."""
    leg, nxt, attempt, out = job
    from poke.script.exec import leg_budget, start_env

    row = attempt_row(leg, attempt)
    budget = leg_budget(leg["f1"] - leg["f0"])
    started, info, env = time.process_time(), {}, None
    try:
        ctx = context()
        env = start_env(Path(STATES) / leg["state"])
        with cpu_guard(cpu_limit(budget)):
            ok, reason, arrays = play(leg, nxt, attempt, ctx, env, info)
        row.update(success=bool(ok), reason=reason)
        path = episode_path(out, leg["k"], attempt)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **arrays)
    except AttemptTimeout:
        row.update(reason="timeout")
    except BaseException as e:                       # the driver must outlive any attempt
        if isinstance(e, (KeyboardInterrupt, SystemExit)):
            raise
        row.update(reason="error", error=f"{type(e).__name__}: {e}")
        with open(Path(out) / "errors.log", "a") as f:
            f.write(f"--- leg {leg['k']} attempt {attempt}\n{traceback.format_exc()}\n")
    finally:
        if env is not None:
            try:
                env.close()
            except Exception:
                pass
    frames = max(int(info.get("frames", 0)), 0)
    controllers = info.get("controllers", {})
    total = sum(controllers.values()) or 1
    row.update(frames=frames, steps=int(info.get("steps", 0)), budget=int(budget),
               cpu_seconds=round(time.process_time() - started, 2),
               controller_share={k: round(v / total, 4) for k, v in controllers.items()},
               pace=info.get("pace"), plan_battles=info.get("plan_battles", {}),
               battle_frames=sum(int(b.get("frames", 0)) for b in info.get("battle_log", [])),
               planned_battles_fought=sum(1 for b in info.get("battle_log", [])
                                          if b.get("phase") is not None),
               **{k: int(info.get(k, 0)) for k in ("walks_failed", "walk_timeouts", "hunts",
                                                   "phases_done", "stalls", "no_path",
                                                   "battles", "unplanned_battles", "free_frames",
                                                   "padding_lost", "encounter_walks",
                                                   "battle_skipped")})
    return row


def load_rows(out: str) -> list[dict]:
    path = Path(out) / "legs.json"
    return json.loads(path.read_text()) if path.exists() else []


def save_rows(out: str, rows: list[dict]) -> None:
    path = Path(out) / "legs.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows))
    os.replace(tmp, path)


def make_jobs(legs: list[dict], lo: int, hi: int, attempts: int, done: set, out: str) -> list:
    """(leg, next leg, attempt, out) for every leg in [lo, hi) and attempt not in `done`."""
    return [(legs[k], legs[k + 1], a, out) for k in range(lo, hi) for a in range(attempts)
            if (k, a) not in done]


def pack_out(out: str) -> int:
    """collection.json (what scripts/compare_dreamer reads) and the packed chunks."""
    from poke.dreamer import pack
    from poke.script.record import EXTRA

    rows = load_rows(out)
    files = sorted((Path(out) / "episodes").glob("leg_*.npz"))
    for old in Path(out).glob("transitions_*.npz"):
        old.unlink()
    (Path(out) / "collection.json").write_text(json.dumps({
        "cpu_seconds": round(sum(r["cpu_seconds"] for r in rows), 1),
        "episodes": [{"file": str(f), "seconds": r["cpu_seconds"]}
                     for r in rows if (f := episode_path(out, r["leg"], r["attempt"])).exists()]}))
    return len(pack(files, Path(out), extra=EXTRA)) if files else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--from", dest="lo", type=int, default=0)
    parser.add_argument("--to", dest="hi", type=int, default=None, help="exclusive; default BADGE2_LEG")
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", default="data/scripted/legs_badge2")
    args = parser.parse_args()

    meta = json.loads(Path(LEGS).read_text())
    hi = meta["BADGE2_LEG"] if args.hi is None else args.hi
    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.out)
    done = {(r["leg"], r["attempt"]) for r in rows}
    jobs = make_jobs(meta["legs"], args.lo, hi, args.attempts, done, args.out)
    print(f"legs {args.lo}-{hi - 1} x {args.attempts} attempts: {len(jobs)} jobs "
          f"({len(done)} already done), {args.workers} workers", flush=True)
    started = time.time()
    with Pool(args.workers, maxtasksperchild=40) as pool:
        for n, row in enumerate(pool.imap_unordered(run_attempt, jobs), 1):
            rows.append(row)
            save_rows(args.out, rows)
            print(f"  {n}/{len(jobs)} leg {row['leg']} a{row['attempt']} {row['cls']} "
                  f"{'ok' if row['success'] else 'FAIL'} {row['reason']} "
                  f"{row['frames']} frames {row['cpu_seconds']} cpu s, "
                  f"{time.time() - started:.0f} s", flush=True)
    rows.sort(key=lambda r: (r["leg"], r["attempt"]))
    save_rows(args.out, rows)
    print(f"{len(rows)} rows, packed {pack_out(args.out)} chunks into {out}", flush=True)


if __name__ == "__main__":
    main()
