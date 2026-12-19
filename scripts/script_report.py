"""Report of an A driver run (scripts/script_legs.py).

  .venv/bin/python -m scripts.script_report data/scripted/legs_badge2

Prints and writes <dir>/report.json: success per leg class (play, cut, blackout,
cutscene, pregame: `play` is the headline), per badge stretch (badges at the
leg's end; every class but pregame),
failure reasons per class (`no_catch`, luck, kept apart), walks_failed and
walk_timeouts (sum and worst leg), steps per CPU hour, frames used / human
frames, the legs that failed every attempt, and compare_dreamer's metrics of
the packed chunks.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

CLASSES = ("play", "cut", "blackout", "cutscene", "pregame")
#: classes left out of the badge stretches: pre-game legs are the human's own
#: buttons replayed, not the toolkit playing
NOT_IN_STRETCHES = ("pregame",)


def trivial(r: dict) -> bool:
    """A zero-frame success (the start already met the target): nothing was
    played. A zero-frame failure (no_path on the first frame, a timeout or
    error before or during the leg) is a failure like any other."""
    return bool(r["success"]) and r["frames"] == 0


def rate(rows: list[dict]) -> dict:
    """Success of the attempts that played; zero-frame successes counted apart."""
    real = [r for r in rows if not trivial(r)]
    ok = sum(1 for r in real if r["success"])
    n = len(real)
    return {"attempts": n, "success": ok, "rate": ok / n if n else None,
            "trivial_success": sum(1 for r in rows if trivial(r))}


def fail_reasons(rows: list[dict]) -> dict:
    """Failure reasons of `rows`: no_catch apart from the rest."""
    fails = Counter(r["reason"] for r in rows if not r["success"] and not trivial(r))
    luck = fails.pop("no_catch", 0)
    return {"top": fails.most_common(), "no_catch": luck}


def worst(rows: list[dict], key: str) -> dict:
    per = defaultdict(int)
    for r in rows:
        per[r["leg"]] += r.get(key, 0)
    leg = max(per, key=per.get) if per else None
    return {"sum": sum(per.values()), "worst_leg": leg, "worst_leg_sum": per[leg] if per else 0}


def build(rows: list[dict]) -> dict:
    classes = sorted({r["cls"] for r in rows}, key=lambda c: (c not in CLASSES, CLASSES.index(c)
                                                              if c in CLASSES else 0, c))
    by_leg = defaultdict(list)
    for r in rows:
        by_leg[r["leg"]].append(r)
    cpu = sum(r.get("cpu_seconds", 0) for r in rows)
    steps = sum(r.get("steps", 0) for r in rows)
    played = [r for r in rows if not trivial(r)]
    stretch_rows = [r for r in rows if r["cls"] not in NOT_IN_STRETCHES]
    human = sum(r.get("human_frames", 0) for r in played)
    tries = max((r["attempt"] for r in rows), default=-1) + 1
    always = [{"leg": k, "cls": rs[0]["cls"], "attempts": len(rs),
               "reasons": [r["reason"] for r in sorted(rs, key=lambda r: r["attempt"])]}
              for k, rs in sorted(by_leg.items()) if len(rs) >= tries and not any(r["success"] for r in rs)]
    return {
        "attempts": len(rows), "legs": len(by_leg),
        "play": rate([r for r in rows if r["cls"] == "play"]),      # the headline
        "per_class": {c: rate([r for r in rows if r["cls"] == c]) for c in classes},
        "per_badge_stretch": {str(b): rate([r for r in stretch_rows if r.get("badges_at_end") == b])
                              for b in sorted({r.get("badges_at_end") for r in stretch_rows
                                               if r.get("badges_at_end") is not None})},
        "failure_reasons": {c: fail_reasons([r for r in rows if r["cls"] == c]) for c in classes},
        "walks_failed": worst(rows, "walks_failed"),
        "walk_timeouts": worst(rows, "walk_timeouts"),
        "steps_per_cpu_hour": steps / cpu * 3600 if cpu else None,
        "cpu_seconds": cpu, "steps": steps,
        "frames_over_human": sum(r["frames"] for r in played) / human if human else None,
        "frames_over_human_success": (sum(r["frames"] for r in played if r["success"])
                                      / sum(r["human_frames"] for r in played if r["success"])
                                      if any(r["success"] for r in played) else None),
        "always_failing_legs": always,
        # a success with a planned trainer battle and no battle frame is a false
        # success (v1: legs 23, 131, 135, 168, 220); must be 0
        "trainer_skipped_successes": sorted({r["leg"] for r in rows if r["success"]
                                             and r.get("plan_battles", {}).get("trainer")
                                             and not r.get("battle_frames")}),
        "unplanned_battle_frames": sum(r.get("free_frames", 0) for r in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dir")
    args = parser.parse_args()
    root = Path(args.dir)
    rows = json.loads((root / "legs.json").read_text())
    rep = build(rows)
    if list(root.glob("transitions_*.npz")) and (root / "collection.json").exists():
        from scripts.compare_dreamer import summarize

        rep["compare_dreamer"] = summarize(root)
    (root / "report.json").write_text(json.dumps(rep, indent=1))
    pct = lambda d: ((f"{d['success']}/{d['attempts']} = {100 * d['rate']:.1f}%" if d["attempts"] else "-")
                     + f"  (trivial successes, 0 frames, apart: {d['trivial_success']})")
    print(f"{rep['legs']} legs, {rep['attempts']} attempts")
    print(f"PLAY success: {pct(rep['play'])}   (headline)")
    for c, d in rep["per_class"].items():
        print(f"  {c:9s} {pct(d)}")
    for b, d in rep["per_badge_stretch"].items():
        print(f"  badges at end {b}: {pct(d)}")
    for c, d in rep["failure_reasons"].items():
        print(f"  fails {c}: {d['top']}  no_catch {d['no_catch']}")
    for k in ("walks_failed", "walk_timeouts"):
        print(f"  {k}: {rep[k]}")
    print(f"  steps/CPU-hour {rep['steps_per_cpu_hour']:.0f}, frames/human {rep['frames_over_human']:.2f}")
    print(f"  always failing: {[(a['leg'], a['cls']) for a in rep['always_failing_legs']]}")
    print(f"  successes with a planned trainer battle but no battle frame: "
          f"{rep['trainer_skipped_successes']}; unplanned battle frames (not charged): "
          f"{rep['unplanned_battle_frames']}")


if __name__ == "__main__":
    main()
