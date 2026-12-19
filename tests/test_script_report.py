"""A driver and report (scripts/script_legs.py, scripts/script_report.py)."""

import json
import time

import pytest


def row(leg, attempt, cls, ok, reason, **kw):
    return {"leg": leg, "attempt": attempt, "cls": cls, "success": ok, "reason": reason,
            "frames": 100, "human_frames": 50, "steps": 10, "cpu_seconds": 1.0,
            "badges_at_end": 0, **kw}


def test_report_separates_leg_classes():
    from scripts.script_report import build

    rows = [row(0, 0, "play", True, "at_target"), row(1, 0, "play", False, "budget"),
            row(2, 0, "cut", True, "at_target"), row(3, 0, "cut", True, "at_target"),
            row(4, 0, "cutscene", False, "no_catch"), row(5, 0, "blackout", False, "blackout")]
    rep = build(rows)
    assert rep["play"]["rate"] == 0.5 and rep["play"]["attempts"] == 2
    assert rep["per_class"]["cut"]["rate"] == 1.0
    assert rep["per_class"]["cutscene"]["rate"] == 0.0
    assert rep["failure_reasons"]["cutscene"] == {"top": [], "no_catch": 1}
    assert rep["failure_reasons"]["play"]["top"] == [("budget", 1)]


def test_report_always_failing_and_walk_sums():
    from scripts.script_report import build

    rows = [row(7, a, "play", False, "budget", walks_failed=a, walk_timeouts=1) for a in range(3)]
    rows += [row(8, a, "play", a == 2, "at_target" if a == 2 else "budget") for a in range(3)]
    rep = build(rows)
    assert [x["leg"] for x in rep["always_failing_legs"]] == [7]
    assert rep["walks_failed"] == {"sum": 3, "worst_leg": 7, "worst_leg_sum": 3}
    assert rep["walk_timeouts"]["sum"] == 3


def test_resume_skips_done_pairs():
    from scripts.script_legs import make_jobs

    legs = [{"k": k} for k in range(6)]
    jobs = make_jobs(legs, 1, 4, 2, {(1, 0), (2, 1)}, "o")
    assert [(j[0]["k"], j[2]) for j in jobs] == [(1, 1), (2, 0), (3, 0), (3, 1)]
    assert all(j[1]["k"] == j[0]["k"] + 1 for j in jobs)


def test_seed_formula():
    from scripts.script_legs import cpu_limit, seed_of

    assert seed_of(12, 2) == 1202
    assert cpu_limit(1800) == 120 and cpu_limit(60000) == 300


def _leg(k=3):
    return {"k": k, "state": "x.state", "f0": 0, "f1": 100, "cls": "play", "target": {},
            "badges_at_end": 0}


def test_error_does_not_crash_the_driver(tmp_path, monkeypatch):
    import scripts.script_legs as drv

    monkeypatch.setattr(drv, "context", lambda *a: {})
    monkeypatch.setattr("poke.script.exec.start_env", lambda *a, **k: None)

    def boom(leg, nxt, attempt, ctx, env, info):
        info["frames"] = 321                         # run_leg fills it before re-raising
        raise RuntimeError("bad plan")

    monkeypatch.setattr(drv, "play", boom)
    r = drv.run_attempt((_leg(), _leg(4), 1, str(tmp_path)))
    assert (r["success"], r["reason"]) == (False, "error") and "bad plan" in r["error"]
    assert r["frames"] == 321                        # the frames used stay on the row
    assert "bad plan" in (tmp_path / "errors.log").read_text()


def test_cpu_timeout_does_not_hang_the_driver(tmp_path, monkeypatch):
    import scripts.script_legs as drv

    monkeypatch.setattr(drv, "context", lambda *a: {})
    monkeypatch.setattr("poke.script.exec.start_env", lambda *a, **k: None)
    monkeypatch.setattr(drv, "cpu_limit", lambda b: 0.3)

    def spin(*a, **k):
        while True:
            sum(range(1000))

    monkeypatch.setattr(drv, "play", spin)
    t = time.time()
    r = drv.run_attempt((_leg(), _leg(4), 0, str(tmp_path)))
    assert r["reason"] == "timeout" and not r["success"] and time.time() - t < 10


def test_trivial_rows_are_excluded_from_rates_and_counted_apart():
    """Only a zero-frame SUCCESS is trivial (the start already met the target).
    A zero-frame failure is a failure: no_path on the first frame (v1 leg 179
    attempt 2), or a timeout/error row."""
    from scripts.script_report import build

    rows = [row(0, 0, "play", True, "at_target"), row(1, 0, "play", False, "budget"),
            row(2, 0, "play", True, "at_target", frames=0, steps=0),
            row(3, 0, "play", False, "no_path", frames=0, steps=0),
            row(4, 0, "cut", True, "at_target", frames=0, steps=0)]
    rep = build(rows)
    assert rep["play"]["rate"] == 1 / 3 and rep["play"]["attempts"] == 3
    assert rep["play"]["trivial_success"] == 1
    assert rep["per_class"]["cut"]["attempts"] == 0 and rep["per_class"]["cut"]["trivial_success"] == 1
    assert rep["failure_reasons"]["play"]["top"] == [("budget", 1), ("no_path", 1)]
    assert rep["frames_over_human"] == 200 / 150   # the zero-frame failure's human frames count


def test_error_and_timeout_rows_are_failures_in_the_rates():
    from scripts.script_report import build

    rows = [row(0, 0, "play", True, "at_target"),
            row(1, 0, "play", False, "error", frames=0, steps=0),
            row(2, 0, "play", False, "timeout", frames=5000, steps=0),
            row(3, 0, "cut", False, "error", frames=0, steps=0)]
    rep = build(rows)
    assert rep["play"]["attempts"] == 3 and rep["play"]["success"] == 1
    assert dict(rep["failure_reasons"]["play"]["top"]) == {"error": 1, "timeout": 1}
    assert rep["per_class"]["cut"]["attempts"] == 1 and rep["per_class"]["cut"]["rate"] == 0.0
    assert [x["leg"] for x in rep["always_failing_legs"]] == [1, 2, 3]


def test_always_failing_uses_the_runs_attempt_count():
    from scripts.script_report import build

    rows = [row(7, a, "play", False, "budget") for a in range(2)]
    assert [x["leg"] for x in build(rows)["always_failing_legs"]] == [7]


def test_report_flags_successes_that_skipped_a_planned_trainer_battle():
    from scripts.script_report import build

    rows = [row(135, 0, "cut", True, "at_target", plan_battles={"trainer": 1, "wild": 0},
                battle_frames=0),
            row(136, 0, "play", True, "at_target", plan_battles={"trainer": 1, "wild": 0},
                battle_frames=4000, free_frames=0),
            row(137, 0, "play", True, "at_target", plan_battles={"trainer": 0, "wild": 1},
                battle_frames=0, free_frames=700)]
    rep = build(rows)
    assert rep["trainer_skipped_successes"] == [135]
    assert rep["unplanned_battle_frames"] == 700
