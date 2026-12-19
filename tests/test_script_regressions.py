"""Real legs that the part-1 final review found wrong, run as the A driver runs
them (scripts/script_legs.play, attempt 0's seed). Slow-ish (a few thousand
frames each); they need the regenerated leg table, plans, walk graph, quiet
states and labels, else skip."""

import json
from pathlib import Path

import pytest

from poke.profile import ROM

LEGS = Path("data/scripted/legs.json")
PLANS = Path("data/scripted/plans")
GRAPH = Path("data/scripted/walkgraph.npz")
LABELS = Path("data/human/labels_yellow.h5")
STATES = Path("states/longplay/yellow_quiet")

pytestmark = [pytest.mark.slow,
              pytest.mark.skipif(not all(p.exists() for p in (Path(ROM), LEGS, PLANS, GRAPH,
                                                               LABELS, STATES)),
                                 reason="needs the ROM, leg table, plans, walk graph, labels, states")]


def _leg(k):
    return json.loads(LEGS.read_text())["legs"][k]


def _run(k, attempt=0):
    from scripts.script_legs import context, play

    table = json.loads(LEGS.read_text())["legs"]
    info = {}
    ok, reason, _ = play(table[k], table[k + 1], attempt, context(), info=info)
    return ok, reason, info


def test_leg_135_brock_is_fought_or_failed():
    """C1: v1 leg 135 (Brock) succeeded in 139 frames (human 6,846) with no
    battle: the battle phase gave up after 60 frames and the target (the
    quiet point before Brock's post-battle script) has no new flag."""
    plan = json.loads((PLANS / "leg_0135.json").read_text())["phases"]
    assert [p.get("foe") for p in plan if p["kind"] == "battle"] == ["trainer"]
    ok, reason, info = _run(135)
    fought = [b for b in info["battle_log"] if b.get("phase") is not None]
    if ok:
        assert fought and fought[0]["kind"] == 2 and fought[0]["frames"] > 0
    else:
        assert reason in ("battle_skipped", "blackout", "budget")
    assert not (ok and sum(b["frames"] for b in info["battle_log"]) == 0)


@pytest.mark.parametrize("k", [141, 201])
def test_legs_141_and_201_no_longer_end_mid_warp(k):
    """I1: v1 targets were the new map's id over the old map's warp tile
    (201: (3, 7, 4)); both failed 3/3. Now the target is the settled tile
    after the arrival and the leg is reachable."""
    from poke.script.quiet import mid_warp
    from poke.script.exec import start_env

    leg, nxt = _leg(k), _leg(k + 1)
    env = start_env(STATES / nxt["state"])
    try:
        assert not mid_warp(env)
    finally:
        env.close()
    ok, reason, info = _run(k)
    assert (ok, reason) == (True, "at_target")


def test_leg_179_reaches_the_mt_moon_ladder():
    """I4: the B1F ladder (60, 17, 21) had no walk edge into it (entered on the
    map-change frame), so leg 179 failed no_path 3/3."""
    ok, reason, info = _run(179)
    assert reason != "no_path" and info["no_path"] == 0


def test_leg_58_does_not_try_ledges_tile_by_tile():
    """I3: v1 leg 58 (Route 1) stalled 12 times walking up ledge rows (two-way
    ledge edges, WAIT forgetting blocked ledges) and failed 3/3."""
    ok, reason, info = _run(58)
    assert info["stalls"] <= 2
    assert (ok, reason) == (True, "at_target")


def test_leg_16_is_cutscene_and_leg_1_pregame():
    """I8 / I7: classes from the regenerated leg table."""
    assert _leg(16)["cls"] == "cutscene"
    assert _leg(1)["cls"] == "pregame"
    ok, reason, info = _run(1)
    assert (ok, reason) == (True, "at_target") and info["controllers"]["replay"] > 0
