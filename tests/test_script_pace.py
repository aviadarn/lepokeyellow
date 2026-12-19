"""Pacing knobs: seeded jitter within bounds (poke/script/pace.py)."""

import json
import math

import numpy as np

from poke.script.pace import Pace

PROB_KNOBS = ("idle_p", "peek_p", "grass_p", "b_for_text_p", "turn_p", "epsilon")
RANGE_KNOBS = ("idle_frames", "text_gap")


def test_sample_is_seeded():
    a = Pace().sample(np.random.default_rng(7))
    b = Pace().sample(np.random.default_rng(7))
    assert a == b
    draws = {Pace().sample(np.random.default_rng(s)) for s in range(20)}
    assert len(draws) > 1


def test_sample_returns_new_pace_and_keeps_self():
    base = Pace()
    before = base.to_dict()
    out = base.sample(np.random.default_rng(1))
    assert out is not base
    assert base.to_dict() == before


def test_sample_stays_in_bounds():
    default = Pace()
    rng = np.random.default_rng(0)
    for _ in range(2000):
        p = Pace().sample(rng)
        for name in PROB_KNOBS:
            value, d = getattr(p, name), getattr(default, name)
            assert 0.0 <= value <= 1.0
            assert 0.5 * d - 1e-12 <= value <= min(1.0, 1.5 * d) + 1e-12, name
        for name in RANGE_KNOBS:
            lo, hi = getattr(p, name)
            dlo, dhi = getattr(default, name)
            assert lo >= 1 and hi >= lo, name
            assert math.floor(0.5 * dlo) - 1 <= lo <= math.ceil(1.5 * dlo) + 1, name
            assert math.floor(0.5 * dhi) - 1 <= hi <= math.ceil(1.5 * dhi) + 1, name


def test_to_dict_round_trips_through_json():
    p = Pace().sample(np.random.default_rng(3))
    d = p.to_dict()
    assert isinstance(d["idle_frames"], list)
    assert isinstance(d["text_gap"], list)
    assert json.loads(json.dumps(d)) == d
