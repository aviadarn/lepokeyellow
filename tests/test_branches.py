"""Branched play from real longplay states (scripts/collect_branches.py)."""

from pathlib import Path

import numpy as np
import pytest

from poke.profile import ROM

STATES = sorted(Path("states/longplay/yellow").glob("s*.state"))
needs_states = pytest.mark.skipif(not (STATES and Path(ROM).exists()),
                                  reason="needs longplay states (scripts.longplay_states) and the ROM")


def test_held_masks_hold_the_action_for_the_first_eight_frames():
    from scripts.collect_branches import held_mask_row

    row = held_mask_row(4)                      # PokeDreamer's A
    assert row.shape == (24,) and row.dtype == np.uint8
    assert (row[:8] == 1 << 4).all() and (row[8:] == 0).all()   # poke.synth.BUTTONS: a = bit 4
    assert (held_mask_row(3)[:8] == 1 << 0).all()               # PokeDreamer up -> synth bit 0
    assert held_mask_row(7).max() == 0                          # pass


@needs_states
@pytest.mark.parametrize("policy", [0, 1])
def test_a_branch_is_deterministic_and_replays_from_its_state(policy):
    from poke.dreamer import SCHEMA, act
    from poke.env import PokeEnv
    from scripts.collect_branches import EXTRA, release_all, run_branch_arrays

    state = str(STATES[len(STATES) // 2])
    a = run_branch_arrays(state, policy, 60, seed=7, state_id=3, video_frame=1234, branch_id=9)
    b = run_branch_arrays(state, policy, 60, seed=7, state_id=3, video_frame=1234, branch_id=9)
    for key in list(SCHEMA) + list(EXTRA):
        assert np.array_equal(a[key], b[key]), key
    assert a["episode_starts"][0] and not a["episode_starts"][1:].any()
    assert (a["state_ids"] == 3).all() and (a["longplay_frames"] == 1234).all()
    assert (a["branch_ids"] == 9).all() and a["held_masks"].shape == (60, 24)
    # The guarantee: the recorded actions, pressed from the state, give the recorded frames.
    env = PokeEnv(ROM, state, color=True)
    try:
        env.reset()
        release_all(env.pyboy)
        for t, action in enumerate(a["actions"]):
            assert np.array_equal(env.screen(), a["obs"][t]), t
            act(env, int(action))
    finally:
        env.close()


def test_plan_gives_battle_states_fewer_branches_and_alternates_policies():
    from scripts.collect_branches import plan_branches

    states = [{"in_battles": True}, {"in_battles": False}, {"in_battles": True},
              {"in_battles": False}]
    plan = plan_branches(states, branches=2, battle_branches=1)
    per_state = [sum(1 for s, _ in plan if s == k) for k in range(4)]
    assert per_state == [1, 2, 1, 2]
    plan = plan_branches(states, branches=3, battle_branches=1)
    assert [sum(1 for s, _ in plan if s == k) for k in range(4)] == [1, 3, 1, 3]
    policies = [p for _, p in plan]
    assert abs(policies.count(0) - policies.count(1)) <= 1
    # Without battle_branches every state gets `branches`.
    assert len(plan_branches(states, branches=2)) == 8
