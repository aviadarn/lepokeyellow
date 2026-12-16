"""Collect play branched off real states of a verified longplay.

Start states: the save states scripts/longplay_states.py kept along the
replayed longplay (`<states>/states.json`), each a real moment of a full
playthrough: the player's party, bag, event flags and NPCs. From each chosen
state, `--branches` episodes of `--steps` steps, the behaviour policy
alternating sticky-random / frontier (poke/dreamer_policies.py, unchanged).

Each episode is written in PokeDreamer's schema (poke/dreamer.py) plus:
  held_masks      u1 (N, 24)  the buttons held on each of the step's 24 frames,
                              poke.synth.BUTTONS bits (what a per-frame model reads)
  longplay_frames u4 (N,)     the video frame the branch's state was saved at
  branch_ids      u4 (N,)     the episode
`state_ids` index `collection.json` -> `states`. `--pack` cuts the episodes
into 10 k-step chunks, extras included.

The buttons the replay held when a state was saved are let go of first, so a
branch starts with nothing pressed; replaying `actions` from the state (after
the same release) reproduces `obs`.

  nice -n 19 .venv/bin/python -m scripts.collect_branches --pick 100 --steps 250 --workers 4 --pack
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from poke.dreamer import ACTIONS, HOLD_TICKS, TICKS_PER_ACTION, pack
from poke.profile import GAME, ROM
from poke.synth import BUTTONS

EXTRA = {"held_masks": (np.uint8, (TICKS_PER_ACTION,)),
         "longplay_frames": (np.uint32, ()),
         "branch_ids": (np.uint32, ())}
PYBOY_BUTTONS = ("up", "down", "left", "right", "a", "b", "start", "select")


def held_mask_row(action: int) -> np.ndarray:
    """The 24 per-frame button masks of one PokeDreamer step (poke.dreamer.act):
    the action's button for HOLD_TICKS frames, then nothing."""
    row = np.zeros(TICKS_PER_ACTION, np.uint8)
    button = ACTIONS[action]
    if button:
        row[:HOLD_TICKS] = 1 << BUTTONS.index(button)
    return row


def release_all(pyboy) -> None:
    for name in PYBOY_BUTTONS:
        pyboy.button_release(name)


def run_branch_arrays(state: str, policy_id: int, steps: int, seed: int, state_id: int,
                      video_frame: int, branch_id: int) -> dict:
    from poke.dreamer import EpisodeBuffer, RewardTracker, act, probe
    from poke.dreamer_policies import make
    from poke.env import PokeEnv

    rng = np.random.default_rng(seed)
    env = PokeEnv(ROM, state, color=True)
    try:
        env.reset()
        release_all(env.pyboy)
        policy = make(policy_id, rng)
        buffer, rewards = EpisodeBuffer(), RewardTracker()
        fields = probe(env)
        rewards.start(fields)
        for t in range(steps):
            action = policy(fields)
            act(env, action)
            after = probe(env)
            buffer.add(fields, action, rewards.step(after), policy_id, state_id, start=(t == 0))
            fields = after
        arrays = buffer.arrays()
    finally:
        env.close()
    n = len(arrays["actions"])
    arrays["held_masks"] = np.stack([held_mask_row(int(a)) for a in arrays["actions"]]) \
        if n else np.zeros((0, TICKS_PER_ACTION), np.uint8)
    arrays["longplay_frames"] = np.full(n, video_frame, np.uint32)
    arrays["branch_ids"] = np.full(n, branch_id, np.uint32)
    return arrays


def run_branch(job) -> dict:
    branch_id, state_id, state, video_frame, policy_id, steps, seed, out_dir = job
    started = time.time()
    arrays = run_branch_arrays(state, policy_id, steps, seed, state_id, video_frame, branch_id)
    path = Path(out_dir) / "episodes" / f"ep_{branch_id:06d}.npz"
    np.savez_compressed(path, **arrays)
    return {"episode": branch_id, "state_id": state_id, "policy": policy_id, "steps": steps,
            "maps": int(len(np.unique(arrays["map_ids"]))),
            "tiles": int(len({tuple(r) for r in np.stack(
                [arrays["map_ids"], arrays["ys"], arrays["xs"]], 1)})),
            "battle_share": float(arrays["in_battles"].mean()),
            "dialog_share": float(arrays["dialog_opens"].mean()),
            "seconds": round(time.time() - started, 1), "file": str(path)}


def pick_states(rows: list[dict], count: int | None) -> list[int]:
    """`count` states spread evenly over the longplay (all when None)."""
    if count is None or count >= len(rows):
        return list(range(len(rows)))
    return sorted({int(round(k)) for k in np.linspace(0, len(rows) - 1, count)})


def plan_branches(states: list[dict], branches: int,
                  battle_branches: int | None = None) -> list[tuple[int, int]]:
    """(state index, policy) per branch: `branches` per state, or
    `battle_branches` for a state saved mid-battle (most of a battle start's
    branch is battle). The policy alternates over all branches, so each
    policy gets half whatever the counts."""
    plan = []
    for k, state in enumerate(states):
        count = battle_branches if (battle_branches is not None
                                    and state.get("in_battles")) else branches
        for _ in range(count):
            plan.append((k, len(plan) % 2))
    return plan


def main() -> None:
    from poke.dreamer_policies import POLICY_NAMES

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--states", default=f"states/longplay/{GAME}")
    parser.add_argument("--pick", type=int, default=None, help="states spread evenly (default all)")
    parser.add_argument("--branches", type=int, default=2, help="episodes per state")
    parser.add_argument("--battle-branches", type=int, default=None,
                        help="episodes per state saved mid-battle (default: --branches)")
    parser.add_argument("--steps", type=int, default=500, help="steps per episode")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=f"data/branches/{GAME}")
    parser.add_argument("--pack", action="store_true")
    args = parser.parse_args()

    states_dir = Path(args.states)
    manifest = json.loads((states_dir / "states.json").read_text())
    rows = [r for r in manifest["rows"] if r.get("reload_ok")]
    chosen = pick_states(rows, args.pick)
    out = Path(args.out)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    states = [dict({k: v for k, v in rows[i].items()}, state=str(states_dir / rows[i]["file"]))
              for i in chosen]
    jobs = [(k, s, states[s]["state"], states[s]["video_frame"], policy, args.steps,
             args.seed * 1_000_003 + k, str(out))
            for k, (s, policy) in enumerate(plan_branches(states, args.branches,
                                                         args.battle_branches))]
    print(f"{GAME}: {len(jobs)} branches x {args.steps} steps from {len(states)} longplay states, "
          f"{args.workers} workers", flush=True)
    results, started = [], time.time()
    with Pool(args.workers) as pool:
        for r in pool.imap_unordered(run_branch, jobs):
            results.append(r)
            if len(results) % 20 == 0 or len(results) == len(jobs):
                print(f"  {len(results)}/{len(jobs)} branches, {time.time() - started:.0f} s",
                      flush=True)
    results.sort(key=lambda r: r["episode"])
    meta = {"game": GAME, "rom": ROM, "states_manifest": str(states_dir / "states.json"),
            "states": states, "policies": POLICY_NAMES, "steps": args.steps,
            "branches": args.branches, "seed": args.seed, "workers": args.workers,
            "seconds": round(time.time() - started, 1),
            "cpu_seconds": round(sum(r["seconds"] for r in results), 1), "episodes": results}
    (out / "collection.json").write_text(json.dumps(meta, indent=1))
    print(f"{len(results)} branches in {meta['seconds']} s ({meta['cpu_seconds']} CPU s)",
          flush=True)
    if args.pack:
        chunks = pack([Path(r["file"]) for r in results], out, extra=EXTRA)
        print(f"packed {len(chunks)} chunks into {out}", flush=True)


if __name__ == "__main__":
    main()
