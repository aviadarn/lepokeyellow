# Branch-data track: design (approved by the user 2026-12-16: spacing 600, 2 x 500-step branches)

Goal: turn the verified Yellow longplay into many more labeled frames, spread over the whole game,
by branching new play off real game states.

## What I measured first
- Worktree `~/lepoke-branch`, branch `branch`, fast-forwarded to Red's `e5e07f5` (game profile from
  pret's symbols; it is a direct child of 062bf1a). Own venv (Python 3.13, PyBoy 2.8.1, same as main).
- Labels copied to `data/labels_yellow.h5`. Every frame 0-1,485,633 is verified (13,008 on buttons
  alone, the rest given the 14,752 recorded state writes). 330 video cuts.
- The verifier's replay (`Replayer` + recorded writes + the 20-frame loss rule) runs at
  **~1,800 frames/s** on one core: the whole video in about **15 minutes**.
- The whole video is ~12 GB of distinct frames in memory, so the replay reads it in sliding windows.
- The 500k teleport set is not on this Mac, but its 245 start states are: I can regenerate it in
  ~5 min for the comparison.

## 1. States from the longplay (one replay pass)
- Replay from power-on exactly as `repair_labels.py`'s `fresh_reach` does, with a sliding video window.
- **Save a state every 600 video frames (10 s of play): about 2,476 states.** Saved at the first
  judged, in-sync frame at or after each mark.
- Each state is checked twice:
  - the judge says that frame matches the video;
  - the state is reloaded in a fresh emulator, and its next frame must equal the replay's.

  A mismatch is reported as a bug, never kept as data.
- Each state's row records: video frame, map, x, y, party (species, levels, HP), badges, event-flag
  count, in battle, text box open.
- Other spacings: 300 frames gives 4,952 states, 1,800 gives 825. More states only matter if the
  branches are short.

## 2. Re-export the longplay (same pass)
- The replay also records the RAM probes for every video frame: map, x, y, facing, battle, text box,
  badges, party count, HP, max HP, levels and event-flag count.
- `export_video.py` reruns with every step verified, the probes filled (`probes_known` True), and real
  rewards.
- The obs stay video frames, as before. Nothing video-derived is published.

## 3. Branch collection
- **Policies:** the existing sticky-random and frontier, unchanged. They never roll back.
- **Shape:** from each state, **2 branches (one per policy) of 500 steps** each. 500 steps is about
  3.3 minutes of play, so each branch stays close to the real story state, and the data stays spread
  over the game instead of wandering off.
- **Full size:** 2,476 states × 2 × 500 = **~2.5M steps**.
- **Output:**
  - PokeDreamer chunks (same schema as the 500k set);
  - plus per step: `held_masks` (24 per-frame buttons), `longplay_frame` (where the branch started)
    and `branch_ids`;
  - plus `collection.json` (state table).

## 4. Pilot, then scale
- **Pilot:** 100 states spread evenly over the game × 2 policies × 250 steps = **50k steps**.
- **Compared with** the regenerated 500k teleport set, per 10k steps: distinct maps, tiles and map
  changes, battle share, text/menu share, distinct event-flag counts, disk use, and steps per
  CPU-hour.
- **Full-run estimate**, taken from the old set's speed (500k steps in 145 s on 8 workers): about
  **30-60 min on 4 niced workers**. Disk is guessed at **10-20 GB** and will be measured in the pilot.
  I ask before the full run.

## 5. Game-generic
- RAM addresses come from `poke.profile` (`POKE_GAME`), and the video, labels and ROM are arguments.
  There are no Yellow literals.
- Red will need its verified labels and the Super Game Boy judge from the `red` branch. The tool
  imports the judge from the repo, so it picks that up when Red merges.

## Rules kept
- At most 4 workers, `nice -n 19`, a memory watchdog, `screen`, and `caffeinate -s -w` on the charger.
- Under 100 GB of disk.
- `data/` and `states/` are git-ignored. Nothing goes to HF, and nothing is pushed.

## First step after OK
Test-first:
- a sliding video window that matches `VideoWindow`;
- a state saver whose saved states reload to the same next frame.

Then the full replay pass (~15-20 min).
