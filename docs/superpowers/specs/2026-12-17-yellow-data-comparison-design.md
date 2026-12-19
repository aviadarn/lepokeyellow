# Which Yellow data helps a world model? Three-run comparison

Approved by the user 2026-12-17 ("you can train"). Runs on Mac 2, worktree `~/lepoke-wm`, branch `wm`
(from `branch` dab36c4).

## Why
We now hold three kinds of Yellow data:
- the verified longplay, 61,563 steps of real play;
- 2,584,500 steps branched from 2,475 real states;
- the older 500,000-step teleport set.

Before making the same data for Red, Crystal and Gold, find out which kind helps a world model, measured
on parts of the game no run trained on.

## Goals
1. Convert the three PokeDreamer-schema sets to the repo's schema-3 HDF5 that `scripts/train.py` reads.
2. Split them by game time, without leakage, into one shared test set per source and three training sets
   of equal size.
3. Train the repo's JEPA (`poke/jepa.py`, coord head on, defaults) three times with the same budget:
   - **A:** teleport only;
   - **B:** branches only;
   - **C:** a mix of longplay + branches + teleport.
4. Evaluate all three on the same test sets and report one table.

## Non-goals
Tuning the model, bigger models, planning or play, other games, publishing anything.

## Anti-goals
- A test step that any run trained on, or a branch that started inside a test window, invalidates the
  comparison.
- Unequal budgets between runs make the table meaningless.

## Constraints
- Mac 2 GPU (MPS); the CPU is shared with Red (about 9 cores).
- `nice -n 19`, a memory watchdog, `caffeinate -s -w <pid>`, `screen`.
- About 15 GB of disk.
- `data/`, `checkpoints/` and `results/*` are git-ignored or not committed. Nothing is published or
  pushed.
- Longplay frames are video-derived, so they stay local.

## Approaches
- **Chosen: three equal-budget runs plus a shared test**, because it answers "which data" directly.
- Dropped: **one run on everything**. It is cheaper, but says nothing about which source helped.
- Dropped: **more runs** (data-size curves). Worth doing after this one, if the answer is unclear.

## Design
1. **Conversion** (`scripts/dreamer_to_schema3.py`, pure functions plus a CLI). One step becomes one
   schema-3 frame:
   - **Frames:** `obs` RGB → grey by luminance, snapped to the DMG greys (0, 85, 153, 255), the same rule
     as `export_video.greys`.
   - **Actions:** PokeDreamer `(down, left, right, up, a, b, start, pass)` → 6-button multihot in
     `poke.actions.BUTTON_ORDER`. `start` and `pass` become no button; count them.
   - **Location:** (map, y, x) from `map_ids`, `ys`, `xs`; -1 where `probes_known` is False.
   - **Episodes:** from `episode_starts`, continuing across chunk boundaries.
   - `act_frames` = 24.
2. **Splits.**
   - Eight test windows over the longplay's video frames, each 2.5% of the frames, evenly spaced, with a
     600-frame guard on both sides.
   - Longplay steps inside a window go to `test_longplay`; steps inside a guard are dropped.
   - Branches whose start frame (`longplay_frames`) falls in a window or guard: those in a window go to
     `test_branch`, the rest are dropped.
   - Teleport: 10% of start states (`state_ids`, seed 0) go to `test_teleport`.
   - Test sets are capped at 20,000 steps each, sampled by whole episode.
3. **Training sets**, each 450,000 steps (rounded to whole episodes), seed 0:
   - **A:** teleport-train.
   - **B:** branch-train, sampled by episode.
   - **C:** all longplay-train, then half the remainder each from teleport-train and branch-train.
4. **Training:** `scripts/train.py` with defaults (num_frames 4, bs 16, lr 3e-4, coord_weight 0.05,
   select-on pred, seed 42). Epochs 3 for every run.
5. **Evaluation** (`scripts/eval_compare.py`): for each checkpoint × test set:
   - one-step prediction loss and predicted-tile error (`train.validate`);
   - `rollout_tiles` at horizons 1–8 (head, stay, rollout tiles, map accuracy).

   Output: `results/yellow_data_compare.json`, plus a plain table in `~/longplay_vet/wm/STATUS.md`.

## Left to the builder
The window offset, guard handling at the edges, the test caps, and how `rollout_tiles` is called
(import or subprocess). Map handling in `rollout_tiles` (`--maps`) when 200+ maps are present.
