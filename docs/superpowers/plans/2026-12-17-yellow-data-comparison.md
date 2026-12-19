# Yellow Data Comparison Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train the repo's JEPA three times on equal budgets (A teleport, B branches, C mix) and compare
them on shared, leak-free Yellow test sets.

**Architecture:**
- A converter turns PokeDreamer chunks into schema-3 HDF5.
- A builder splits the three sources by game time and writes six files (3 train, 3 test).
- An evaluator runs `train.validate` and `rollout_tiles` for every checkpoint × test pair.

**Tech Stack:** Python 3.13, numpy, h5py, torch (MPS), pytest. Worktree `~/lepoke-wm` on Mac 2, run with
`.venv/bin/python`.

**Spec:** `docs/superpowers/specs/2026-12-17-yellow-data-comparison-design.md`

## Global Constraints
- **Sources** (read-only symlinks/copies under `data/sources/`):
  - `longplay` → 7 chunks, 61,563 steps, has `frame_index`, `probes_known`;
  - `branches` → 259 chunks, 2,584,500 steps, has `longplay_frames`;
  - `teleport` → 50 chunks, 500,000 steps, has `state_ids`.
- **Grey:** luminance `0.299 R + 0.587 G + 0.114 B` snapped to the nearest of `(0, 85, 153, 255)`.
- **Actions:** PokeDreamer `(down, left, right, up, a, b, start, pass)` → multihot over
  `poke.actions.BUTTON_ORDER = [up, down, left, right, a, b]`; `start` and `pass` → all zero.
- **Location:** `(map_ids, ys, xs)` as int16; the whole row is -1 where `probes_known` is False.
- `act_frames` = 24.
- **Windows:** 8 windows, each `round(0.025 × N)` video frames, guard 600 frames, where N = the
  longplay's last `frame_index` + 24.
- **Teleport test:** 10% of distinct `state_ids`, rng seed 0.
- **Caps:** each test set ≤ 20,000 steps; each training set 450,000 steps (whole episodes; stop adding once
  ≥ 450,000). rng seed 0.
- **Mix C:** all longplay-train, then (450,000 − that) / 2 each from teleport-train and branch-train.
- **Training:** `scripts/train.py --epochs 3`, other defaults (num_frames 4, bs 16, lr 3e-4,
  coord_weight 0.05, select-on pred, seed 42).
- **Running jobs:** `nice -n 19`, `caffeinate -s -w <pid>`, `screen`, and a watchdog that stops at a
  16 GB footprint.
- **Never commit** `data/`, `checkpoints/` or `results/*`. No push, no upload.

## Review Focus
1. An episode that spans two chunk files must stay one episode, not two. Test:
   `test_episode_spans_chunks`.
2. A longplay episode that crosses a window edge must be cut into train / guard / test pieces, never
   kept whole. Test: `test_longplay_steps_split_at_window_edges`.
3. A branch that starts inside a guard must be in no output file. Test: `test_branch_in_guard_dropped`.
4. Steps with `probes_known` False must get location -1, never (0, 0, 0). Test:
   `test_unknown_probes_are_minus_one`.
5. A test set with fewer steps than the cap must not fail or pad. Test: `test_cap_keeps_small_sets`.

---

### Task 1: Converter `scripts/dreamer_to_schema3.py`

**Files:**
- Create: `scripts/dreamer_to_schema3.py`
- Test: `tests/test_dreamer_to_schema3.py`. The fixture writes 2 tiny chunks (`obs` 144×160×3,
  6 + 5 steps, one episode spanning them) with `np.savez_compressed`.

**Interfaces:**
- Produces:
  - `grey(obs: np.ndarray) -> np.ndarray`: `(T,144,160,3)` uint8 → `(T,144,160)` uint8.
  - `multihot(actions: np.ndarray) -> np.ndarray`: `(T,)` → `(T,6)` uint8.
  - `location(chunk) -> np.ndarray`: `(T,3)` int16. `chunk` is a mapping of arrays.
  - `@dataclass Episode: parts: list[tuple[Path, int, int]]; start: dict[str, int]`. The `start` keys
    are whichever of `frame_index`, `longplay_frames`, `state_ids` exist, taken at the first step.
  - `index_episodes(folder: Path) -> list[Episode]`
  - `steps(ep: Episode, lo: int = 0, hi: int | None = None) -> dict[str, np.ndarray]`: arrays for
    steps `[lo, hi)` of the episode.
  - `write_schema3(path: Path, pieces: list[dict[str, np.ndarray]], kind: str, rom: Path) -> dict`:
    one schema-3 episode per piece, through `poke.writer.EpisodeWriter` (`act_frames=24`,
    `game="yellow"`). Returns `{"steps", "episodes", "start_or_pass"}`.

- [ ] **Step 1: Write failing tests**
  - `test_grey_snaps_to_dmg`: pure black/white/(85,85,85)/(160,150,140) → 0/255/85/153.
  - `test_multihot_order`: `[0,1,2,3,4,5,6,7]` → rows down, left, right, up, a, b, none, none in
    BUTTON_ORDER.
  - `test_unknown_probes_are_minus_one`
  - `test_episode_spans_chunks`: the fixture gives 1 episode of 11 steps with 2 parts.
  - `test_write_roundtrip`: read back with `poke.dataset.PokeDataset`; window count = 11 − 3; the
    `location` key is present.
- [ ] **Step 2:** `.venv/bin/python -m pytest tests/test_dreamer_to_schema3.py -q` → fails on import.
- [ ] **Step 3:** Implement, with `grey` matching `export_video.greys` applied per pixel through a 256³
      lookup on unique colours (`np.unique` per chunk).
- [ ] **Step 4:** Same command → 5 passed.
- [ ] **Step 5:** Commit: "Convert PokeDreamer chunks to schema-3 for the JEPA".

### Task 2: Builder `scripts/build_compare_sets.py`

**Files:**
- Create: `scripts/build_compare_sets.py`
- Test: `tests/test_build_compare_sets.py`

**Interfaces:**
- Consumes Task 1.
- Produces:
  - `windows(n_frames: int, k: int = 8, share: float = 0.025) -> list[tuple[int, int]]`: evenly
    spaced, the first starting at `n_frames // (2k)` minus half a window.
  - `zone(frame: int, wins, guard: int = 600) -> str` returns `"test"`, `"guard"` or `"train"`.
  - `cap(eps: list, limit: int, rng) -> list`: whole episodes in shuffled order until ≥ limit;
    everything if short.
  - CLI `--out data/compare` writes `train_A.h5`, `train_B.h5`, `train_C.h5`, `test_longplay.h5`,
    `test_branch.h5`, `test_teleport.h5` and `manifest.json` (per file: steps, episodes,
    start_or_pass, source mix).

- [ ] **Step 1: Write failing tests**
  - `test_windows_count_and_size`: `windows(1_000_000)` → 8 windows of 25,000, disjoint, inside range.
  - `test_zone`
  - `test_longplay_steps_split_at_window_edges`: a 1-episode longplay whose `frame_index` crosses a
    window gives test, train and no-guard pieces.
  - `test_branch_in_guard_dropped`
  - `test_teleport_split_by_state`: no `state_id` is in both train and test.
  - `test_cap_keeps_small_sets`
- [ ] **Step 2:** Run → fails.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run → 6 passed. Then run the CLI on real data. Expected: the manifest shows each
      train file ≥ 450,000 steps, and each test file has steps ≤ 20,000 and > 0.
- [ ] **Step 5:** Commit: "Build leak-free train/test sets from three Yellow sources".

### Task 3: Evaluator `scripts/eval_compare.py`

**Files:**
- Create: `scripts/eval_compare.py`
- Test: `tests/test_eval_compare.py`

**Interfaces:**
- Produces:
  - `table(report: dict) -> str`: a markdown table, rows = runs, columns = test set ×
    (pred, tiles, rollout@8, stay@8, map@8).
  - CLI `--runs A=ckptA ... --tests longplay=… branch=… teleport=… --out results/yellow_data_compare.json`.
    For each pair it:
    - builds a loader over all episodes of the test file (`PokeDataset`, bs 64);
    - calls `scripts.train.validate`;
    - runs `scripts/rollout_tiles.py <ckpt> --data <test> --horizon 8 --context 1 --samples 512 --out <tmp>`
      in a subprocess and reads k=1 and k=8 from it.

- [ ] **Step 1:** `test_table_layout`: a fake report with 2 runs × 1 test gives a header and 2 rows,
      with numbers to 3 decimals.
- [ ] **Step 2:** Run → fails.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run → passes. Smoke: `train.py --epochs 1` on a 2,000-step slice of `test_branch.h5`
      into `checkpoints/smoke`, then `eval_compare --runs S=checkpoints/smoke/best.pt` against
      `test_branch.h5` only. Expected: the JSON has finite numbers.
- [ ] **Step 5:** Commit: "Evaluate checkpoints on the shared Yellow test sets".

### Task 4: Run and report

**Files:**
- Create: `~/longplay_vet/wm/run.sh` and `watchdog.sh` (outside the repo), and
  `~/longplay_vet/wm/STATUS.md`.
- Modify: the watcher (scratchpad `tracks_remote.py`, `watch_tracks.py`) to read the `wm` track.

- [ ] **Step 1:** `run.sh`, in screen `wmrun`, runs these in order:
  - train A, B, C (`--checkpoint-dir checkpoints/cmp_{A,B,C} --data-path data/compare/train_{X}.h5 --epochs 3`);
  - then `eval_compare`.

  It appends `exit N` lines to `~/longplay_vet/wm/logs/run.log`.
- [ ] **Step 2:** Watch the first epoch's speed. Expected: ≥ 300 frames/s. If lower, record it, and
      record the new total time in STATUS.
- [ ] **Step 3:** When done, write the table and a 3-line plain reading into STATUS.md, and report it to
      the user.
