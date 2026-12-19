# Scripted Yellow Player, Part 1 (toolkit + A to badge 2) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A scripted player that, from each verified human quiet-point state up to badge 2, plays its own
varied way to the human's next quiet point and records exact buttons, frames and RAM.

**Architecture:**
- One more replay of the verified longplay writes quiet-point states and a per-frame RAM trace.
- Legs are planned offline from the trace.
- A toolkit (navigation, pacing, battle, executor, recorder) plays each leg in PyBoy.
- A driver runs K seeded attempts per leg on a few workers.

**Tech Stack:** Python 3.13, PyBoy (CGB), numpy, h5py, pytest. Repo `~/lepoke-script` on Mac 2 (branch
`script`). Run as `.venv/bin/python -m pytest` and `.venv/bin/python -I -m scripts.<name>`.

**Spec:** `docs/superpowers/specs/2026-12-18-scripted-yellow-player-design.md`

## Global Constraints
- Mac 2 over ssh: `ssh -o HostKeyAlias=aviads-macbook-pro -i ~/.ssh/id_ed25519_mac2 aviadarnias@100.106.227.22`
  (if the LAN works, `aviadarnias@192.168.1.151` with the same flags).
- Human inputs (read-only symlinks in `data/human/`):
  - `labels_yellow.h5` (`buttons_repaired`, `state_writes`);
  - `probes_yellow.h5`;
  - `video.h5`;
  - `states/` (`states.json`).

  Never write through them.
- **Jobs:** `nice -n 19`, `caffeinate -s -w <pid>`, `screen`, a memory watchdog (copy
  `~/longplay_vet/wm/job.sh`'s pattern into `~/longplay_vet/script/job.sh`), at most **4 workers** in total.
  The status file is `~/longplay_vet/script/STATUS.md`. Each job log ends with an `exit N` line.
- Never commit `data/`, `states/`, `results/` or ROMs. Commit code and tests locally. No push.
- RAM addresses come only through `poke.profile.addr("<symbol>")` (pret symbols), never as literals.
- Recording format matches `scripts/collect_branches.py`:
  - PokeDreamer chunks via `poke.dreamer.pack`;
  - 24-frame steps, where `obs` is each step's first frame;
  - `held_masks` (T, 24);
  - per-step action from the held masks with `scripts/export_video.choose`;
  - plus `controller_ids` (u1), `leg_ids` (u16), `attempt_ids` (u8), `success` (bool per step,
    copied from its attempt).
- Leg success is exactly the spec's: map, tile within tolerance (start with **exact**), event flags ⊇
  target, key items ⊇ target, owned count at the gate thresholds, party count ≥ target. Budget:
  `max(3 × human frames, 1800)`.

## Review Focus
1. A leg whose start state is already at the target (zero-length human interval) must count as success
   with zero frames, not crash. Test: `test_zero_length_leg_succeeds`.
2. A text phase that contains a YES/NO or naming prompt must replay the human's exact choice buttons,
   never mash A. Test: `test_choice_phase_replays_human_buttons`.
3. When an NPC blocks the BFS path, the walker re-plans or waits; it never pushes into the NPC until the
   budget runs out. Test: `test_walker_replans_around_blocked_tile`.
4. Wild battles in a leg whose human interval had none must still end: the battle policy fights or runs.
   They must not be counted as failures by themselves. Test: `test_unplanned_wild_battle_is_handled`.
5. A leg whose class is `cut` or `blackout` is reported in its own column and never mixed into the
   `play` success rate. Test: `test_report_separates_leg_classes`.

---

### Task 1: Quiet-point states + per-frame trace (one replay)

**Files:**
- Create: `poke/script/__init__.py`, `poke/script/quiet.py`
- Modify: `poke/longplay.py` (`StateSaver` gains `when: Callable[[], bool] | None`)
- Modify: `scripts/longplay_states.py` (`--quiet`, `--trace PATH`)
- Test: `tests/test_script_quiet.py`

**Interfaces:**
- Produces:
  - `quiet(env) -> bool`: not in battle (`wIsInBattle`), no dialog (`poke.ram.dialog_open`), window
    hidden (`hWY` ≥ 0x90), `wJoyIgnore == 0`, `wWalkCounter == 0`,
    `wSimulatedJoypadStatesIndex == 0`;
  - `TRACE_FIELDS`: per video frame u8/u16 arrays `map, y, x, facing, battle, dialog, window(hWY),
    joy_ignore, walk_counter, menu_item(wCurrentMenuItem), text_box_id, held(buttons pressed this frame),
    quiet`;
  - states in `states/longplay/yellow_quiet/` with `states.json` (the same row shape, plus `quiet: true`);
  - the trace in `data/human/trace_yellow.h5` (a real file, not a symlink).

- [ ] **Step 1:** Write the tests: `test_quiet_requires_every_condition` (a fake env with `read_ram`;
      flipping any one condition makes `quiet` False) and `test_state_saver_waits_for_when` (a fake
      live/checker; with `when` False on the mark frame and True 3 frames later, the row's `video_frame`
      is the later one).
- [ ] **Step 2:** Run them. Expected: FAIL (import error).
- [ ] **Step 3:** Implement `quiet`, `StateSaver(when=...)`, and in `longplay_states.py` the `--quiet`
      saver and a `--trace` writer (columns appended per frame, flushed every 50k frames).
- [ ] **Step 4:** `pytest tests/test_script_quiet.py tests/test_longplay*.py -q`. Expected: all pass.
- [ ] **Step 5:** Commit: "Quiet-point states and a per-frame RAM trace from the longplay replay".
- [ ] **Step 6:** Run it on Mac 2 in screen `scriptstates`:
      `--every 600 --quiet --trace data/human/trace_yellow.h5 --out states/longplay/yellow_quiet
      --labels data/human/labels_yellow.h5 --video data/human/video.h5`.
      Expected: the whole video stays in sync; ≥ 2,470 states; every state `quiet` and `reload_ok`; the
      trace has 1,485,634 rows.

### Task 2: Leg table

**Files:**
- Create: `poke/script/legs.py`, `scripts/script_leg_table.py`
- Test: `tests/test_script_legs.py`

**Interfaces:**
- Consumes: Task 1's states and trace; `labels_yellow.h5` `state_writes` (rows `frame, address, value`;
  address −1 means a shift).
- Produces:
  - `KEY_ITEMS: frozenset[int]`, the pret item ids of: OAK's PARCEL, TOWN MAP, BICYCLE, BIKE VOUCHER,
    S.S.TICKET, SECRET KEY, CARD KEY, LIFT KEY, SILPH SCOPE, POKé FLUTE, GOLD TEETH, COIN CASE,
    HELIX/DOME FOSSIL, OLD AMBER, HM01–HM05;
  - `target_of(env) -> dict`: `{map, y, x, facing, event_flags(hex), key_items(sorted list),
    owned(int), party(int)}`;
  - `leg_class(writes_in_interval, hp_trace) -> "play" | "cut" | "blackout"`. `cut` means any write to
    party, bag or position addresses, or any shift. `blackout` means every party member at 0 HP on some
    frame. RNG-only writes stay `play`;
  - `data/scripted/legs.json`: per leg `{k, state, f0, f1, cls, target, badges_at_end}`;
  - `BADGE2_LEG`: the last leg index whose `badges_at_end < 2`, plus one.
- [ ] **Step 1:** Write the tests:
  - `test_leg_class_rng_only_is_play`;
  - `test_leg_class_party_write_is_cut`;
  - `test_leg_class_shift_is_cut`;
  - `test_leg_class_all_fainted_is_blackout`;
  - `test_target_reads_key_items_only` (a fake bag with a POTION and the CARD KEY → `[CARD KEY id]`).
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement. `target_of` reads the state by loading it into a headless `PokeEnv`.
- [ ] **Step 4:** Tests pass, then run the CLI. Expected: `legs.json` with N−1 legs; print the counts per
      class and `BADGE2_LEG`.
- [ ] **Step 5:** Commit: "Leg table: targets, classes and the badge-2 boundary".

### Task 3: Leg plans from the trace

**Files:**
- Create: `poke/script/plan.py`
- Test: `tests/test_script_plan.py`

**Interfaces:**
- Consumes: the trace (Task 1), `labels_yellow.h5` `buttons_repaired`, `legs.json`.
- Produces:
  - `@dataclass Phase(kind: str, f0: int, f1: int, dest: tuple[int, int, int] | None = None,
    buttons: list[int] | None = None, facing: int | None = None)`.
  - `kind` is one of `walk, interact, text, choice, menu, battle, idle`.
  - `phases(trace, buttons, f0, f1) -> list[Phase]`. Each frame is classed battle > text (dialog) >
    menu (window shown, no dialog) > walk (position changed within the phase) > idle. Runs of a class
    merge into one phase.
  - `interact` is an A press (from `buttons`) on the frame before a text phase opens while the player
    stood still. It records `facing`.
  - Inside a text phase, a stretch where `menu_item` moves or `text_box_id` names a YES/NO or naming box
    becomes `choice`, holding the human's exact `buttons[f0:f1]`.
  - `menu` phases hold the human's exact buttons.
- [ ] **Step 1:** Write the tests, on synthetic traces:
  - `test_walk_then_interact_then_text`;
  - `test_choice_phase_replays_human_buttons` (the phase's `buttons` equal the slice);
  - `test_battle_wins_over_dialog`;
  - `test_zero_length_leg_has_no_phases`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them. Expected: PASS. Then write `data/scripted/plans/leg_XXXX.json` for legs
      `< BADGE2_LEG` and print the phase-kind counts.
- [ ] **Step 5:** Commit: "Leg plans: phases from the human trace".

### Task 4: Navigation

**Files:**
- Create: `poke/script/nav.py`
- Test: `tests/test_script_nav.py`

**Interfaces:**
- Produces:
  - `WalkGraph.build(trace_path, extra_paths: list[Path]) -> WalkGraph`. Edges come from consecutive
    frames on the same map with one-tile moves (trace), the branch and teleport chunks' `map_ids/ys/xs`
    (one-tile moves only), and `poke.warp.read_maps` warps (map-crossing edges).
  - `path(graph, start: (map, y, x), goal: (map, y, x), rng, epsilon: float) -> list[(map, y, x)]`:
    BFS with random tie-breaking among the shortest; with probability `epsilon` it takes a detour
    through a random neighbor.
  - `graph.save/load` (npz).
- [ ] **Step 1:** Write the tests:
  - `test_path_respects_walls`;
  - `test_tie_break_varies_with_seed`;
  - `test_walker_replans_around_blocked_tile` (block a tile and re-plan → a different path, or None
    when there is no route);
  - `test_warp_edge_crosses_maps`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them. Expected: PASS. Build the graph from the real data and print the maps and
      edges covered.
- [ ] **Step 5:** Commit: "Whole-game walk graph and varied paths".

### Task 5: Pacing knobs

**Files:**
- Create: `poke/script/pace.py`
- Test: `tests/test_script_pace.py`

**Interfaces:**
- Produces: `@dataclass Pace(idle_p=0.03, idle_frames=(10, 120), peek_p=0.01, grass_p=0.05,
  text_gap=(3, 12), b_for_text_p=0.2, turn_p=0.02, epsilon=0.1)` and
  `Pace.sample(rng) -> Pace`, which jitters each knob ±50% within sane bounds.
- [ ] **Step 1:** Write `test_sample_is_seeded` and `test_sample_stays_in_bounds`.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them. Expected: PASS.
- [ ] **Step 5:** Commit: "Seeded pacing and variation knobs".

### Task 6: Battle policy

**Files:**
- Create: `poke/script/battle.py`
- Test: `tests/test_script_battle.py`

**Interfaces:**
- Produces: `choose_battle_input(env, rng, catch_species: int | None, run_p: float) -> list[int]`,
  the button sequence for the current battle menu state.
  - FIGHT → the move with the highest `power × type effectiveness` and PP > 0. Move data and the type
    chart are read from the ROM via pret symbols (`Moves`, `TypeEffects`).
  - Run from a wild battle with probability `run_p` unless `catch_species` matches the enemy.
  - When catching, throw the best ball in the bag.
  - On a faint prompt, switch to the first conscious member.
  - Use a POTION when HP < 25%, with probability 0.5, if one is in the bag.
- [ ] **Step 1:** Write the tests, on a fake env with scripted RAM:
  - `test_picks_super_effective_move`;
  - `test_skips_zero_pp`;
  - `test_runs_from_wild_with_seeded_probability`;
  - `test_throws_ball_at_catch_species`;
  - `test_unplanned_wild_battle_is_handled` (it returns a non-empty sequence every turn).
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them. Expected: PASS.
- [ ] **Step 5:** Commit: "Scripted battle policy from RAM and ROM tables".

### Task 7: Executor + recorder

**Files:**
- Create: `poke/script/exec.py`, `poke/script/record.py`
- Test: `tests/test_script_exec.py`

**Interfaces:**
- Consumes: Tasks 2–6.
- Produces:
  - `Recorder(pyboy)`: `press(mask: int)` advances one frame with that held mask and records the frame,
    mask and controller tag. `arrays() -> dict` gives the PokeDreamer step arrays plus the extras in the
    Global Constraints.
  - `run_leg(state_path, plan: list[Phase], target: dict, pace: Pace, rng, budget: int,
    graph: WalkGraph) -> (success: bool, reason: str, arrays: dict)`.
    - `walk` follows `path(...)` tile by tile, re-planning when the position doesn't change for 32
      frames.
    - `interact` faces and presses A.
    - `text` advances with `pace.text_gap` timing.
    - `choice` and `menu` replay the human's buttons, starting on the frame the window opens in this run.
    - `battle` loops `choose_battle_input` until `wIsInBattle == 0`.
    - Idle, peek, grass and turn variations are inserted between phases.
    - `success` is checked against `target` after the last phase, and on every quiet frame.
- [ ] **Step 1:** Write the tests:
  - `test_zero_length_leg_succeeds` (start state already at target → `(True, "at_target", ...)` with no
    frames);
  - `test_recorder_arrays_shape`;
  - `test_budget_stops_a_stuck_leg` (a plan that walks into a wall → `(False, "budget", ...)` within
    the budget).

  Use real PyBoy on the first quiet state; mark the tests slow but keep them in the suite.
- [ ] **Step 2:** Run them. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run them. Expected: PASS.
- [ ] **Step 5:** Commit: "Leg executor and recorder".

### Task 8: A driver + report

**Files:**
- Create: `scripts/script_legs.py`, `scripts/script_report.py`
- Test: `tests/test_script_report.py`

**Interfaces:**
- `script_legs.py --from 0 --to BADGE2_LEG --attempts 3 --workers 2 --out data/scripted/legs_badge2`:
  - one job per (leg, attempt);
  - seed = `leg * 100 + attempt`;
  - writes `episodes/leg_XXXX_aY.npz` and `legs.json` rows
    `{leg, attempt, cls, success, reason, frames, controller_share, pace}`;
  - packs the chunks at the end.
- `script_report.py DIR` prints and writes `report.json`:
  - success rate per class (the headline is `play`);
  - success per badge stretch;
  - the top failure reasons;
  - steps per CPU-hour;
  - plus `scripts/compare_dreamer.py` metrics for the chunks.
- [ ] **Step 1:** Write `test_report_separates_leg_classes` (rows with mixed classes → `play` rate
      computed from `play` rows only).
- [ ] **Step 2:** Run it. Expected: FAIL.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run it. Expected: PASS. Then run the A driver on legs `0..BADGE2_LEG` in screen
      `scriptA`, with 2 workers. Expected: the report exists, with a `play` success rate. Record the
      numbers and the top failure reasons in `~/longplay_vet/script/STATUS.md`.
- [ ] **Step 5:** Commit: "A driver and report: scripted legs to badge 2".
