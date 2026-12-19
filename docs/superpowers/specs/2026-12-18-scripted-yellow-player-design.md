# Scripted Yellow player: purposeful play across the whole game (A: legs, B: full runs)

Approaches chosen by the user 2026-12-18: **A and B in parallel**.

Mac 2, worktree `~/lepoke-script`, branch `script` (from `wm` ceaac3f).

## Why
The Yellow data has one purposeful playthrough: the verified human longplay. Everything else is random
play: 2.58M branch steps and the 500k teleport set. A world model meant to *play* the game needs purposeful
play in quantity, and eventually hours-long continuity, the memory that PokéWorld (Pokémon Emerald,
Dec 2026) targets.

PokéWorld's data was mostly a scripted player:
- 61 scripted playthroughs, 148 h, 1.5–3.8 h of compute each;
- varying routes, optional trainers, shopping, healing, menus, idling and tall grass;
- every frame's buttons plus 88 RAM fields.

A scripted player gives us exact buttons and game state, no video labeling, and many different
playthroughs.

## Goals
1. **Shared toolkit** used by both A and B:
   - navigation;
   - pacing and variation;
   - text and choices;
   - menus;
   - battles;
   - catching;
   - recording.
2. **A, "legs":** for each of the 2,474 intervals between consecutive saved human states (`k` to `k+1`, 600
   video frames apart):
   - load state `k`;
   - play with the toolkit to the human's situation at `k+1`, with seeded variation;
   - run K attempts per leg, each with its own seed;
   - record every attempt, with a success flag.
3. **B, "full runs":** a new game from power-on, played to the Hall of Fame by chaining legs from **the
   run's own state**.
   - It never reloads human states, except as a counted *resync* fallback.
   - There is a checkpoint after each successful leg.
   - A failed leg (blackout, stuck, over its time budget) rolls back to the checkpoint and retries with a
     new seed, up to R times. After that, it resyncs: it loads human state `k+1` and continues.
   - Target: one run end to end, then N runs.
4. **Output** in the same format as the branch set:
   - PokeDreamer chunks, plus per-frame `held_masks`, per-step RAM probes, a per-step controller tag
     (`nav`, `text`, `menu`, `battle`, `idle`, `replay`) and leg or run ids;
   - a manifest;
   - a report: leg success rate per game segment, steps per CPU-hour, the existing set metrics
     (`compare_dreamer.py`: maps and tiles per 10k, event-flag spread, badges, battle and text share), and
     for B the badge timeline, play time, retries and resyncs.

## Non-goals
Human-like style; LLM agents; Red, Gold or Crystal (they come later, through game profiles); training
models; publishing.

## Anti-goals
- A leg counted as success when it did not reach its target.
- A "full run" that hides resyncs. Every resync is counted and shown, and a run with resyncs is reported as
  `chained`, not `continuous`.
- Taking cores from the Red and Crystal labeling: **4 workers or fewer for A and B together**, `nice -n 19`,
  a memory watchdog, `caffeinate -s -w`, `screen`.

## Constraints
- Emulator: PyBoy in CGB mode, the same setup `scripts/longplay_states.py` used to save the states.
  States are in `~/lepoke-branch/states/longplay/yellow` (manifest `states.json`); read them, never write
  them.
- Human data, read-only:
  - per-frame probes `~/lepoke-branch/data/longplay/probes_yellow.h5` (map, y, x, facing, battle, dialog
    open, badges, party, HP, levels, event-flag count, `probed`);
  - verified labels `labels_yellow.h5` (`buttons_repaired`, `state_writes`).
- Rolling back with emulator save states is allowed: this is training-data generation, not play.
- Data stays on Mac 2 under the git-ignored `data/`. Nothing is committed from `data/`, `states/` or
  `results/`. Nothing is pushed.

## Approaches
- **Chosen: A and B in parallel on one toolkit.**
  - A tests every toolkit piece against real states, leg by leg, so each failure is local and cheap.
  - B chains the same legs into complete playthroughs.
  - Build order: the toolkit and A first, then A's production runs in the background while B is built.
- Dropped: **a goal list written from scratch** (PokéWorld style). It means about 100 hand-coded story goals
  and puzzles, 3+ weeks. The human route already supplies the goals.
- Dropped: **an LLM-agent player**. The user chose the world-model path, and it costs API money.

## Design
### What a leg is
- **Boundaries are quiet points** (the builder's call, after review): the first frame at or after each
  600-frame mark where the player has control. Quiet means:
  - no dialog box, menu or battle;
  - not mid-warp;
  - not mid-step.

  The human's state at a quiet point is made by replaying the verified labels (`buttons_repaired` +
  `state_writes`) from the nearest saved state. This is deterministic, and it is the same replay that made
  the states. So no leg starts or ends inside an interaction, and B never inherits half an interaction.
- **Target** (read from the quiet-point state `q_{k+1}`):
  - map, tile, facing;
  - the full event-flag array (read from the state);
  - **key items in the bag**: the story-gating subset from pret: tickets, keys, Silph Scope, Poké Flute,
    bike and voucher, HMs, fossils, Gold Teeth, Tea;
  - **Pokédex owned count**, required only up to the gates the game checks (e.g. the Flash aide);
  - party count.
- **Success:**
  - same map;
  - tile within the tolerance chosen by the builder (exact or ±1, decided by measuring A);
  - every event flag set at `q_{k+1}` also set;
  - every target key item present;
  - owned count at the gate thresholds;
  - party count at least the target's.

  Ordinary item balls are not required.
- Reached within a **budget** of 3× the human's interval or 1,800 frames, whichever is larger.
- **Leg classes** (the builder's call, after review). Each leg is tagged from the human data and reported
  separately:
  - **`play`:** reproducible by play.
  - **`cut`:** the interval contains a `state_writes` row that rewrites party, bag or position, or a frame
    shift. These stand for video cuts (about 330 across the video): the emulator was patched to match an
    edited video.
  - **`blackout`:** the human blacked out in the interval.

  RNG-only `state_writes` rows do not make a leg `cut`: scripted play never follows the video's random
  numbers.
  - **A** reports success separately per class, and `play` is the headline number.
  - **B** treats a `cut` leg's target as map + flags + key items only, and grinds if under-levelled. It
    treats a `blackout` leg as "reach the human's next quiet point by walking"; a blackout of its own is
    fine.

### Leg plan (`poke/script/plan.py`)
Segment the human interval into phases, using the per-frame probes and labels:
- `walk(to tile)`;
- `interact` (A facing an NPC or object; the human's A press that preceded a flag change or a dialog
  opening);
- `text` (advance);
- `choice` (inside a text phase, the human's exact buttons from prompt open to close: YES/NO, naming,
  multiple choice);
- `battle` (in_battle from start to end; trainer or wild, known from RAM);
- `menu` (a START/PC/shop/bag menu session: the human's exact button segment from open to close);
- `warp` (map change).

Write one plan per leg, as JSON, under `data/scripted/plans/`.

### Toolkit (`poke/script/`)
- `nav.py`:
  - a whole-game walk graph built from every recorded (map, y, x) transition: longplay probes, branch data,
    teleport set (extending `poke.walkmap`), plus warps (`poke.warp` tables);
  - BFS paths, with variation: random tie-breaking among shortest paths, ε-detours, pauses;
  - re-plan when blocked (an NPC in the way).
- `pace.py`: seeded variation knobs:
  - idle probability and length;
  - menu peek (START then B);
  - grass detour probability (wild encounters);
  - text advance timing (an A every 3–12 frames, sometimes B);
  - turn in place.
  The defaults are the builder's choice; every knob is recorded per attempt.
- `battle.py`: a scripted policy that reads RAM (party moves and PP, types, enemy species and HP, from pret
  symbols):
  - pick the move with the best expected damage (type chart from the ROM or pret);
  - switch when fainted;
  - use a potion below a threshold, with some probability;
  - run from wild battles with probability p, unless the plan says catch.
  - **Catch:** when the human's party gained species S in this leg, throw balls at S.
  It replaces `handlers.py`'s A-mashing.
- `exec.py`: runs phases closed-loop on the emulator at one input per frame, with done-ness from RAM and
  per-phase timeouts. `menu` and `choice` phases replay the human's button segment, aligned to when the menu
  or prompt actually opens in this run.
- `record.py`: per-frame buttons, every frame's screen and per-step probes, packed with the existing
  `poke.dreamer.pack` (plus `held_masks`, controller tags, leg and attempt ids, success).

### A driver (`scripts/script_legs.py`)
- Legs `--from/--to`, K attempts each (default 3), seeds recorded.
- Writes `data/scripted/legs/` (chunks + `legs.json`: per leg and attempt, success, frames used, controller
  shares, failure reason).
- Parallel over workers.

### B driver (`scripts/script_runs.py`)
- New game from power-on with the longplay's names (player RED, rival BLUE), text speed as the human set
  it.
- Chain legs 0→2,474 from its own state; a checkpoint state after each successful leg; R retries (default
  5), then a resync.
- Writes `data/scripted/runs/run_NN/` and `run_NN.json` (badge timeline in frames, retries, resyncs and
  where, continuous or chained).
- One run per worker.
- **Quality bar (the user's decision, 2026-12-18):**
  - B must be **continuous (no resyncs) through badge 2** (Misty, Cerulean).
  - **After badge 2, resyncs are allowed**, and every one is counted and located.

  So the toolkit must handle, without help, everything the human did up to badge 2:
  - menus, the shop and the Pokémon Center;
  - catching;
  - enough battling to win the Brock and Misty fights from the run's own party, grinding when it is
    under-levelled.

  Smarter handling for later parts of the game is added only where resyncs cluster: HM teaching and field
  use, party management, purchases by intent.

### Evaluation (`scripts/compare_dreamer.py` + `scripts/script_report.py`)
- A: success rate overall and per game stretch (per badge), failure reasons, steps per CPU-hour.
- B: reach, play time, resyncs.
- Both: set metrics against the branch and teleport sets.

## Order of work
1. Quiet-point states and leg classes. Then the toolkit + plans + A on the legs up to badge 2: measure
   success and fix.
2. A over all legs, in the background.
3. The B driver: run 1 continuous through badge 2 (the bar). Then chained to the end, with resyncs counted.
4. More B runs. Smarter handlers only where resyncs cluster.

## Left to the builder
- phase segmentation thresholds;
- tile tolerance (decided from A's measurements);
- variation defaults;
- battle-policy details;
- menu and choice replay alignment;
- the budget multiplier;
- K and R;
- the worker split between A and B within 4.
