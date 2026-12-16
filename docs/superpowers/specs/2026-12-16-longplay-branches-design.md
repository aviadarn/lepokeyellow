# Longplay branches: world-model data from real states across Yellow

Approved by the user 2026-12-16 ("go"). Track prompt: `~/longplay_vet/PROMPT_branch.md` (Mac 2).

## Why
The goal is a world model that can play the Pokémon games. A labelled longplay is one path through
the game, one player's choices; a world model also needs what happens after other presses. Yellow's
labels now replay the whole video (0–1,485,634, `data/longplay/labels.h5`, 2026-12-15), so the
emulator can rebuild the real state at any moment of a full playthrough: the real party, bag, event
flags and NPCs, from Pallet Town to the Hall of Fame. New play branched from those states gives
exactly-labelled data spread over the whole game, including presses the player never made.

## Goals
1. Save states from the longplay every 600 video frames (about 2,476), each checked against the video
   and described (map, position, party, badges, event-flag count) in a manifest.
2. Re-export the longplay with the finished labels, filling the RAM probes the video-only export left
   unknown (255 / -1).
3. Collect branched play from those states in the PokeDreamer schema of the existing 500k set, plus the
   per-frame held buttons.
4. Pilot of 50,000 steps compared with the 500k teleport-state set; the full size only after the user
   says so.
5. Game-generic: the same tool runs on Red once its labels verify.

## Non-goals
Training a world model; changing the labels; Gen 2; publishing anything.

## Anti-goals
- A state that does not match the video is a bug, never data.
- Nothing derived from the video leaves Mac 2. This data comes from the video's labels, so by the
  repo's own rule it stays local unless the user decides otherwise.
- The data must not crowd the Red and Gen 2 jobs off the machine.

## Constraints
- At most 4 workers, 2 if the load average stays above 18. `nice -n 19`, memory watchdog,
  `caffeinate -s -w <pid>`, long jobs in `screen`.
- Up to 100 GB of disk without asking.
- Read-only on `~/lepokeyellow`; work in `~/lepoke-branch` (branch `branch`).
- Commit locally, push only when asked; `data/`, `states/` and `results/*` are never committed.

## Approaches
- **Chosen: the verifier's own replay.** `scripts/sync_opening.Replayer` driven by `repair_labels.Search.play`
  with the labels' `buttons_repaired` and `state_writes`, the path that verified the whole video in
  2,361 s. It is the only replay that applies the roughly 300 state writes, which are keyed to video
  frames and to the random-draw hooks and offset tracker. A hook writes a state every 600 frames.
- Dropped: **a light replay** of buttons and writes without the video. It is faster, but the writes and
  shifts follow the video's frame offsets and random draws, so it would drift.
- Dropped: **more teleport surgery** (`make_start_states.py`). That is what exists; real states are the
  point.

## Design
1. **States** (`scripts/longplay_states.py`): one replay from power-on.
   - Every 600 video frames it saves `states/longplay/<game>/v<frame>.state`.
   - It checks the state by loading it in a fresh emulator, playing on to the next state's frame
     and judging against the video.
   - It records `poke.dreamer.probe` plus badges in `results/longplay_states_<game>.json`.
2. **RAM probes for the export:** the same replay records the probe at each 24-frame step start.
   `scripts/export_video.py` reads them in place of 255 / -1.
3. **Branches** (`scripts/collect_dreamer.py --manifest results/longplay_states_<game>.json`):
   - the existing sticky-random and frontier policies, alternating;
   - 500-step episodes, dealt round-robin over the states;
   - chunks in the existing schema, plus `held` (T, 24) per-frame masks;
   - `data/branches/<game>/`.
4. **Pilot:** 50,000 steps on 4 workers. Report maps and (map, y, x) cells reached, battle share,
   menus, distinct event-flag counts, disk per 10k steps and steps per CPU-hour, against the 500k set.

## Left to the builder
Hook placement inside `Search.play`, the manifest's exact fields, and how the state check is spread over
workers.
