"""Export the labelled longplay as training data, in two formats.

Inputs: data/longplay/video.h5 (frames) and data/longplay/labels.h5 (the
IDM's per-frame buttons, poke.synth.BUTTONS order). The buttons exported are
the best each frame has: `buttons_repaired` where scripts/repair_labels.py
verified them against the emulator (`verified` True, confidence 1), else
`buttons_ruled` (scripts/check_labels.py: every answered ▼ has a press),
else the decoded ones. Each step also counts `rule_events` (steps and ▼
answers the screen shows inside it), `rule_unexplained` (those of them the
model's own labels failed) and `rule_fixed` (frames the rules changed; a
text fix can land in the step before its answer).

Segments: the video is split wherever the cut head fires (cut_p > 0.5) or a
frame is unreadable (labels state 255); no step spans a split.

1. PokeDreamer schema (data/longplay/pokedreamer/transitions_XXXX.npz),
   the same arrays as poke.dreamer.SCHEMA's PokeDreamer block:
     * one step = 24 video frames (= game frames), obs = the step's first frame;
     * action = the step's press: the earliest A / B / START onset, else the
       direction held longest if held >= 8 frames, else pass. SELECT is not
       in PokeDreamer's action set and becomes pass (counted);
     * RAM probes cannot be read off a video: without `--probes`, map_ids /
       xs / ys / facings / badges are 255 and the HP arrays -1, with
       `probes_known` False, and rewards are 0. With `--probes` (the labels
       replayed in the emulator, scripts/longplay_states.py) every probe of
       poke.dreamer is filled, plus party_counts / party_levels /
       event_flag_counts and real rewards with their components;
     * extra: `frame_index` (video frame of obs), `segment_ids`,
       `held_masks` (N, 24) u1 -- the per-frame labels the action was
       chosen from, nothing thrown away -- `action_confidence`,
       `verified` (every frame of the step replay-verified, buttons alone)
       and `verified_mode` (0 unchecked, 1 verified, 2 verified given
       recorded state writes: scripts/repair_labels.py resyncs).
2. lepokeyellow SCHEMA 3 (data/longplay/longplay_schema3.h5) through
   poke.writer.EpisodeWriter: 60-frame steps, grey frames, one action of
   noop/up/down/left/right/a/b chosen the same way (START/SELECT -> noop).
   The env's step is hold 20 + settle 40; a human hold need not fit that, so
   `action_confidence` is written beside it and the attrs say what this is.

  uv run python -m scripts.export_video
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

from poke.dreamer import CHUNK_STEPS, PASS
from poke.synth import BUTTONS

STEP = 24
OBS_BATCH = 512
LONG_HOLD = 8
#: poke.synth.BUTTONS index -> PokeDreamer action index.
TO_DREAMER = {"down": 0, "left": 1, "right": 2, "up": 3, "a": 4, "b": 5, "start": 6}
DIRECTIONS = ("up", "down", "left", "right")
TAPS = ("a", "b", "start")
#: DMG greys the repo's frames use, and the CGB-colour -> grey rule.
DMG_GREYS = np.array([0, 85, 153, 255])


def segments(cut_p: np.ndarray, state: np.ndarray, min_frames: int) -> list[tuple[int, int]]:
    """[start, stop) runs with no cut and no unreadable frame."""
    broken = (cut_p > 0.5) | (state == 255).all(axis=1)
    edges = np.flatnonzero(broken)
    bounds, start = [], 0
    for edge in list(edges) + [len(cut_p)]:
        if edge - start >= min_frames:
            bounds.append((start, int(edge)))
        start = int(edge) + 1 if edge < len(cut_p) and (state[edge] == 255).all() else int(edge)
    return bounds


def choose(held: np.ndarray, held_p: np.ndarray, before: np.ndarray, names=BUTTONS):
    """One action for a block of frames: (button name or None, confidence).

    held: (T, 8) bool; before: (8,) bool, the frame before the block (so a
    press that started earlier is not an onset here).
    """
    previous = np.vstack([before[None], held[:-1]])
    onsets = held & ~previous
    first = {}
    for k, name in enumerate(names):
        hits = np.flatnonzero(onsets[:, k])
        if hits.size:
            first[name] = int(hits[0])
    taps = [name for name in TAPS if name in first]
    if taps:
        name = min(taps, key=lambda n: first[n])
        k = names.index(name)
        return name, float(held_p[first[name], k])
    counts = {name: int(held[:, names.index(name)].sum()) for name in DIRECTIONS}
    name = max(counts, key=counts.get)
    if counts[name] >= LONG_HOLD:
        k = names.index(name)
        return name, float(held_p[held[:, k], k].mean())
    # Nothing pressed: confidence that everything really was released.
    return None, float(1 - held_p.max(axis=1).mean())


def greys(colours: np.ndarray) -> np.ndarray:
    """Per-colour DMG grey, by luminance. Approximate: Yellow's CGB palettes
    do not always order the way the DMG shades of the same tiles do."""
    luminance = colours.astype(np.float32) @ np.array([0.299, 0.587, 0.114])
    return DMG_GREYS[np.abs(luminance[:, None] - DMG_GREYS[None]).argmin(1)].astype(np.uint8)


def frames_at(video, refs, colours, index: np.ndarray) -> np.ndarray:
    rows = refs[index]
    low = int(rows.min())
    block = video["uframes"][low:int(rows.max()) + 1]
    return colours[block[rows - low]]


def label_arrays(labels):
    """(held (N, 8) bool, confidence source (N, 8) f4, verified (N,) bool,
    rule_changed (N,) bool, rule_event (N,) bool, rule_unexplained (N,) bool).

    Buttons come from the best source each frame has: the emulator-repaired
    labels where `verified`, else the rule-checked ones (`buttons_ruled`,
    scripts/check_labels.py), else the decoded ones; labels files from before
    decoding fall back to held_p > 0.5. Verified frames are certain: their
    held_p is replaced by the held bits.
    """
    held_p = labels["held_p"][:].astype(np.float32)
    n = len(held_p)
    verified = labels["verified"][:] if "verified" in labels else np.zeros(n, bool)
    # Buttons verified given recorded state writes are checked as well.
    checked = verified | (labels["verified_resync"][:] if "verified_resync" in labels
                          else np.zeros(n, bool))
    key = "buttons_ruled" if "buttons_ruled" in labels else "buttons"
    if key in labels:
        masks = labels[key][:].astype(np.int64)
        if "buttons_repaired" in labels:
            masks[checked] = labels["buttons_repaired"][:][checked]
        held = ((masks[:, None] >> np.arange(8)) & 1).astype(bool)
    else:
        held = held_p > 0.5
    held_p[checked] = held[checked]
    changed = labels["rule_changed"][:] if "rule_changed" in labels else np.zeros(n, bool)
    events = labels["rule_event"][:] if "rule_event" in labels else np.zeros(n, bool)
    unexplained = labels["rule_unexplained"][:] if "rule_unexplained" in labels else np.zeros(n, bool)
    return held, held_p, verified, changed, events, unexplained


def verified_modes(labels) -> np.ndarray:
    """(N,) int8 per frame: 0 unchecked, 1 verified (buttons alone), 2
    verified given recorded state writes (`verified_resync`)."""
    n = len(labels["held_p"])
    modes = np.zeros(n, np.int8)
    if "verified" in labels:
        modes[labels["verified"][:]] = 1
    if "verified_resync" in labels:
        modes[labels["verified_resync"][:]] = 2
    return modes


def _step_mode(modes: np.ndarray) -> int:
    """A step's mode: 0 if any frame is unchecked, else 2 if any needed state
    writes, else 1."""
    return 0 if (modes == 0).any() else int(modes.max())


RAM_KEYS = ("map_ids", "xs", "ys", "facings", "in_battles", "dialog_opens", "badges",
            "party_hps", "party_max_hps", "party_counts", "party_levels", "event_flag_counts")


def export_dreamer(video, labels, bounds, out: Path, probes=None) -> dict:
    """`probes`: per video frame RAM probes from replaying the labels
    (scripts/longplay_states.py's h5: poke.longplay.PROBES plus `probed`).
    With them every step carries its RAM fields (`probes_known` where that
    frame was read, not passed by a frame shift) and real rewards, as
    poke.dreamer's: rewards[t] is what the step earned, from its first frame
    to the next step's."""
    from poke.dreamer import REWARD_WEIGHTS, RewardTracker

    if probes is not None:
        probes = {k: np.asarray(probes[k][:]) for k in RAM_KEYS + ("probed",)}
    refs = video["frame_ref"][:]
    colours = video["colours"][:]
    held, held_p, verified, changed, events, unexplained = label_arrays(labels)
    modes = verified_modes(labels)
    out.mkdir(parents=True, exist_ok=True)
    rows: dict[str, list] = {k: [] for k in ("obs", "actions", "episode_starts", "frame_index",
                                               "segment_ids", "held_masks", "action_confidence",
                                               "verified", "verified_mode", "rule_events",
                                               "rule_fixed", "rule_unexplained",
                                               "probes_known", "reward_explore", "reward_level",
                                               "reward_badge", "reward_event", "probe_frame")}
    written, select_dropped, steps = [], 0, 0

    def flush(final=False):
        nonlocal rows
        n = len(rows["actions"])
        while n >= CHUNK_STEPS or (final and n):
            take = min(n, CHUNK_STEPS)
            arrays = {
                "obs": np.stack(rows["obs"][:take]),
                "actions": np.array(rows["actions"][:take], np.uint8),
                "rewards": np.zeros(take, np.float32),
                "episode_starts": np.array(rows["episode_starts"][:take], bool),
                "map_ids": np.full(take, 255, np.uint8), "xs": np.full(take, 255, np.uint8),
                "ys": np.full(take, 255, np.uint8), "facings": np.full(take, 255, np.uint8),
                "in_battles": np.zeros(take, bool), "dialog_opens": np.zeros(take, bool),
                "badges": np.full(take, 255, np.uint8),
                "party_hps": np.full((take, 6), -1, np.int16),
                "party_max_hps": np.full((take, 6), -1, np.int16),
                "probes_known": np.array(rows["probes_known"][:take], bool),
                "frame_index": np.array(rows["frame_index"][:take], np.int32),
                "segment_ids": np.array(rows["segment_ids"][:take], np.int32),
                "held_masks": np.stack(rows["held_masks"][:take]).astype(np.uint8),
                "action_confidence": np.array(rows["action_confidence"][:take], np.float16),
                "verified": np.array(rows["verified"][:take], bool),
                "verified_mode": np.array(rows["verified_mode"][:take], np.uint8),
                "rule_events": np.array(rows["rule_events"][:take], np.uint8),
                "rule_fixed": np.array(rows["rule_fixed"][:take], np.uint8),
                "rule_unexplained": np.array(rows["rule_unexplained"][:take], np.uint8),
            }
            if probes is not None:
                at = np.array(rows["probe_frame"][:take], np.int64)
                for key in RAM_KEYS:
                    arrays[key] = probes[key][at]
                for c in ("explore", "level", "badge", "event"):
                    arrays[f"reward_{c}"] = np.array(rows[f"reward_{c}"][:take], np.float32)
                arrays["rewards"] = sum(np.float32(REWARD_WEIGHTS[c]) * arrays[f"reward_{c}"]
                                        for c in ("explore", "level", "badge", "event")
                                        ).astype(np.float32)
            path = out / f"transitions_{len(written) + 1:04d}.npz"
            np.savez_compressed(path, **arrays)
            written.append(str(path))
            rows = {k: v[take:] for k, v in rows.items()}
            n -= take

    bits = 1 << np.arange(8)
    for segment, (start, stop) in enumerate(bounds):
        starts = np.arange(start, stop - STEP + 1, STEP)
        if not len(starts):
            continue
        tracker = None
        if probes is not None:
            tracker = RewardTracker()
            tracker.start({key: probes[key][start] for key in RAM_KEYS})
        for k, s in enumerate(starts):
            # Read OBS_BATCH steps' frames at a time and flush full chunks as
            # they fill: one read per segment spans every unique frame in it
            # (all 12 GB of uframes if the video has few cuts).
            if k % OBS_BATCH == 0:
                obs = frames_at(video, refs, colours, starts[k:k + OBS_BATCH])
                flush()
            block = held[s:s + STEP]
            before = held[s - 1] if s > start else np.zeros(8, bool)
            name, confidence = choose(block, held_p[s:s + STEP], before)
            if name is None and block[:, BUTTONS.index("select")].any():
                select_dropped += 1
            rows["obs"].append(obs[k % OBS_BATCH])
            rows["actions"].append(PASS if name is None else TO_DREAMER[name])
            rows["episode_starts"].append(k == 0)
            rows["frame_index"].append(int(s))
            rows["segment_ids"].append(segment)
            rows["held_masks"].append((block * bits).sum(1))
            rows["action_confidence"].append(confidence)
            rows["verified"].append(bool(verified[s:s + STEP].all()))
            rows["verified_mode"].append(_step_mode(modes[s:s + STEP]))
            rows["rule_events"].append(int(events[s:s + STEP].sum()))
            rows["rule_fixed"].append(int(changed[s:s + STEP].sum()))
            rows["rule_unexplained"].append(int(unexplained[s:s + STEP].sum()))
            rows["probe_frame"].append(int(s))
            rows["probes_known"].append(bool(probes is not None and probes["probed"][s]))
            earned = (tracker.step({key: probes[key][min(s + STEP, stop - 1)] for key in RAM_KEYS})
                      if tracker is not None else dict.fromkeys(("explore", "level", "badge",
                                                                 "event"), 0.0))
            for c, value in earned.items():
                rows[f"reward_{c}"].append(value)
            steps += 1
        flush()
    flush(final=True)
    return {"steps": steps, "chunks": len(written), "select_only_steps_as_pass": select_dropped,
            "verified_steps": int(sum(int(np.load(w)["verified"].sum()) for w in written)),
            "resync_verified_steps": int(sum(int((np.load(w)["verified_mode"] == 2).sum())
                                             for w in written))}


def export_schema3(video, labels, bounds, path: Path) -> dict:
    from poke.actions import ACTIONS, to_multihot
    from poke.writer import EpisodeWriter

    refs = video["frame_ref"][:]
    grey = greys(video["colours"][:])
    held, held_p, verified, changed, events, unexplained = label_arrays(labels)
    modes = verified_modes(labels)
    confidence, checked, rule_events, rule_fixed, rule_unexplained = [], [], [], [], []
    step_modes = []
    with EpisodeWriter(path, rom="pokeyellow.gbc", state="pokeyellow.gbc", act_frames=60,
                       seed=0, game="yellow", task="longplay_video") as writer:
        for start, stop in bounds:
            starts = np.arange(start, stop - 60 + 1, 60)
            if len(starts) < 2:
                continue
            for s in starts:
                before = held[s - 1] if s > start else np.zeros(8, bool)
                name, conf = choose(held[s:s + 60], held_p[s:s + 60], before)
                action = ACTIONS.index(name) if name in ACTIONS else ACTIONS.index("noop")
                rows = refs[[s]]
                frame = grey[video["uframes"][int(rows[0])]][..., None]
                writer.add_step(frame, to_multihot(action), party_count=255)
                confidence.append(conf)
                checked.append(bool(verified[s:s + 60].all()))
                step_modes.append(_step_mode(modes[s:s + 60]))
                rule_events.append(int(events[s:s + 60].sum()))
                rule_fixed.append(int(changed[s:s + 60].sum()))
                rule_unexplained.append(int(unexplained[s:s + 60].sum()))
            writer.end_episode(kind="video", name=f"segment_{start}")
    with h5py.File(path, "a") as h5:
        h5["action_confidence"] = np.array(confidence, np.float16)
        h5["verified"] = np.array(checked, bool)
        h5["verified_mode"] = np.array(step_modes, np.uint8)
        h5["rule_events"] = np.array(rule_events, np.uint8)
        h5["rule_fixed"] = np.array(rule_fixed, np.uint8)
        h5["rule_unexplained"] = np.array(rule_unexplained, np.uint8)
        h5.attrs["source"] = "video:aqr_YgqF2vM, IDM labels"
        h5.attrs["note"] = ("60-frame steps cut from human play, not env steps; party_counts "
                            "255 = unknown; location -1; state_sha1 is a placeholder")
    return {"steps": len(confidence), "verified_steps": int(sum(checked)),
            "resync_verified_steps": int(sum(m == 2 for m in step_modes))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", default="data/longplay/video.h5")
    parser.add_argument("--labels", default="data/longplay/labels.h5")
    parser.add_argument("--out", default="data/longplay")
    parser.add_argument("--min-segment", type=int, default=240, help="frames")
    parser.add_argument("--probes", default=None,
                        help="per-frame RAM probes from replaying the labels "
                             "(scripts/longplay_states.py: data/longplay/probes_<game>.h5)")
    args = parser.parse_args()

    out = Path(args.out)
    with h5py.File(args.video) as video, h5py.File(args.labels) as labels:
        n = len(labels["held_p"])
        # Confirmed cuts when the labels have them (label_video.confirm_cuts).
        cut = labels["cut"][:] if "cut" in labels else labels["cut_p"][:]
        bounds = segments(cut.astype(np.float32), labels["state"][:],
                          args.min_segment)
        print(f"{len(bounds)} segments covering {sum(b - a for a, b in bounds)} of {n} frames",
              flush=True)
        report = {"segments": len(bounds),
                  "frames_in_segments": int(sum(b - a for a, b in bounds)),
                  "frames": int(n)}
        probes = h5py.File(args.probes) if args.probes else None
        report["pokedreamer"] = export_dreamer(video, labels, bounds, out / "pokedreamer", probes)
        report["probes"] = args.probes
        print("pokedreamer:", report["pokedreamer"], flush=True)
        report["schema3"] = export_schema3(video, labels, bounds, out / "longplay_schema3.h5")
        print("schema3:", report["schema3"], flush=True)
    (out / "export.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
