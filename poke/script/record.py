"""Frame-by-frame recorder for the scripted player, in PokeDreamer's schema.

The executor presses one held-button mask per emulator frame through
`Recorder.press`. Every frame's mask and controller tag are kept; every 24
frames make one PokeDreamer step (poke/dreamer.py), as scripts/collect_branches.py
writes them:

  * obs[t] and every RAM probe [t] are read BEFORE the step's first frame is
    pressed (only the frame before a step boundary is rendered);
  * actions[t] is the step's press, from its 24 held masks with
    scripts/export_video.choose (the earliest A / B / START onset, else the
    direction held >= 8 frames, else pass);
  * rewards[t] and its components are what the step earned (RewardTracker),
    from its first frame to the next step's first frame;
  * policy_ids = SCRIPTED_POLICY; state_ids = the start state's index.

Extras (EXTRA, for poke.dreamer.pack): held_masks (T, 24) u1 (poke.synth.BUTTONS
bits), controller_ids u1 (CONTROLLERS index: the tag most of the step's frames
carry), leg_ids u16, attempt_ids u8, success bool (the attempt's, on every step).

`arrays()` first completes the last step with released frames (tag "idle"), so
every step's 24 frames were really played and replaying `held_masks` from the
state reproduces `obs`.
"""

from __future__ import annotations

from collections import Counter

import numpy as np

from poke.dreamer import (EpisodeBuffer, PASS, RewardTracker, TICKS_PER_ACTION, probe)
from poke.longplay import probe_ram
from poke.synth import BUTTONS, Pad

#: Who chose a frame's buttons. replay = the human's exact choice/menu buttons.
CONTROLLERS = ("nav", "text", "menu", "battle", "idle", "replay")
#: policy_ids value of scripted play (poke/dreamer_policies.py uses 0 and 1).
SCRIPTED_POLICY = 2
EXTRA = {"held_masks": (np.uint8, (TICKS_PER_ACTION,)),
         "controller_ids": (np.uint8, ()),
         "leg_ids": (np.uint16, ()),
         "attempt_ids": (np.uint8, ()),
         "success": (np.bool_, ())}


def step_action(block: np.ndarray, before: int) -> int:
    """PokeDreamer action index of one step's 24 held masks (`before`: the mask
    held on the frame before the step), via scripts/export_video.choose."""
    from scripts.export_video import TO_DREAMER, choose

    bits = (np.asarray(block, np.int64)[:, None] >> np.arange(len(BUTTONS))) & 1
    prev = (int(before) >> np.arange(len(BUTTONS))) & 1
    name, _ = choose(bits.astype(bool), bits.astype(np.float32), prev.astype(bool))
    return PASS if name is None else TO_DREAMER[name]


class Recorder:
    """One attempt's frames. `env` reads RAM for the probes (poke.env.PokeEnv or
    anything with read_ram / read_ram_range / game / screen)."""

    def __init__(self, pyboy, env=None, leg_id: int = 0, attempt_id: int = 0,
                 state_id: int = 0):
        if env is None:
            from poke.games import resolve
            from poke.longplay import MemoryView
            from poke.profile import ROM

            env = MemoryView(pyboy, resolve(ROM))
            env.screen = lambda: np.asarray(pyboy.screen.ndarray[:, :, :3]).copy()
        self.pyboy, self.env = pyboy, env
        self.pad = Pad(pyboy)
        self.pad.held = (1 << len(BUTTONS)) - 1     # release whatever the state held
        self.pad.set(0)
        self.leg_id, self.attempt_id, self.state_id = leg_id, attempt_id, state_id
        self.masks: list[int] = []
        self.tags: list[int] = []
        self.probes: list[dict] = []
        self.controller = "idle"

    @property
    def frames(self) -> int:
        return len(self.masks)

    def press(self, mask: int, controller: str | None = None) -> None:
        """Hold `mask` for one frame and advance the emulator by it."""
        if self.frames % TICKS_PER_ACTION == 0:
            self.probes.append(probe(self.env))     # obs + RAM before the step's first press
        self.pad.set(int(mask))
        self.pyboy.tick(1, (self.frames + 1) % TICKS_PER_ACTION == 0)
        self.masks.append(int(mask))
        self.tags.append(CONTROLLERS.index(controller or self.controller))

    def finish(self) -> None:
        """Release everything until the last step is whole."""
        while self.frames % TICKS_PER_ACTION:
            self.press(0, "idle")
        self.pad.set(0)

    def arrays(self, success: bool = False) -> dict[str, np.ndarray]:
        self.finish()
        n = len(self.probes)
        held = np.asarray(self.masks, np.uint8).reshape(n, TICKS_PER_ACTION)
        tags = np.asarray(self.tags, np.uint8).reshape(n, TICKS_PER_ACTION)
        buffer, tracker = EpisodeBuffer(), RewardTracker()
        if n:
            tracker.start(self.probes[0])
            end = probe_ram(self.env)
        for t in range(n):
            before = int(held[t - 1, -1]) if t else 0
            after = self.probes[t + 1] if t + 1 < n else end
            buffer.add(self.probes[t], step_action(held[t], before), tracker.step(after),
                       SCRIPTED_POLICY, self.state_id, start=(t == 0))
        out = buffer.arrays()
        out["held_masks"] = held
        out["controller_ids"] = np.array([Counter(row.tolist()).most_common(1)[0][0]
                                          for row in tags], np.uint8)
        out["leg_ids"] = np.full(n, self.leg_id, np.uint16)
        out["attempt_ids"] = np.full(n, self.attempt_id, np.uint8)
        out["success"] = np.full(n, bool(success), np.bool_)
        return out

    def controller_frames(self) -> dict[str, int]:
        """Frames each controller pressed (padding included once finished)."""
        counts = Counter(self.tags)
        return {name: int(counts.get(k, 0)) for k, name in enumerate(CONTROLLERS)}
