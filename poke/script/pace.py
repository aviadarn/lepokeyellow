"""Pacing knobs for the scripted player: defaults, and seeded +/-50% jitter."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

PROB_KNOBS = ("idle_p", "peek_p", "grass_p", "b_for_text_p", "turn_p", "epsilon")
RANGE_KNOBS = ("idle_frames", "text_gap")
JITTER_LO, JITTER_HI = 0.5, 1.5


@dataclass(frozen=True)
class Pace:
    idle_p: float = 0.03
    idle_frames: tuple[int, int] = (10, 120)
    peek_p: float = 0.01
    grass_p: float = 0.05
    text_gap: tuple[int, int] = (3, 12)
    b_for_text_p: float = 0.2
    turn_p: float = 0.02
    epsilon: float = 0.1

    def sample(self, rng: np.random.Generator) -> Pace:
        """A new Pace with each knob scaled by its own factor in [0.5, 1.5]
        (one factor for both ends of a range). self is not changed."""

        def factor() -> float:
            return float(rng.uniform(JITTER_LO, JITTER_HI))

        def prob(value: float) -> float:
            return min(1.0, max(0.0, value * factor()))

        def span(lo: int, hi: int) -> tuple[int, int]:
            f = factor()
            new_lo = max(1, round(lo * f))
            return new_lo, max(new_lo, round(hi * f))

        return Pace(
            idle_p=prob(self.idle_p),
            idle_frames=span(*self.idle_frames),
            peek_p=prob(self.peek_p),
            grass_p=prob(self.grass_p),
            text_gap=span(*self.text_gap),
            b_for_text_p=prob(self.b_for_text_p),
            turn_p=prob(self.turn_p),
            epsilon=prob(self.epsilon),
        )

    def to_dict(self) -> dict:
        """Every knob as a plain JSON-able value (tuples become lists)."""
        out = asdict(self)
        for key, value in out.items():
            if isinstance(value, tuple):
                out[key] = list(value)
        return out
