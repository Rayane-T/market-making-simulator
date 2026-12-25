"""Quoting strategies, from simplest to most elaborate."""

from __future__ import annotations

import math
from dataclasses import dataclass

from .market import Observation, Strategy


def _around(centre: float, half_spread: float) -> tuple[int, int]:
    # Rounding outwards never quotes a better price than the strategy asked for.
    return math.floor(centre - half_spread), math.ceil(centre + half_spread)


@dataclass
class FixedSpread(Strategy):
    """Quotes the same distance either side of the mid, whatever it holds."""

    half_spread: float

    def quote(self, observation: Observation) -> tuple[int, int]:
        return _around(observation.mid, self.half_spread)
