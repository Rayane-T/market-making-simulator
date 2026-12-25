"""A linear forecast of the next price move from the public book and trades."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .moments import Tape

FEATURES = ("imbalance", "fast flow", "slow flow", "momentum")


class FlowFeatures:
    """The forecast's inputs, updated as trades and quotes arrive.

    - Imbalance: how much of the size at the best prices is on the bid, from -1 to 1.
    - Fast and slow flow: signed square-root volume of recent market orders, fading
      over 1 and 10 seconds.
    - Momentum: the mid minus its own average, which fades over 5 seconds.
    """

    def __init__(self) -> None:
        self.fast = self.slow = 0.0
        self.trade_time = self.quote_time = 0.0
        self.average_mid: float | None = None

    def on_trade(self, time: float, side: int, size: float) -> None:
        elapsed = time - self.trade_time
        volume = side * math.sqrt(size)
        self.fast = self.fast * math.exp(-elapsed) + volume
        self.slow = self.slow * math.exp(-elapsed / 10) + volume
        self.trade_time = time

    def on_quote(
        self, time: float, mid: float, bid_size: float, ask_size: float
    ) -> tuple[float, float, float, float]:
        if self.average_mid is None:
            self.average_mid = mid
        else:
            self.average_mid += (mid - self.average_mid) * -math.expm1((self.quote_time - time) / 5)
        self.quote_time = time
        elapsed = time - self.trade_time
        return (
            (bid_size - ask_size) / (bid_size + ask_size),
            self.fast * math.exp(-elapsed),
            self.slow * math.exp(-elapsed / 10),
            mid - self.average_mid,
        )


def feature_table(tape: Tape) -> np.ndarray:
    """The features at every sample of a tape, one column each."""
    features = FlowFeatures()
    trades = zip(
        tape.trade_time.tolist(), tape.trade_side.tolist(), tape.trade_size.tolist(), strict=True
    )
    trade = next(trades, None)
    rows = []
    quotes = zip(tape.mid.tolist(), tape.bid_size.tolist(), tape.ask_size.tolist(), strict=True)
    for i, (mid, bid_size, ask_size) in enumerate(quotes):
        time = i * tape.step
        while trade is not None and trade[0] <= time:
            features.on_trade(*trade)
            trade = next(trades, None)
        rows.append(features.on_quote(time, mid, bid_size, ask_size))
    return np.array(rows)


@dataclass(frozen=True)
class Forecast:
    """Expected change of the mid in ticks: the weighted sum of the features."""

    weights: tuple[float, float, float, float]
    horizon: float  # Seconds.

    def __call__(self, features: tuple[float, float, float, float]) -> float:
        a, b, c, d = self.weights
        w, x, y, z = features
        return a * w + b * x + c * y + d * z

    @classmethod
    def fit(cls, tapes: list[Tape], horizon: float) -> Forecast:
        """Least squares, without a constant: nothing known means no expected move."""
        inputs, moves = zip(*(training_rows(tape, horizon) for tape in tapes), strict=True)
        weights, *_ = np.linalg.lstsq(np.concatenate(inputs), np.concatenate(moves), rcond=None)
        return cls(tuple(weights.tolist()), horizon)

    def r_squared(self, tapes: list[Tape]) -> float:
        """Share of the squared move that is explained, against forecasting no move."""
        missed = total = 0.0
        for tape in tapes:
            inputs, moves = training_rows(tape, self.horizon)
            missed += float(np.sum((moves - inputs @ np.array(self.weights)) ** 2))
            total += float(np.sum(moves**2))
        return 1 - missed / total


def training_rows(tape: Tape, horizon: float) -> tuple[np.ndarray, np.ndarray]:
    """Features each second, and the change of the mid over the `horizon` that follows."""
    ahead = round(horizon / tape.step)
    every = round(1 / tape.step)
    mid = tape.mid
    return feature_table(tape)[:-ahead:every], (mid[ahead:] - mid[:-ahead])[::every]
