"""Splits a strategy's profit into where it came from."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .market import SAMPLE_INTERVAL, WARM_UP, Result


class Profit(NamedTuple):
    """Profit in ticks times lots, before fees. `total` is the sum of the three parts."""

    spread: float  # Earned at the moment of each fill, against the mid.
    adverse_selection: float  # Mid moves against each fill over the horizon after it.
    inventory: float  # Mid moves after that horizon, on what is still held.
    total: float
    volume: float  # Lots traded.
    fills: int


def split_profit(result: Result, horizon: float = 10.0) -> Profit:
    """Value every fill at three times: when it happened, `horizon` seconds later, and the end.

    Whatever is still held at the end is valued at the mid.
    """
    signed = result.fill_side * result.fill_size
    end = result.mid[-1]
    at = np.ceil((result.fill_time + horizon - WARM_UP) / SAMPLE_INTERVAL - 1e-9).astype(np.int64)
    later = result.mid[np.clip(at, 0, len(result.mid) - 1)]
    return Profit(
        spread=float(np.sum(signed * (result.fill_mid - result.fill_price))),
        adverse_selection=float(np.sum(signed * (later - result.fill_mid))),
        inventory=float(np.sum(signed * (end - later))),
        total=float(np.sum(signed * (end - result.fill_price))),
        volume=float(result.fill_size.sum()),
        fills=len(result.fill_size),
    )


def max_drawdown(path: np.ndarray) -> float:
    """The largest fall of a profit path from an earlier high, starting from zero."""
    path = np.concatenate([[0.0], path])
    return float(np.max(np.maximum.accumulate(path) - path))


def profit_path(result: Result) -> np.ndarray:
    """Profit at every sample time, with inventory valued at the mid."""
    cash = np.concatenate(
        [[0.0], np.cumsum(-result.fill_side * result.fill_size * result.fill_price)]
    )
    held = np.concatenate([[0.0], np.cumsum(result.fill_side * result.fill_size)])
    at = np.searchsorted(result.fill_time, result.time, side="right")
    return cash[at] + held[at] * result.mid
