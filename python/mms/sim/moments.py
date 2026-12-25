"""Statistics that describe a market, computed the same way on real and simulated data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .market import SAMPLE_INTERVAL, WARM_UP, Result


@dataclass(frozen=True)
class Tape:
    """Best quotes on a regular grid that starts at time 0, and every market order."""

    step: float
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray
    trade_time: np.ndarray
    trade_side: np.ndarray
    trade_size: np.ndarray
    trade_last_price: np.ndarray
    trade_mid: np.ndarray

    @classmethod
    def from_result(cls, result: Result) -> Tape:
        return cls(
            SAMPLE_INTERVAL,
            result.bid,
            result.ask,
            result.bid_size,
            result.ask_size,
            result.trade_time - WARM_UP,
            result.trade_side,
            result.trade_size,
            result.trade_last_price,
            result.trade_mid,
        )

    @property
    def mid(self) -> np.ndarray:
        return (self.bid + self.ask) / 2


def markout(tape: Tape, horizon: float) -> np.ndarray:
    """How far the mid moved in each market order's direction, `horizon` seconds later."""
    at = np.floor((tape.trade_time + horizon) / tape.step + 1e-9).astype(np.int64)
    inside = at < len(tape.bid)
    return (tape.trade_side * (tape.mid[np.minimum(at, len(tape.bid) - 1)] - tape.trade_mid))[
        inside
    ]


def resting_edge(tape: Tape, distance: float, horizon: float = 10.0) -> float:
    """Mean profit per lot of a small order resting `distance` ticks from the mid.

    It is filled by every market order that reaches it, and valued at the mid
    `horizon` seconds later. This is what a strategy lives on, so a simulator that
    gets it wrong invents profits.
    """
    at = np.floor((tape.trade_time + horizon) / tape.step + 1e-9).astype(np.int64)
    reach = tape.trade_side * (tape.trade_last_price - tape.trade_mid)
    filled = (reach >= distance) & (at < len(tape.bid))
    if not filled.any():
        return float("nan")
    move = tape.trade_side[filled] * (tape.mid[at[filled]] - tape.trade_mid[filled])
    return float(distance - move.mean())


def _correlation(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.corrcoef(x, y)[0, 1])


def signed_flow(tape: Tape, window: float, every: int) -> np.ndarray:
    """Signed square-root volume over the past `window` seconds, every `every` samples."""
    total = np.concatenate([[0.0], np.cumsum(tape.trade_side * np.sqrt(tape.trade_size))])
    now = np.arange(0, len(tape.bid), every) * tape.step
    return (
        total[np.searchsorted(tape.trade_time, now, side="right")]
        - total[np.searchsorted(tape.trade_time, now - window, side="right")]
    )


def moments(tape: Tape) -> dict[str, float]:
    second = round(1 / tape.step)
    mid = tape.mid[::second]
    spread = (tape.ask - tape.bid)[::second]
    bid_size, ask_size = tape.bid_size[::second], tape.ask_size[::second]
    move = np.diff(mid)
    move_10 = mid[10:] - mid[:-10]
    move_60 = mid[60:] - mid[:-60]
    imbalance = (bid_size - ask_size) / (bid_size + ask_size)
    flow = signed_flow(tape, 5.0, second)
    cost = tape.trade_side * (tape.trade_last_price - tape.trade_mid)
    side = tape.trade_side
    return {
        "market orders per second": len(side) / (len(tape.bid) * tape.step),
        "median order size": float(np.median(tape.trade_size)),
        "90th percentile order size": float(np.quantile(tape.trade_size, 0.9)),
        "side correlation, next order": _correlation(side[:-1], side[1:]),
        "side correlation, 5 orders on": _correlation(side[:-5], side[5:]),
        "mean spread": float(spread.mean()),
        "share of time at 1 tick": float((spread == 1).mean()),
        "best quote size, median": float(np.median(np.concatenate([bid_size, ask_size]))),
        "last price paid from mid": float(cost.mean()),
        "share of orders reaching 4 ticks": float((cost >= 4).mean()),
        "share of orders reaching 8 ticks": float((cost >= 8).mean()),
        "share of orders reaching 15 ticks": float((cost >= 15).mean()),
        "profit of resting at 2 ticks": resting_edge(tape, 2),
        "profit of resting at 4 ticks": resting_edge(tape, 4),
        "profit of resting at 8 ticks": resting_edge(tape, 8),
        "price move after 0.1 s": float(markout(tape, 0.1).mean()),
        "price move after 1 s": float(markout(tape, 1).mean()),
        "price move after 10 s": float(markout(tape, 10).mean()),
        "volatility over 1 s": float(move.std()),
        "volatility over 10 s": float(move_10.std() / 10**0.5),
        "volatility over 60 s": float(move_60.std() / 60**0.5),
        "1 s move, 99.9th percentile": float(np.quantile(np.abs(move), 0.999)),
        "imbalance to next 1 s move": _correlation(imbalance[:-1], move),
        "5 s flow to next 10 s move": _correlation(flow[: len(move_10)], move_10),
    }
