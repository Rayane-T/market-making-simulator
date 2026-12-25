"""What it costs to buy or sell a large quantity, split over time.

Costs are in ticks per lot. The cost of an order is measured against the mid when it
starts, which is known as implementation shortfall.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .market import SAMPLE_INTERVAL, WARM_UP, MarketParams, Result, simulate
from .moments import Tape

SLICE_INTERVAL = 1.0


class Execution(NamedTuple):
    shortfall: float  # Paid against the mid at the start, so market moves count too.
    impact: float  # Paid against the mid of the same market without the order.
    filled: float  # Share of the quantity that was filled.
    left_behind: np.ndarray  # How far the order still moves the mid, by second after its end.


def slices(quantity: int, duration: float, interval: float = SLICE_INTERVAL):
    """Split a quantity evenly over time. A duration of 0 is one single order."""
    count = max(1, round(duration / interval))
    done = np.rint(np.linspace(0, quantity, count + 1)).astype(int)
    return [(i * interval, int(size)) for i, size in enumerate(np.diff(done)) if size]


def _filled(result: Result) -> np.ndarray:
    return result.order_filled > 0


def execute(
    params: MarketParams, seed: int, quantity: int, duration: float, after: int = 60
) -> Execution:
    """Trade in a simulated market, and compare with the same market left alone.

    Both runs share the fair value and the other traders. The difference between them is
    what the order itself did, without the noise of the market's own moves.
    """
    orders = slices(quantity, duration)
    end = max(duration, SLICE_INTERVAL) + after + 1
    traded = simulate(params, seed, end, orders=orders)
    alone = simulate(params, seed, end)
    filled = _filled(traded)
    side, size = traded.order_side[filled], traded.order_filled[filled]
    price = traded.order_price[filled]
    at = np.rint((traded.order_time[filled] - WARM_UP) / SAMPLE_INTERVAL).astype(int)

    def per_lot(reference) -> float:
        return float((side * (price - reference) * size).sum() / size.sum())

    second = round(1 / SAMPLE_INTERVAL)
    last = round(orders[-1][0] / SAMPLE_INTERVAL)
    later = last + second * np.arange(1, after + 1)
    return Execution(
        shortfall=per_lot(alone.mid[0]),
        impact=per_lot(alone.mid[at]),
        filled=float(size.sum() / abs(quantity)),
        left_behind=np.sign(quantity) * (traded.mid - alone.mid)[later],
    )


class FlowImpact(NamedTuple):
    ticks_per_lot: float
    error: float  # 1.96 standard errors.
    r_squared: float


def windows(tape: Tape, window: float) -> tuple[np.ndarray, np.ndarray]:
    """Lots bought minus lots sold in each window, and the move of the mid over it."""
    edges = np.arange(0, (len(tape.bid) - 1) * tape.step + 1e-9, window)
    flow, _ = np.histogram(tape.trade_time, edges, weights=tape.trade_side * tape.trade_size)
    return flow, np.diff(tape.mid[np.rint(edges / tape.step).astype(int)])


def flow_impact(tapes: list[Tape], window: float) -> FlowImpact:
    """How far the mid moves per lot of net buying, by least squares through zero.

    This is a correlation. Traders who know where the price is going buy before it
    rises, so it says more than what a buyer who knows nothing would cause.
    """
    flow, move = (np.concatenate(x) for x in zip(*(windows(t, window) for t in tapes), strict=True))
    slope = (flow @ move) / (flow @ flow)
    residual = move - slope * flow
    # Volatility comes in clusters, so the errors allow for unequal variances.
    error = 1.96 * np.sqrt(((flow * residual) ** 2).sum()) / (flow @ flow)
    return FlowImpact(float(slope), float(error), float(1 - (residual @ residual) / (move @ move)))


def timing_risk(tapes: list[Tape], duration: float) -> float:
    """Standard deviation of the shortfall of an evenly split order that moves nothing."""
    costs = []
    for tape in tapes:
        step = round(SLICE_INTERVAL / tape.step)
        count = max(1, round(duration / SLICE_INTERVAL))
        mid = tape.mid[::step]
        total = np.concatenate([[0.0], np.cumsum(mid)])
        starts = np.arange(0, len(mid) - count, max(1, count // 4))
        costs.append((total[starts + count] - total[starts]) / count - mid[starts])
    return float(np.concatenate(costs).std())
