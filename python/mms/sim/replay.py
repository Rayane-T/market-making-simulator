"""Runs a strategy against recorded quotes and trades instead of a simulated market.

The recorded market does not react to the strategy, and the data only shows the best
prices. Where a real order would have stood in the queue is therefore unknown, so a
replay takes one of two views of when a resting order fills:

- STRICT: only when a trade goes through its price, or the other side of the book
  reaches it. Real fills would come at least this often, for a small order.
- TOUCH: also when a trade happens at its price, as if it were first in the queue.

The truth lies in between.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .market import SAMPLE_INTERVAL, WARM_UP, AgentParams, Observation, Result, Strategy

STEP_MS = round(SAMPLE_INTERVAL * 1000)


class Fill(Enum):
    STRICT = "strict"
    TOUCH = "touch"


@dataclass(frozen=True)
class Recording:
    """Every change of the best quotes and every trade of a day, in time order.

    Times are whole milliseconds from the start. Prices are in ticks and sizes in lots.
    A trade is one fill of an arriving order, so an order may appear as several trades.
    """

    quote_time: np.ndarray
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray
    trade_time: np.ndarray
    trade_side: np.ndarray  # +1 when the arriving order bought.
    trade_price: np.ndarray
    trade_size: np.ndarray


def _segments(time: np.ndarray, latency: int, steps: int) -> np.ndarray:
    """Which half-step each event falls in.

    Step k has two: 2k covers (k, k + latency], when the old orders still stand, and
    2k + 1 covers (k + latency, k + 1], when the new ones do.
    """
    step, rest = np.divmod(time - 1, STEP_MS)
    segment = 2 * step + (rest >= latency)
    return np.where((segment >= 0) & (segment < 2 * steps), segment, 2 * steps).astype(np.int64)


def _extreme(ufunc, start: float, segment: np.ndarray, values: np.ndarray, count: int) -> list:
    out = np.full(count + 1, start)
    ufunc.at(out, segment, values)
    return out[:count].tolist()


def replay(
    recording: Recording,
    strategy: Strategy,
    fill: Fill = Fill.STRICT,
    agent: AgentParams | None = None,
) -> Result:
    """Run a strategy over a recording. It starts and is valued without inventory."""
    agent = agent or AgentParams()
    latency = round(agent.latency * 1000)
    if not 0 < latency <= STEP_MS or agent.decision_interval != SAMPLE_INTERVAL:
        raise ValueError("a replay needs a latency of at most one step and one decision per step")
    r = recording
    steps = int(min(r.quote_time[-1], r.trade_time[-1]) // STEP_MS)
    now = np.arange(steps) * STEP_MS

    seen = np.searchsorted(r.quote_time, now, side="right") - 1
    at_act = np.searchsorted(r.quote_time, now + latency, side="right") - 1
    if seen[0] < 0:
        raise ValueError("the recording must start with a quote at time 0")
    act_bid, act_ask = r.bid[at_act].tolist(), r.ask[at_act].tolist()
    bids, asks = r.bid[seen], r.ask[seen]
    observed = zip(
        *(column.tolist() for column in (bids, asks, r.bid_size[seen], r.ask_size[seen])),
        strict=True,
    )

    # The best and worst prices in each half-step show at once whether an order can fill.
    quote_segment = _segments(r.quote_time, latency, steps)
    trade_segment = _segments(r.trade_time, latency, steps)
    sells, buys = r.trade_side < 0, r.trade_side > 0
    n = 2 * steps
    low_trade = _extreme(np.minimum, np.inf, trade_segment[sells], r.trade_price[sells], n)
    high_trade = _extreme(np.maximum, -np.inf, trade_segment[buys], r.trade_price[buys], n)
    low_ask = _extreme(np.minimum, np.inf, quote_segment, r.ask, n)
    high_bid = _extreme(np.maximum, -np.inf, quote_segment, r.bid, n)

    # How many ticks beyond the order's price a trade must reach to fill it.
    beyond = 1 if fill is Fill.STRICT else 0
    inventory = 0.0
    fills: list[tuple] = []
    # Side, price and open size. A price that nothing reaches stands for no order.
    buy_price, buy_open = -np.inf, 0.0
    sell_price, sell_open = np.inf, 0.0

    def fill_segment(segment: int) -> None:
        """Go through a half-step's events one by one."""
        nonlocal inventory, buy_price, buy_open, sell_price, sell_open
        start = (segment // 2) * STEP_MS + (latency if segment % 2 else 0)
        end = start + (STEP_MS - latency if segment % 2 else latency)
        quotes = range(*np.searchsorted(r.quote_time, (start, end), side="right"))
        trades = range(*np.searchsorted(r.trade_time, (start, end), side="right"))
        # Within a millisecond, a trade comes before the quote that shows its effect.
        events = sorted(
            [(int(r.trade_time[i]), 0, i) for i in trades]
            + [(int(r.quote_time[i]), 1, i) for i in quotes]
        )
        for time, is_quote, i in events:
            if is_quote:
                can_buy = r.ask[i] <= buy_price
                can_sell = r.bid[i] >= sell_price
                size = r.ask_size[i] if can_buy else r.bid_size[i]
            else:
                can_buy = r.trade_side[i] < 0 and r.trade_price[i] <= buy_price - beyond
                can_sell = r.trade_side[i] > 0 and r.trade_price[i] >= sell_price + beyond
                size = r.trade_size[i]
            if not (can_buy or can_sell):
                continue
            before = max(np.searchsorted(r.quote_time, time, side="left") - 1, 0)
            mid = (r.bid[before] + r.ask[before]) / 2
            if can_buy:
                size = min(size, buy_open)
                fills.append((time / 1000, 1, size, buy_price, mid, 0))
                inventory += size
                buy_open -= size
                if buy_open <= 0:
                    buy_price = -np.inf
            else:
                size = min(size, sell_open)
                fills.append((time / 1000, -1, size, sell_price, mid, 0))
                inventory -= size
                sell_open -= size
                if sell_open <= 0:
                    sell_price = np.inf

    # Strategies see arriving orders, not their single fills.
    first = np.flatnonzero(np.r_[True, (np.diff(r.trade_time) != 0) | (np.diff(r.trade_side) != 0)])
    order_time = r.trade_time[first] / 1000
    order_side = r.trade_side[first]
    order_size = np.add.reduceat(r.trade_size, first)
    orders = zip(order_time.tolist(), order_side.tolist(), order_size.tolist(), strict=True)
    order = next(orders, None)

    strategy.reset()
    held = []
    for k, (bid, ask, bid_size, ask_size) in enumerate(observed):
        time = k * SAMPLE_INTERVAL
        while order is not None and order[0] <= time + 1e-9:
            strategy.on_trade(*order)
            order = next(orders, None)
        held.append(inventory)
        want_bid, want_ask = strategy.quote(
            Observation(time, bid, ask, bid_size, ask_size, inventory)
        )
        for segment in (2 * k, 2 * k + 1):
            if segment % 2:
                # The new orders arrive, and step back if they would trade at once.
                buy_open = min(agent.order_size, agent.max_inventory - inventory)
                sell_open = min(agent.order_size, agent.max_inventory + inventory)
                buy_price = (
                    -np.inf if want_bid is None or buy_open <= 0 else min(want_bid, act_ask[k] - 1)
                )
                sell_price = (
                    np.inf if want_ask is None or sell_open <= 0 else max(want_ask, act_bid[k] + 1)
                )
            if (
                low_trade[segment] <= buy_price - beyond
                or high_trade[segment] >= sell_price + beyond
                or low_ask[segment] <= buy_price
                or high_bid[segment] >= sell_price
            ):
                fill_segment(segment)

    fill_columns = np.array(fills, dtype=float).reshape(-1, 6).T
    fill_columns[0] += WARM_UP
    before = np.maximum(np.searchsorted(r.quote_time, r.trade_time[first], side="left") - 1, 0)
    last = np.r_[first[1:], len(r.trade_time)] - 1
    return Result(
        WARM_UP + now / 1000,
        bids,
        asks,
        r.bid_size[seen],
        r.ask_size[seen],
        np.full(steps, np.nan),
        np.array(held),
        order_time + WARM_UP,
        order_side,
        order_size,
        r.trade_price[last],
        ((r.bid + r.ask) / 2)[before],
        np.zeros(len(first)),
        *fill_columns,
        # A recording has no outside trader.
        *np.empty((4, 0)),
    )
