"""A simulated market around the matching engine.

A hidden fair value moves at random. Three groups trade around it:

- Other market makers quote around the fair value, but each one refreshes its
  quotes only now and then, so some quotes are always out of date.
- Informed traders see the fair value and take quotes that are out of date.
- Noise traders buy or sell for reasons unrelated to the fair value.

The strategy under test, if any, trades in the same book. It never sees the
fair value. Prices are in ticks, quantities in lots and times in seconds.

Everything random is drawn before the run and does not depend on the strategy.
Two strategies run with the same seed therefore face the same fair value and the
same traders, and their results can be compared pair by pair.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from .._core import OrderBook, OrderType, Side, Trade

FAIR_VALUE_STEP = 0.01
SAMPLE_INTERVAL = 0.1
WARM_UP = 60.0
START_PRICE = 100_000

_BUY, _SELL = Side.BUY, Side.SELL


@dataclass(frozen=True)
class MarketParams:
    # Fair value: a random walk plus occasional normal jumps.
    volatility: float  # Ticks per square root of a second, jumps included.
    jump_rate: float  # Per second.
    jump_share: float  # Share of the variance that comes from jumps.

    # Noise traders send bursts of orders on one side. Each takes the best price and
    # accepts somewhat worse ones, so few of them reach deep into the book.
    burst_rate: float  # Bursts per second.
    burst_continue: float  # Chance that another order follows each one.
    burst_gap: float  # Mean seconds between orders in a burst.
    noise_reach: float  # Mean ticks beyond the best price that an order accepts.
    order_size_median: float
    order_size_sigma: float  # Of the logarithm of the size.

    # Informed traders look at the book at random times and trade if it pays.
    informed_rate: float  # Looks per second.
    informed_edge: float  # Least profit per lot, in ticks, for which they trade.
    informed_size_ratio: float  # Median size of their orders, relative to noise traders.

    # Other market makers. Maker i refreshes at a rate between fastest and slowest.
    makers: int
    fastest_refresh: float  # Per second.
    slowest_refresh: float
    half_spread: float  # Of the tightest maker, in ticks. The others are spaced evenly
    widest_half_spread: float  # on a log scale, up to the widest.
    quote_noise: float  # Standard deviation of each maker's error, in ticks.
    maker_size: float  # Median size of the tightest maker's quotes, in lots.
    size_growth: float  # Maker i quotes (i + 1) ** size_growth times as much.


class Observation(NamedTuple):
    """The public book without the strategy's own orders, and its inventory in lots."""

    time: float
    bid: int
    ask: int
    bid_size: int
    ask_size: int
    inventory: int

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


class Strategy(ABC):
    def reset(self) -> None:
        """Forget everything from an earlier run."""

    def on_trade(self, time: float, side: int, size: int) -> None:
        """See a public trade. `side` is +1 when the arriving order bought."""

    @abstractmethod
    def quote(self, observation: Observation) -> tuple[int | None, int | None]:
        """The wanted bid and ask in ticks. None means no order on that side."""


@dataclass(frozen=True)
class AgentParams:
    """How the strategy under test trades. The same for every strategy."""

    order_size: int = 10
    max_inventory: int = 100
    decision_interval: float = 0.1
    latency: float = 0.05  # From seeing the book to the orders reaching it.


@dataclass(frozen=True)
class Result:
    """What happened after the warm-up. Prices leave out the strategy's own orders."""

    time: np.ndarray  # Sample times, SAMPLE_INTERVAL apart.
    bid: np.ndarray
    ask: np.ndarray
    bid_size: np.ndarray
    ask_size: np.ndarray
    fair_value: np.ndarray
    inventory: np.ndarray

    trade_time: np.ndarray  # One row per market order that traded.
    trade_side: np.ndarray  # +1 when the arriving order bought.
    trade_size: np.ndarray
    trade_last_price: np.ndarray
    trade_mid: np.ndarray  # Just before the order arrived.
    trade_informed: np.ndarray

    fill_time: np.ndarray  # One row per fill of the strategy.
    fill_side: np.ndarray  # +1 when the strategy bought.
    fill_size: np.ndarray
    fill_price: np.ndarray
    fill_mid: np.ndarray  # Just before the order that caused the fill.
    fill_informed: np.ndarray

    order_time: np.ndarray  # One row per entry of `orders`, even if nothing was filled.
    order_side: np.ndarray  # +1 for a purchase.
    order_filled: np.ndarray
    order_price: np.ndarray  # Average price paid or received. NaN if nothing was filled.

    @property
    def mid(self) -> np.ndarray:
        return (self.bid + self.ask) / 2


def _poisson_times(rng: np.random.Generator, rate: float, end: float) -> np.ndarray:
    return np.sort(rng.uniform(0, end, rng.poisson(rate * end)))


def _fair_value(params: MarketParams, end: float, rng: np.random.Generator) -> np.ndarray:
    steps = math.ceil(end / FAIR_VALUE_STEP) + 1
    variance = params.volatility**2
    moves = rng.normal(0, math.sqrt(variance * (1 - params.jump_share) * FAIR_VALUE_STEP), steps)
    if params.jump_rate > 0:
        jumps = rng.poisson(params.jump_rate * FAIR_VALUE_STEP, steps)
        jump_size = math.sqrt(variance * params.jump_share / params.jump_rate)
        moves += rng.normal(0, 1, steps) * np.sqrt(jumps) * jump_size
    return START_PRICE + np.cumsum(moves)


def _noise_orders(params: MarketParams, end: float, rng: np.random.Generator):
    starts = _poisson_times(rng, params.burst_rate, end)
    counts = rng.geometric(1 - params.burst_continue, len(starts))
    first = np.repeat(np.cumsum(counts) - counts, counts)
    gaps = np.cumsum(rng.exponential(params.burst_gap, counts.sum()))
    times = np.repeat(starts, counts) + gaps - gaps[first]
    sides = np.repeat(rng.choice([-1, 1], len(starts)), counts)
    keep = times < end
    return times[keep], sides[keep]


def _sizes(
    params: MarketParams, count: int, rng: np.random.Generator, ratio: float = 1.0
) -> np.ndarray:
    median = params.order_size_median * ratio
    sizes = median * np.exp(rng.normal(0, params.order_size_sigma, count))
    return np.clip(np.rint(sizes), 1, 100_000).astype(np.int64)


_REFRESH, _NOISE, _INFORMED, _SAMPLE, _DECIDE, _ACT, _ORDER = range(7)


def _schedule(
    params: MarketParams, agent: AgentParams, end: float, seed, with_agent: bool, orders=()
):
    """All events in time order, as lists of time, kind, who or which side, size and error or reach."""
    streams = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(4)]
    value_rng, noise_rng, informed_rng, maker_rng = streams
    fair_value = _fair_value(params, end, value_rng)

    parts = []

    def add(kind, times, who=0, size=0, error=0.0):
        n = len(times)
        parts.append(
            (times, np.full(n, kind), *(np.broadcast_to(x, n) for x in (who, size, error)))
        )

    refresh_rates = np.geomspace(params.fastest_refresh, params.slowest_refresh, params.makers)
    # Tight and wide makers are fast and slow alike.
    refresh_rates = refresh_rates[np.random.default_rng(0).permutation(params.makers)]
    for maker, rate in enumerate(refresh_rates):
        times = np.concatenate([[0.0], _poisson_times(maker_rng, rate, end)])
        size = params.maker_size * (1 + maker) ** params.size_growth
        size = size * np.exp(maker_rng.normal(0, 0.8, len(times)))
        size = np.maximum(np.rint(size), 1)
        add(_REFRESH, times, maker, size, maker_rng.normal(0, params.quote_noise, len(times)))

    times, sides = _noise_orders(params, end, noise_rng)
    sizes = _sizes(params, len(times), noise_rng)
    add(_NOISE, times, sides, sizes, noise_rng.exponential(params.noise_reach, len(times)))
    times = _poisson_times(informed_rng, params.informed_rate, end)
    sizes = _sizes(params, len(times), informed_rng, params.informed_size_ratio)
    add(_INFORMED, times, 0, sizes)

    add(_SAMPLE, np.arange(WARM_UP, end, SAMPLE_INTERVAL))
    if with_agent:
        times = np.arange(WARM_UP, end - agent.latency, agent.decision_interval)
        add(_DECIDE, times)
        add(_ACT, times + agent.latency)
    if len(orders):
        times, quantities = np.array(orders, dtype=float).T
        add(_ORDER, WARM_UP + times, np.sign(quantities), np.abs(quantities))

    columns = [np.concatenate(column) for column in zip(*parts, strict=True)]
    order = np.argsort(columns[0], kind="stable")
    time, kind, who, size, error = (column[order] for column in columns)
    value = fair_value[(time / FAIR_VALUE_STEP).astype(np.int64)]
    return (
        time.tolist(),
        kind.tolist(),
        who.astype(int).tolist(),
        size.astype(int).tolist(),
        error.tolist(),
        value.tolist(),
    )


class _Quotes:
    """The strategy's own two orders, and prices of the book without them."""

    def __init__(self, book: OrderBook):
        self.book = book
        self.next_id = 1_000_000_000
        self.ids = {_BUY: 0, _SELL: 0}
        self.prices: dict[Side, int | None] = {_BUY: None, _SELL: None}
        self.open = {_BUY: 0, _SELL: 0}

    def others(self, side: Side) -> tuple[int, int] | None:
        """Best price and size on a side, without the strategy's own order."""
        book = self.book
        best = book.best_bid() if side is _BUY else book.best_ask()
        if best is None:
            return None
        size = book.quantity_at(side, best)
        if best != self.prices[side]:
            return best, size
        size -= self.open[side]
        if size > 0:
            return best, size
        if len(book) <= 1 + (self.open[_BUY if side is _SELL else _SELL] > 0):
            return None
        step = -1 if side is _BUY else 1
        for price in range(best + step, best + 1000 * step, step):
            size = book.quantity_at(side, price)
            if size:
                return price, size
        return None

    def set(self, side: Side, price: int | None, size: int) -> None:
        """Replace the order on a side, unless it is already what is wanted."""
        if price == self.prices[side] and size == self.open[side]:
            return
        if self.prices[side] is not None:
            self.book.cancel(self.ids[side])
            self.prices[side], self.open[side] = None, 0
        if price is None or size <= 0:
            return
        # Never trade on arrival: step back to the best price that rests.
        other = self.book.best_ask() if side is _BUY else self.book.best_bid()
        if other is not None:
            price = min(price, other - 1) if side is _BUY else max(price, other + 1)
        self.next_id += 1
        self.book.submit(self.next_id, side, OrderType.POST_ONLY, price, size)
        self.ids[side], self.prices[side], self.open[side] = self.next_id, price, size

    def fill(self, side: Side, size: int) -> None:
        self.open[side] -= size
        if self.open[side] == 0:
            self.prices[side] = None


def simulate(
    params: MarketParams,
    seed: int,
    duration: float = 3600.0,
    strategy: Strategy | None = None,
    agent: AgentParams | None = None,
    orders: Sequence[tuple[float, int]] = (),
) -> Result:
    """Run the market for `duration` seconds after a warm-up without the strategy.

    `orders` are market orders from one outside trader, as seconds after the warm-up and
    lots, negative to sell. They must all be on one side. What the book cannot fill is
    added to the trader's next order.
    """
    if len({quantity > 0 for _, quantity in orders}) > 1:
        raise ValueError("orders must all be on one side")
    agent = agent or AgentParams()
    end = WARM_UP + duration
    schedule = _schedule(params, agent, end, seed, strategy is not None, orders)
    if strategy is not None:
        strategy.reset()

    book = OrderBook()
    own = _Quotes(book)
    # Maker i's bid has ID 2i and its ask 2i + 1.
    maker_price: list[int | None] = [None] * (2 * params.makers)
    maker_open = [0] * (2 * params.makers)
    half_spreads = np.geomspace(
        params.half_spread, params.widest_half_spread, params.makers
    ).tolist()

    inventory = 0
    taker_id = 2_000_000_000
    bid = ask = (START_PRICE, 0)
    pending: deque[tuple[int | None, int | None]] = deque()
    samples, trades, fills, executed = [], [], [], []
    owed = 0

    for time, kind, who, size, error, value in zip(*schedule, strict=True):
        if kind == _REFRESH:
            centre, half = value + error, half_spreads[who]
            for side, order_id, price in (
                (_BUY, 2 * who, math.floor(centre - half)),
                (_SELL, 2 * who + 1, math.ceil(centre + half)),
            ):
                old = maker_price[order_id]
                if old == price:
                    continue
                if old is not None:
                    book.cancel(order_id)
                other = book.best_ask() if side is _BUY else book.best_bid()
                if other is not None:
                    price = min(price, other - 1) if side is _BUY else max(price, other + 1)
                book.submit(order_id, side, OrderType.POST_ONLY, price, size)
                maker_price[order_id], maker_open[order_id] = price, size

        elif kind in (_NOISE, _INFORMED, _ORDER):
            order_type = OrderType.IMMEDIATE_OR_CANCEL
            best_ask, best_bid = book.best_ask(), book.best_bid()
            if kind == _NOISE:
                side, best = (_BUY, best_ask) if who > 0 else (_SELL, best_bid)
                if best is None:
                    continue
                limit = best + who * math.floor(error)
            elif kind == _ORDER:
                side, limit, order_type = _BUY if who > 0 else _SELL, 0, OrderType.MARKET
                owed += size
                size = owed
            elif best_ask is not None and value - best_ask >= params.informed_edge:
                side, limit = _BUY, math.floor(value - params.informed_edge)
            elif best_bid is not None and best_bid - value >= params.informed_edge:
                side, limit = _SELL, math.ceil(value + params.informed_edge)
            else:
                continue
            bid, ask = own.others(_BUY) or bid, own.others(_SELL) or ask
            mid = (bid[0] + ask[0]) / 2
            taker_id += 1
            traded, last_price, paid = 0, 0, 0
            sign = 1 if side is _BUY else -1
            for event in book.submit(taker_id, side, order_type, limit, size):
                if not isinstance(event, Trade):
                    continue
                traded += event.quantity
                last_price = event.price
                paid += event.quantity * event.price
                maker_id = event.maker_id
                if maker_id < len(maker_open):
                    maker_open[maker_id] -= event.quantity
                    if maker_open[maker_id] == 0:
                        maker_price[maker_id] = None
                else:
                    own.fill(_SELL if side is _BUY else _BUY, event.quantity)
                    inventory -= sign * event.quantity
                    fills.append((time, -sign, event.quantity, event.price, mid, kind == _INFORMED))
            if kind == _ORDER:
                owed -= traded
                executed.append((time, sign, traded, paid / traded if traded else math.nan))
            if traded and time >= WARM_UP:
                trades.append((time, sign, traded, last_price, mid, kind == _INFORMED))
                if strategy is not None:
                    strategy.on_trade(time, sign, traded)

        elif kind == _SAMPLE:
            bid, ask = own.others(_BUY) or bid, own.others(_SELL) or ask
            samples.append((time, bid[0], ask[0], bid[1], ask[1], value, inventory))

        elif kind == _DECIDE:
            bid, ask = own.others(_BUY) or bid, own.others(_SELL) or ask
            pending.append(
                strategy.quote(Observation(time, bid[0], ask[0], bid[1], ask[1], inventory))
            )

        else:
            want_bid, want_ask = pending.popleft()
            room = agent.max_inventory
            own.set(_BUY, want_bid, min(agent.order_size, room - inventory))
            own.set(_SELL, want_ask, min(agent.order_size, room + inventory))

    def columns(rows, count):
        return np.array(rows, dtype=float).reshape(-1, count).T

    return Result(
        *columns(samples, 7), *columns(trades, 6), *columns(fills, 6), *columns(executed, 4)
    )
