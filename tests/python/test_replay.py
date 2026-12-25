import numpy as np
import pytest

from mms.sim.accounting import split_profit
from mms.sim.market import WARM_UP, AgentParams, Strategy
from mms.sim.replay import Fill, Recording, replay


def record(quotes, trades):
    """Quotes are (ms, bid, ask) of size 50, trades are (ms, side, price, size)."""
    time, bid, ask = np.array(quotes).T
    size = np.full(len(time), 50.0)
    trade_time, side, price, trade_size = np.array(trades).T
    return Recording(
        time, bid * 1.0, ask * 1.0, size, size, trade_time, side * 1.0, price * 1.0, trade_size
    )


class Constant(Strategy):
    """Always wants the same quotes, and notes what it saw."""

    def __init__(self, bid, ask=None):
        self.wanted = (bid, ask)

    def reset(self):
        self.trades, self.seen = [], []

    def on_trade(self, time, side, size):
        self.trades.append((time, side, size))

    def quote(self, observation):
        self.seen.append(observation)
        return self.wanted


QUIET = (1000, 1, 200, 1)  # A last trade far away, which sets the length.


def fills(result):
    return list(
        zip(
            np.round((result.fill_time - WARM_UP) * 1000).astype(int).tolist(),
            result.fill_side.tolist(),
            result.fill_price.tolist(),
            result.fill_size.tolist(),
            strict=True,
        )
    )


@pytest.mark.parametrize(
    ("price", "strict", "touch"),
    [
        (99, [], []),
        (98, [], [(200, 1, 98, 4)]),
        (97, [(200, 1, 98, 4)], [(200, 1, 98, 4)]),
    ],
)
def test_a_trade_fills_at_or_through_the_price(price, strict, touch):
    recording = record([(0, 99, 101), (1000, 99, 101)], [(200, -1, price, 4), QUIET])
    assert fills(replay(recording, Constant(98), Fill.STRICT)) == strict
    assert fills(replay(recording, Constant(98), Fill.TOUCH)) == touch


def test_a_buying_order_does_not_fill_a_bid():
    recording = record([(0, 99, 101), (1000, 99, 101)], [(200, 1, 97, 4), QUIET])
    assert fills(replay(recording, Constant(98), Fill.TOUCH)) == []


def test_the_other_side_reaching_the_price_fills_it():
    recording = record([(0, 99, 101), (300, 97, 98), (1000, 97, 98)], [QUIET])
    result = replay(recording, Constant(98))
    assert fills(result)[0] == (300, 1, 98, 10)
    # The mid before the move, not after it.
    assert result.fill_mid[0] == 100


def test_orders_wait_for_the_latency():
    trades = [(40, -1, 90, 1), (50, -1, 90, 1), (51, -1, 90, 1), QUIET]
    recording = record([(0, 99, 101), (1000, 99, 101)], trades)
    assert fills(replay(recording, Constant(98))) == [(51, 1, 98, 1)]


def test_an_old_order_stands_until_the_new_one_arrives():
    class OnlyFirst(Constant):
        def quote(self, observation):
            return (98, None) if observation.time == 0 else (None, None)

    recording = record([(0, 99, 101), (1000, 99, 101)], [(140, -1, 90, 1), (160, -1, 90, 1), QUIET])
    assert fills(replay(recording, OnlyFirst(98))) == [(140, 1, 98, 1)]


def test_a_decision_sees_nothing_later_than_itself():
    recording = record(
        [(0, 99, 101), (100, 98, 100), (101, 90, 92), (1000, 90, 92)],
        [(100, -1, 90, 3), (101, -1, 90, 5), QUIET],
    )
    strategy = Constant(95)
    replay(recording, strategy)
    assert strategy.seen[1].bid == 98
    assert strategy.seen[1].inventory == 3
    assert strategy.seen[2].bid == 90
    assert strategy.trades[:2] == [(0.1, -1, 3), (0.101, -1, 5)]


def test_quotes_step_back_instead_of_trading_at_once():
    recording = record([(0, 99, 101), (1000, 99, 101)], [(200, -1, 99, 2), QUIET])
    assert fills(replay(recording, Constant(150))) == [(200, 1, 100, 2)]


def test_partial_fills_and_the_inventory_limit():
    trades = [(200, -1, 90, 6), (210, -1, 90, 6), (420, -1, 90, 20), (620, -1, 90, 20), QUIET]
    recording = record([(0, 99, 101), (1000, 99, 101)], trades)
    result = replay(recording, Constant(98), agent=AgentParams(order_size=10, max_inventory=25))
    # The fill at 200 ms comes in two parts, and the order is renewed 50 ms after 300 ms.
    assert [size for *_, size in fills(result)] == [6, 4, 10, 5]
    assert result.inventory[-1] == 25


def test_rows_of_one_order_are_one_trade_for_the_strategy():
    recording = record([(0, 99, 101), (1000, 99, 101)], [(200, -1, 99, 2), (200, -1, 98, 3), QUIET])
    strategy = Constant(None)
    result = replay(recording, strategy)
    assert strategy.trades == [(0.2, -1, 5)]
    assert result.trade_last_price[0] == 98


def test_profit_parts_add_up():
    rng = np.random.default_rng(1)
    mid = 1000 + np.cumsum(rng.integers(-1, 2, 3000))
    quotes = [(i * 20, m - 1, m + 1) for i, m in enumerate(mid)]
    trades = [
        (i * 20 + 7, side, mid[i] + 3 * side, 5)
        for i, side in zip(range(5, 2990, 7), rng.choice([-1, 1], 500), strict=False)
    ]

    class Around(Strategy):
        def quote(self, observation):
            return observation.bid - 1, observation.ask + 1

    result = replay(record(quotes, trades), Around())
    profit = split_profit(result, 1.0)
    assert profit.fills > 50
    parts = profit.spread + profit.adverse_selection + profit.inventory
    assert parts == pytest.approx(profit.total)


def test_unsupported_latency_is_refused():
    recording = record([(0, 99, 101), (1000, 99, 101)], [QUIET])
    with pytest.raises(ValueError, match="latency"):
        replay(recording, Constant(98), agent=AgentParams(latency=0.2))
