from dataclasses import replace

import numpy as np
import pytest

from mms.sim.accounting import max_drawdown, profit_path, split_profit
from mms.sim.market import WARM_UP, AgentParams, MarketParams, Observation, Strategy, simulate
from mms.sim.strategies import FixedSpread

PARAMS = MarketParams(
    volatility=2.4,
    jump_rate=0.05,
    jump_share=0.4,
    burst_rate=0.2,
    burst_continue=0.6,
    burst_gap=0.05,
    noise_reach=4,
    order_size_median=11,
    order_size_sigma=1.3,
    informed_rate=5,
    informed_edge=1,
    informed_size_ratio=3,
    makers=12,
    fastest_refresh=8,
    slowest_refresh=0.3,
    half_spread=0.8,
    widest_half_spread=25,
    quote_noise=0.5,
    maker_size=12,
    size_growth=0.7,
)


class Silent(Strategy):
    def quote(self, observation):
        return None, None


def test_same_seed_gives_same_run():
    first = simulate(PARAMS, 1, 300, FixedSpread(2))
    second = simulate(PARAMS, 1, 300, FixedSpread(2))
    np.testing.assert_array_equal(first.mid, second.mid)
    np.testing.assert_array_equal(first.fill_price, second.fill_price)
    assert len(first.fill_time) > 0


def test_fair_value_does_not_depend_on_the_strategy():
    alone = simulate(PARAMS, 1, 300)
    slow = simulate(PARAMS, 1, 300, FixedSpread(1), AgentParams(latency=0.2))
    np.testing.assert_array_equal(alone.fair_value, slow.fair_value)


def test_a_strategy_that_never_quotes_changes_nothing():
    alone = simulate(PARAMS, 2, 300)
    silent = simulate(PARAMS, 2, 300, Silent())
    np.testing.assert_array_equal(alone.mid, silent.mid)
    np.testing.assert_array_equal(alone.trade_size, silent.trade_size)
    assert len(silent.fill_time) == 0


def test_book_is_never_crossed():
    result = simulate(PARAMS, 3, 600, FixedSpread(1))
    assert (result.ask > result.bid).all()


def test_informed_traders_only_trade_for_a_profit():
    result = simulate(PARAMS, 4, 600)
    informed = result.trade_informed == 1
    assert 0 < informed.sum() < len(informed)
    # The fair value is sampled every 0.1 s, so compare averages rather than each trade.
    at = ((result.trade_time - WARM_UP) / 0.1).astype(int)
    edge = result.trade_side * (result.fair_value[at] - result.trade_last_price)
    assert edge[informed].mean() > PARAMS.informed_edge
    assert edge[~informed].mean() < 0


def test_inventory_stays_within_the_limit():
    agent = AgentParams(order_size=10, max_inventory=25)
    result = simulate(PARAMS, 5, 1800, FixedSpread(1), agent)
    held = np.cumsum(result.fill_side * result.fill_size)
    assert np.abs(held).max() == 25


def test_quotes_act_only_after_the_latency():
    seen = []

    class Once(Strategy):
        def quote(self, observation: Observation):
            seen.append(observation.time)
            return observation.bid + 1, None

    result = simulate(PARAMS, 6, 600, Once(), AgentParams(latency=0.5))
    assert result.fill_time[0] >= seen[0] + 0.5


@pytest.mark.parametrize("horizon", [0.1, 10, 10_000])
def test_profit_parts_add_up(horizon):
    result = simulate(PARAMS, 7, 900, FixedSpread(1))
    profit = split_profit(result, horizon)
    assert profit.fills > 10
    parts = profit.spread + profit.adverse_selection + profit.inventory
    assert parts == pytest.approx(profit.total, abs=1e-6)
    assert profit_path(result)[-1] == pytest.approx(profit.total, abs=1e-6)


def test_without_informed_traders_or_volatility_the_spread_is_profit():
    calm = replace(PARAMS, volatility=1e-6, informed_rate=1e-9, burst_rate=1)
    profit = split_profit(simulate(calm, 8, 1800, FixedSpread(1)))
    assert profit.total > 0
    assert profit.total == pytest.approx(profit.spread, rel=0.2)


def test_drawdown_is_the_largest_fall_from_a_high():
    assert max_drawdown(np.array([1.0, 5.0, 2.0, 6.0, 4.0])) == 3
    # A loss from the start counts, because the path starts at zero.
    assert max_drawdown(np.array([-2.0, -4.0, 1.0])) == 4
    assert max_drawdown(np.array([1.0, 2.0])) == 0
