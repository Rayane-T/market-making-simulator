import numpy as np
import pytest
from test_market import PARAMS

from mms.sim.execution import execute, flow_impact, slices, timing_risk
from mms.sim.market import WARM_UP, simulate
from mms.sim.moments import Tape


def tape(mid, trade_time=(), signed_size=(), step=0.1) -> Tape:
    mid, signed = np.asarray(mid, float), np.asarray(signed_size, float)
    ones = np.ones(len(mid))
    return Tape(
        step, mid - 1, mid + 1, ones, ones,
        np.asarray(trade_time, float), np.sign(signed), np.abs(signed), signed, signed,
    )  # fmt: skip


@pytest.mark.parametrize(("quantity", "duration"), [(1000, 0), (7, 60), (-1000, 60), (1001, 30)])
def test_slices_add_up_to_the_quantity(quantity, duration):
    orders = slices(quantity, duration)
    assert sum(size for _, size in orders) == quantity
    assert all(size * quantity > 0 for _, size in orders)
    assert max(time for time, _ in orders) < max(duration, 1)


def test_nothing_changes_before_the_order():
    alone = simulate(PARAMS, 1, 300)
    traded = simulate(PARAMS, 1, 300, orders=[(100, 50)])
    before = alone.time <= WARM_UP + 100
    np.testing.assert_array_equal(alone.mid[before], traded.mid[before])
    np.testing.assert_array_equal(alone.fair_value, traded.fair_value)
    assert (alone.trade_time < WARM_UP + 100).sum() == (traded.trade_time < WARM_UP + 100).sum()


def test_the_book_fills_an_order_from_the_best_price_up():
    result = simulate(PARAMS, 1, 10, orders=[(0, 40)])
    assert result.order_filled.tolist() == [40]
    assert result.order_price[0] >= result.ask[0]
    small = simulate(PARAMS, 1, 10, orders=[(0, 1)])
    assert small.order_price[0] == result.ask[0] <= result.order_price[0]


def test_what_the_book_cannot_fill_moves_to_the_next_order():
    orders = [(float(i), 1000 if i == 0 else 1) for i in range(60)]
    result = simulate(PARAMS, 1, 60, orders=orders)
    assert 0 < result.order_filled[0] < 1000
    assert result.order_filled[1] > 1
    assert result.order_filled.sum() <= 1059


def test_orders_on_both_sides_are_refused():
    with pytest.raises(ValueError, match="one side"):
        simulate(PARAMS, 1, 10, orders=[(0, 1), (1, -1)])


@pytest.mark.parametrize("sign", [1, -1])
def test_trading_slowly_costs_less_in_the_simulator(sign):
    runs = [[execute(PARAMS, seed, sign * 300, t, after=5) for seed in range(8)] for t in (5, 120)]
    fast, slow = (np.mean([run.impact for run in row]) for row in runs)
    assert fast > slow > 0


def test_flow_impact_finds_a_known_slope():
    rng = np.random.default_rng(1)
    flow = rng.integers(-50, 51, 2000)
    # Trades halfway through each second move the mid by 0.2 ticks per lot at once.
    mid = np.repeat(np.concatenate([[0], np.cumsum(0.2 * flow)]), 10)
    impact = flow_impact([tape(mid, np.arange(2000) + 0.5, flow)], 10)
    assert impact.ticks_per_lot == pytest.approx(0.2)
    assert impact.r_squared == pytest.approx(1)


def test_timing_risk_of_a_random_walk():
    rng = np.random.default_rng(2)
    mid = np.cumsum(rng.normal(0, 2, 200_000))
    assert timing_risk([tape(mid, step=1.0)], 1) == pytest.approx(0, abs=1e-6)
    # An even split over T seconds has a variance of about a third of the walk's.
    assert timing_risk([tape(mid, step=1.0)], 300) == pytest.approx(2 * (300 / 3) ** 0.5, rel=0.1)
