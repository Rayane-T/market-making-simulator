import math

import pytest

from mms.sim.forecast import Forecast
from mms.sim.market import Observation
from mms.sim.strategies import AvellanedaStoikov, FixedSpread, OrderFlow


def see(inventory=0, bid_size=10, ask_size=10, time=0.0):
    return Observation(time, 99, 101, bid_size, ask_size, inventory)


def test_fixed_spread_ignores_inventory():
    strategy = FixedSpread(2)
    assert strategy.quote(see()) == (98, 102)
    assert strategy.quote(see(inventory=100)) == (98, 102)


def test_quotes_round_away_from_the_centre():
    assert FixedSpread(1.2).quote(see()) == (98, 102)


def test_avellaneda_stoikov_matches_the_paper():
    strategy = AvellanedaStoikov(risk_aversion=0.01, volatility=2, decay=0.5, horizon=60)
    # Section 3.2: the centre is mid - q * gamma * sigma^2 * T, and the full spread is
    # gamma * sigma^2 * T + (2 / gamma) * ln(1 + gamma / k).
    assert strategy.centre(see(inventory=20)) == pytest.approx(100 - 2 * 0.01 * 4 * 60)
    full = 0.01 * 4 * 60 + 2 / 0.01 * math.log(1 + 0.01 / 0.5)
    assert 2 * strategy.half_spread == pytest.approx(full)


def test_long_inventory_lowers_both_quotes():
    strategy = AvellanedaStoikov(risk_aversion=0.01, volatility=2, decay=0.5)
    flat, long = strategy.quote(see()), strategy.quote(see(inventory=50))
    assert long[0] < flat[0] and long[1] < flat[1]


def test_order_flow_moves_quotes_towards_the_forecast_and_forgets():
    forecast = Forecast((0.0, 1.0, 0.0, 0.0), 5.0)
    strategy = OrderFlow(0.001, 2, 0.5, forecast=forecast)
    strategy.reset()
    plain = AvellanedaStoikov(0.001, 2, 0.5).centre(see())
    assert strategy.centre(see()) == plain
    strategy.on_trade(0.0, 1, 9)
    assert strategy.centre(see()) == pytest.approx(plain + 3)
    assert strategy.centre(see(time=1.0)) == pytest.approx(plain + 3 / math.e)
    strategy.reset()
    assert strategy.centre(see()) == plain
