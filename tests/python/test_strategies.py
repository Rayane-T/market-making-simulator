from mms.sim.market import Observation
from mms.sim.strategies import FixedSpread


def see(inventory=0, bid_size=10, ask_size=10, time=0.0):
    return Observation(time, 99, 101, bid_size, ask_size, inventory)


def test_fixed_spread_ignores_inventory():
    strategy = FixedSpread(2)
    assert strategy.quote(see()) == (98, 102)
    assert strategy.quote(see(inventory=100)) == (98, 102)


def test_quotes_round_away_from_the_centre():
    assert FixedSpread(1.2).quote(see()) == (98, 102)
