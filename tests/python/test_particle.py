import math
from dataclasses import replace

import numpy as np
import pytest

from mms.sim.market import MarketParams, Observation, Strategy, simulate
from mms.sim.moments import Tape
from mms.sim.particle import (
    EDGE,
    START,
    FlowModel,
    ParticleFilter,
    filter_tape,
    fit,
    measure_jumps,
)
from mms.sim.strategies import FilteredValue

MODEL = FlowModel(
    volatility=2.8,
    jump_rate=0.07,
    jump_share=0.45,
    noise_rate=0.1,
    informed_rate=4,
    informed_edge=1,
    better_offset=1.0,
    better_error=1.0,
    worse_offset=0.5,
    worse_error=1.5,
)

PARAMS = MarketParams(
    volatility=2.8,
    jump_rate=0.07,
    jump_share=0.45,
    burst_rate=0.04,
    burst_continue=0.56,
    burst_gap=0.065,
    noise_reach=5.7,
    order_size_median=18,
    order_size_sigma=1.5,
    informed_rate=4.4,
    informed_edge=1.2,
    informed_size_ratio=3.3,
    makers=12,
    fastest_refresh=6,
    slowest_refresh=0.23,
    half_spread=0.73,
    widest_half_spread=22,
    quote_noise=0.35,
    maker_size=6,
    size_growth=0.45,
)

# One row per 0.1 s: the bid and ask at its end, and the buys and sells during it.
SCRIPT = [
    (99, 101, 0, 0),
    (99, 101, 0, 0),
    (99, 101, 1, 0),
    (99, 101, 0, 0),
    (99, 102, 2, 0),  # The buys emptied the best ask.
    (100, 102, 0, 0),
    (100, 102, 0, 0),
    (100, 103, 0, 0),
    (101, 103, 1, 0),
    (101, 103, 0, 1),
    (99, 103, 0, 1),  # The sell emptied the best bid.
    (99, 102, 0, 0),
    (98, 102, 0, 0),
    (98, 101, 1, 1),
    (98, 101, 0, 0),
    (98, 101, 0, 0),
]


def follow(script, model=MODEL, **settings):
    """The estimates after each row, one row each."""
    particles = ParticleFilter(model, **settings)
    return feed(particles, script)


def feed(particles, script):
    estimates = []
    for bid, ask, buys, sells in script:
        for side in [1] * buys + [-1] * sells:
            particles.on_trade(side)
        estimates.append(particles.on_quote(bid, ask))
    return np.array(estimates)


def alone(script, model=MODEL):
    return follow(script, model, particles=1, spread=0.0)


@pytest.fixture(scope="module")
def tapes():
    return [Tape.from_result(simulate(PARAMS, seed, 600)) for seed in (1, 2, 3)]


# --- Against a plain particle filter --------------------------------------------------


def guess(model, script, seed, count=50_000):
    """Mean and standard deviation of the fair value, from many random guesses of it."""
    rng = np.random.default_rng(seed)

    def reading(error, scale):
        return (1 + (error / scale) ** 2 / 4) ** -2.5 / scale

    variance = model.volatility**2 * 0.1
    usual = math.sqrt(variance * (1 - model.jump_share))
    jump = math.sqrt(model.volatility**2 * model.jump_share / model.jump_rate)
    bid, ask, *_ = script[0]
    value = rng.normal((bid + ask) / 2, 2, count)
    estimates = [(value.mean(), value.std())]
    for new_bid, new_ask, buys, sells in script[1:]:
        jumps = rng.poisson(model.jump_rate * 0.1, count)
        value = value + rng.normal(0, usual, count) + rng.normal(0, jump, count) * np.sqrt(jumps)

        buy = model.informed_rate * (value - ask >= model.informed_edge)
        sell = model.informed_rate * (bid - value >= model.informed_edge)
        weight = np.exp(-0.1 * (buy + sell))
        weight *= (model.noise_rate + buy) ** buys * (model.noise_rate + sell) ** sells
        for new, old, away, emptied in (
            (new_bid, bid, value - new_bid, sells),
            (-new_ask, -ask, new_ask - value, buys),
        ):
            if new > old:
                weight *= reading(away - model.better_offset, model.better_error)
            elif new < old and not emptied:
                weight *= reading(away - model.worse_offset, model.worse_error)

        weight /= weight.sum()
        mean = weight @ value
        estimates.append((mean, math.sqrt(weight @ (value - mean) ** 2)))
        value = rng.choice(value, count, p=weight)
        bid, ask = new_bid, new_ask
    return np.array(estimates)


@pytest.mark.parametrize("edge", [0.75, 1.0])
def test_agrees_with_random_guesses_of_the_fair_value(edge):
    model = replace(MODEL, informed_edge=edge)
    runs = np.array([guess(model, SCRIPT, seed) for seed in range(8)])
    # Four standard errors of the random guesses, and a tenth of a tick for the grid:
    # that is how much its estimates change with cells eight times as fine.
    tolerance = 4 * runs.std(axis=0, ddof=1) / math.sqrt(len(runs)) + 0.1
    difference = np.abs(alone(SCRIPT, model)[:, :2] - runs.mean(axis=0))
    assert tolerance.max() < 0.35
    assert (difference < tolerance).all()


def test_a_tape_gives_the_same_as_one_step_at_a_time(tapes):
    tape = tapes[0]
    step = np.ceil(tape.trade_time / 0.1 - 1e-9).astype(int)
    buys, sells = (
        np.bincount(step[tape.trade_side == side], minlength=len(tape.bid) + 1) for side in (1, -1)
    )
    script = zip(tape.bid, tape.ask, buys, sells, strict=False)
    other = replace(MODEL, noise_rate=0.3, informed_edge=0.6, worse_offset=1.0)
    means = filter_tape([MODEL, other], tape)
    np.testing.assert_allclose(means[:, 0], alone(script)[:, 0] - tape.mid, atol=1e-4)
    assert np.abs(means[:, 0] - means[:, 1]).max() > 0.1


def test_a_tape_needs_the_right_step_and_shared_jumps(tapes):
    with pytest.raises(ValueError, match="steps"):
        filter_tape([MODEL], replace(tapes[0], step=1.0))
    with pytest.raises(ValueError, match="share"):
        filter_tape([MODEL, replace(MODEL, volatility=1.0)], tapes[0])


# --- Behaviour ------------------------------------------------------------------------


@pytest.mark.parametrize(("buys", "sells", "sign"), [(1, 0, 1), (0, 1, -1)])
def test_trades_move_the_value_in_their_direction(buys, sells, sign):
    estimates = alone([(99, 101, 0, 0), (99, 101, buys, sells), (99, 101, buys, sells)])
    moves = sign * np.diff(estimates[:, 0])
    assert (moves > 0.5).all()


@pytest.mark.parametrize("settings", [{"particles": 1, "spread": 0.0}, {}])
def test_a_mirrored_market_gives_the_mirrored_value(settings):
    mirrored = [(-ask, -bid, sells, buys) for bid, ask, buys, sells in SCRIPT]
    one, other = follow(SCRIPT, **settings), follow(mirrored, **settings)
    np.testing.assert_allclose(one * [-1, 1, 1], other, atol=1e-4)


def test_a_quiet_market_is_evidence():
    quiet = [(99, 101, 0, 0)] * 30
    nobody_looks = replace(MODEL, informed_rate=1e-9)
    watched, unwatched = alone(quiet), alone(quiet, nobody_looks)
    assert watched[-1, 0] == pytest.approx(100, abs=1e-3)
    assert watched[-1, 1] < watched[0, 1] < unwatched[-1, 1]


def test_the_informed_rate_follows_the_flow():
    quiet = follow([(99, 101, 0, 0)] * 100)[:, 2]
    busy = follow([(99 + i, 101 + i, 1, 0) for i in range(30)])[:, 2]
    assert quiet[-1] < 0.8 * quiet[0]
    assert busy[-1] > 1.5 * busy[0]


def test_the_informed_rate_keeps_its_spread_without_evidence():
    nobody_looks = replace(MODEL, informed_rate=1e-9)
    particles = ParticleFilter(nobody_looks, particles=2000, spread=0.5, memory=1.0)
    feed(particles, [(99, 101, 0, 0)] * 50)
    assert particles.log_rate.mean() == pytest.approx(0, abs=0.05)
    assert particles.log_rate.std() == pytest.approx(0.5, abs=0.05)


def test_reset_forgets_everything():
    particles = ParticleFilter(MODEL)
    first = feed(particles, SCRIPT)
    particles.on_trade(1)
    particles.reset()
    np.testing.assert_array_equal(feed(particles, SCRIPT), first)


@pytest.mark.parametrize(
    "after",
    [(199, 201, 0, 0), (-100_000, -99_998, 0, 5), (103, 101, 1, 1), (0, 1000, 1, 0)],
    ids=["gap up", "gap down", "crossed", "wide"],
)
@pytest.mark.parametrize("settings", [{"particles": 1, "spread": 0.0}, {}])
def test_strange_books_are_survived(after, settings):
    script = [(99, 101, 0, 0)] * 3 + [after] * 3 + [(99, 101, 0, 0)] * 100
    estimates = follow(script, **settings)
    assert np.isfinite(estimates).all()
    assert (estimates[:, 1] > 0).all()
    assert estimates[-1, 0] == pytest.approx(100, abs=0.5)


# --- Fitting --------------------------------------------------------------------------


def walk(seed, volatility, jump_rate, jump_share, steps=1_000_000):
    """A tape without trades, whose mid is the fair value."""
    rng = np.random.default_rng(seed)
    variance = volatility**2
    move = rng.normal(0, math.sqrt(variance * (1 - jump_share) * 0.1), steps)
    size = math.sqrt(variance * jump_share / jump_rate)
    move += rng.normal(0, size, steps) * np.sqrt(rng.poisson(jump_rate * 0.1, steps))
    mid, ones, none = np.cumsum(move), np.ones(steps), np.zeros(0)
    return Tape(0.1, mid - 1, mid + 1, ones, ones, none, none, none, none, none)


def test_jumps_are_measured_roughly():
    # Few but large jumps. Smaller ones leave the rate vague even after 100 hours.
    tapes = [walk(seed, volatility=2.8, jump_rate=0.05, jump_share=0.7) for seed in range(4)]
    volatility, rate, share = measure_jumps(tapes)
    assert volatility == pytest.approx(2.8, rel=0.05)
    assert rate == pytest.approx(0.05, rel=0.3)
    assert share == pytest.approx(0.7, abs=0.12)


def missed(model, tape, ahead=10):
    """Squared error of the predicted mid a second ahead, relative to no prediction."""
    move = tape.mid[ahead:] - tape.mid[:-ahead]
    error = move - filter_tape([model], tape)[:-ahead, 0]
    return (error @ error) / (move @ move)


def test_fit_improves_on_its_start(tapes):
    reported = []
    model = fit(tapes[:2], rounds=3, report=lambda i, error, _: reported.append(error))
    start = FlowModel(*measure_jumps(tapes[:2]), *START[:2], EDGE, *START[2:])
    assert reported == sorted(reported, reverse=True)
    # The last tape was not used for the fit.
    for tape in tapes:
        assert missed(model, tape) < missed(start, tape) - 0.02


# --- The strategy ---------------------------------------------------------------------


def make(**changes):
    settings = {"risk_aversion": 0.001, "volatility": 2.8, "decay": 0.5, "margin": 2.0}
    strategy = FilteredValue(**settings | changes, model=MODEL)
    strategy.reset()
    return strategy


def quotes(strategy, script, inventory=0):
    """Its quotes after each row, and the estimates of a filter that saw the same."""
    given = []
    for i, (bid, ask, buys, sells) in enumerate(script):
        for side in [1] * buys + [-1] * sells:
            strategy.on_trade(i / 10, side, 5)
        given.append(strategy.quote(Observation(i / 10, bid, ask, 10, 10, inventory)))
    return given, follow(script)


def around(centre, half_spread):
    return math.floor(centre - half_spread), math.ceil(centre + half_spread)


def test_quotes_depend_only_on_what_is_public():
    seen = []

    class Noted(Strategy):
        def reset(self):
            self.inner = make()

        def on_trade(self, *trade):
            seen.append((trade, None))
            self.inner.on_trade(*trade)

        def quote(self, observation):
            seen.append((observation, self.inner.quote(observation)))
            return seen[-1][1]

    result = simulate(PARAMS, 4, 120, Noted())
    assert len(result.fill_time) > 0
    assert Observation._fields == ("time", "bid", "ask", "bid_size", "ask_size", "inventory")

    # The same public information without the simulator gives the same quotes.
    again = make()
    for public, wanted in seen:
        if wanted is None:
            again.on_trade(*public)
        else:
            assert again.quote(public) == wanted


def test_flat_quotes_are_centred_on_the_estimate():
    strategy = make(follow_flow=False)
    given, estimates = quotes(strategy, SCRIPT)
    assert given == [around(value, strategy.half_spread) for value in estimates[:, 0]]
    assert np.abs(estimates[:, 0] - [(bid + ask) / 2 for bid, ask, *_ in SCRIPT]).max() > 1


def test_inventory_skews_the_quotes():
    strategy = make(follow_flow=False)
    given, estimates = quotes(strategy, SCRIPT, inventory=50)
    skew = 5 * 0.001 * 2.8**2 * 60
    assert given == [around(value - skew, strategy.half_spread) for value in estimates[:, 0]]


def test_the_width_follows_the_flow_only_if_asked():
    busy = [(99 + i, 101 + i, 1, 0) for i in range(30)]
    strategy = make(follow_flow=False)
    given, _ = quotes(strategy, busy)
    # Rounding outwards adds less than a tick on each side.
    assert all(0 <= ask - bid - 2 * strategy.half_spread < 2 for bid, ask in given)

    strategy = make(margin=10.0, follow_flow=True)
    given, estimates = quotes(strategy, busy)
    half_spreads = strategy.half_spread + 10 * (estimates[:, 2] - 1)
    assert given == [around(v, h) for v, h in zip(estimates[:, 0], half_spreads, strict=True)]
    assert given[-1][1] - given[-1][0] > given[0][1] - given[0][0] + 5


def test_many_trades_in_one_step_do_not_overflow():
    tracker = ParticleFilter(MODEL)
    tracker.on_quote(99, 101)
    for _ in range(500):
        tracker.on_trade(1)
    assert all(math.isfinite(x) for x in tracker.on_quote(99, 101))


@pytest.mark.parametrize("jump", [15, 25, 40, 47, 60])
def test_a_large_move_is_followed_at_once(jump):
    tracker = ParticleFilter(MODEL)
    for _ in range(20):
        tracker.on_quote(99, 101)
    assert tracker.on_quote(99 + jump, 101 + jump).fair_value == pytest.approx(100 + jump, abs=2)


def test_jumps_cannot_be_measured_without_any():
    mid = np.cumsum(np.random.default_rng(0).choice([-1.0, 1.0], 5000))
    ones = np.ones(5000)
    none = np.empty(0)
    tape = Tape(0.1, mid - 1, mid + 1, ones, ones, none, none, none, none, none)
    with pytest.raises(ValueError, match="longer"):
        measure_jumps([tape])
