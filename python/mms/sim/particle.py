"""A particle filter for the hidden fair value and for how informed the order flow is.

The filter follows a simple story about the market:

- The fair value moves at random, with occasional jumps.
- Noise traders buy and sell at a constant rate, whatever the fair value.
- Informed traders look at the book now and then. They buy when the fair value is far
  enough above the ask, and sell when it is far enough below the bid. How often they
  look changes slowly, and is hidden too.
- When a best price changes, somebody has just looked at the fair value, so the new
  price is a noisy reading of it. A price that does not change is no news.

A quiet market is therefore evidence as well: if the fair value were far outside the
quotes, somebody would soon trade.

Each particle is a guess of how often informed traders look. Given that rate, the
distribution of the fair value can be worked out directly on a grid of prices, so every
particle carries its own. This is a Rao-Blackwellised particle filter. Guessing the
fair value at random as well is simpler, but jumps are rare and few guesses make them:
it took more than 2,000 particles to come close to the same answer.

Only the public book and trades are used, also by `fit`, which finds the parameters.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import astuple, dataclass
from typing import NamedTuple

import numpy as np

from .market import SAMPLE_INTERVAL
from .moments import Tape

STEP = SAMPLE_INTERVAL  # Seconds between two looks at the book.

# The grid of fair values, in ticks from the mid.
CELL, REACH = 0.5, 24.0
GRID = np.arange(-REACH, REACH + CELL / 2, CELL, dtype=np.float32)[:, None]


@dataclass(frozen=True)
class FlowModel:
    """What the filter assumes. Prices are in ticks and rates per second."""

    volatility: float  # Per square root of a second, jumps included.
    jump_rate: float
    jump_share: float  # Share of the variance that comes from jumps.
    noise_rate: float  # Of noise trades on each side.
    informed_rate: float  # How often informed traders usually look at the book.
    informed_edge: float  # Least profit per lot for which they trade.
    better_offset: float  # From a best price that has just improved to the fair value.
    better_error: float  # Scale of the error of that reading.
    worse_offset: float  # The same for a best price that has just got worse.
    worse_error: float

    def transition(self) -> np.ndarray:
        """Chance to move from one cell of the grid (column) to another (row) in a step."""
        variance = self.volatility**2
        usual = variance * (1 - self.jump_share) * STEP
        jump = variance * self.jump_share / self.jump_rate
        distance = GRID - GRID.T

        def kernel(spread: float) -> np.ndarray:
            density = np.exp(-(distance**2) / (2 * spread))
            return density / density.sum(axis=0)

        # Two jumps in one step are too rare to matter.
        chance = -math.expm1(-self.jump_rate * STEP)
        moves = (1 - chance) * kernel(usual) + chance * kernel(usual + jump)
        return moves.astype(np.float32)


class Book(NamedTuple):
    bid: float
    ask: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


def _reading(error, scale):
    """Density of Student's t with 4 degrees of freedom: large errors stay possible."""
    shrink = 1 / (1 + (error / scale) ** 2 / 4)
    return 0.375 / scale * shrink * shrink * np.sqrt(shrink)


class _Evidence:
    """How well each fair value on the grid explains one step of the market.

    The parameters are numbers, or arrays with one entry per column of the result.
    """

    def __init__(self, noise, informed, edge, better, better_error, worse, worse_error):
        self.noise, self.informed, self.edge = noise, informed, edge
        self.better, self.better_error = better, better_error
        self.worse, self.worse_error = worse, worse_error

    def wants(self, book: Book) -> tuple[np.ndarray, np.ndarray]:
        """Where informed traders buy, and where they sell: 1 inside, 0 outside.

        A cell that the threshold cuts through counts in part.
        """
        beyond = (GRID - (book.ask - book.bid) / 2 - self.edge) / CELL + 0.5
        buy = np.clip(beyond, 0, 1)
        return buy, buy[::-1]

    def apply(self, weight, before: Book, after: Book, buys: int, sells: int, wants) -> None:
        """Multiply the weights by the chance of the step's trades and price changes."""
        buy, sell = wants
        weight *= np.exp(-STEP * self.informed * (buy + sell))
        for side, count in ((buy, buys), (sell, sells)):
            if count:
                chance = self.noise + self.informed * side
                # Only relative sizes matter. Real steps can hold dozens of trades, and
                # their product would otherwise be too large for a float.
                weight *= (chance / chance.max()) ** count

        # A trade that empties a best price says nothing beyond the trade itself.
        if after.bid > before.bid or (after.bid < before.bid and not sells):
            better = after.bid > before.bid
            weight *= self._price(GRID - (after.bid - before.mid), better)
        if after.ask < before.ask or (after.ask > before.ask and not buys):
            better = after.ask < before.ask
            weight *= self._price((after.ask - before.mid) - GRID, better)

    def _price(self, distance, better: bool):
        if better:
            return _reading(distance - self.better, self.better_error)
        return _reading(distance - self.worse, self.worse_error)


def _start(columns: int) -> np.ndarray:
    """What is known without any evidence: the fair value is near the mid."""
    values = np.exp(-(GRID**2) / 8)
    return np.repeat(values / values.sum(), columns, axis=1)


def _recentre(weight: np.ndarray, move: float) -> np.ndarray:
    """Shift the grid with the mid. Whatever leaves it is forgotten."""
    if abs(move) > REACH / 2:
        # The old grid hardly covers the new price, so what it says there is worthless.
        return _start(weight.shape[1]) * weight.sum(axis=0)
    shift = round(move / CELL)
    if not shift:
        return weight
    moved = np.zeros_like(weight)
    if shift > 0:
        moved[:-shift] = weight[shift:]
    else:
        moved[-shift:] = weight[:shift]
    return moved


def _normalise(weight: np.ndarray) -> np.ndarray:
    # The small constant lets the filter recover from what it held impossible.
    weight += 1e-30
    weight += 1e-9 * weight.max(axis=0)
    total = weight.sum(axis=0)
    weight /= total
    return total


class Estimate(NamedTuple):
    fair_value: float  # Mean, in ticks.
    uncertainty: float  # Standard deviation, in ticks.
    informed_rate: float  # How often informed traders look now, relative to usual.


class ParticleFilter:
    """Follows the market one step at a time.

    The informed rate returns to its usual level over `memory` seconds. `spread` is the
    standard deviation of its logarithm. With 0 it stays constant.
    """

    def __init__(
        self,
        model: FlowModel,
        particles: int = 16,
        spread: float = 0.5,
        memory: float = 600.0,
        seed: int = 0,
    ):
        self.particles, self.spread, self.seed = particles, spread, seed
        self.keep = math.exp(-STEP / memory)
        self.usual_rate = model.informed_rate
        self.moves = model.transition()
        self.evidence = _Evidence(*astuple(model)[3:])
        self.spread_seen = self.wants = None
        self.reset()

    def reset(self) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.log_rate = self.rng.normal(0, self.spread, self.particles)
        self.weight = np.full(self.particles, 1 / self.particles)
        # One column per particle: the chance of each fair value, given its rate.
        self.values = _start(self.particles)
        self.book: Book | None = None
        self.buys = self.sells = 0
        # The chance that the last step's buys, and its sells, were informed.
        self.informed_chance: tuple[float | None, float | None] = (None, None)

    def on_trade(self, side: int) -> None:
        if side > 0:
            self.buys += 1
        else:
            self.sells += 1

    def on_quote(self, bid: float, ask: float) -> Estimate:
        """Take in the last step's trades and the book as it is now."""
        after = Book(float(bid), float(ask))
        if self.book is not None:
            self._step(self.book, after)
        self.book = after
        self.buys = self.sells = 0

        chance = self.values @ self.weight
        mean = float(chance @ GRID[:, 0])
        variance = float(chance @ (GRID[:, 0] - mean) ** 2)
        rate = float(self.weight @ self._rates())
        return Estimate(after.mid + mean, math.sqrt(variance), rate)

    def _rates(self) -> np.ndarray:
        """Each particle's informed rate relative to usual, which is 1 on average."""
        return np.exp(self.log_rate - self.spread**2 / 2)

    def _step(self, before: Book, after: Book) -> None:
        if self.spread > 0:
            noise = self.spread * math.sqrt(1 - self.keep**2)
            self.log_rate *= self.keep
            self.log_rate += noise * self.rng.standard_normal(self.particles)
        informed = (self.usual_rate * self._rates()).astype(np.float32)
        self.evidence.informed = informed

        self.values = self.moves @ self.values
        spread = before.ask - before.bid
        if spread != self.spread_seen:
            self.spread_seen, self.wants = spread, self.evidence.wants(before)
        wants = self.wants
        self.informed_chance = tuple(
            self._informed(informed * side) if count else None
            for side, count in zip(wants, (self.buys, self.sells), strict=True)
        )
        self.evidence.apply(self.values, before, after, self.buys, self.sells, wants)
        self.values = _recentre(self.values, after.mid - before.mid)
        # What a column adds up to is how well its rate explains the step.
        self.weight *= _normalise(self.values)
        self.weight /= self.weight.sum()
        if 1 / (self.weight @ self.weight) < self.particles / 2:
            self._resample()

    def _informed(self, rate: np.ndarray) -> float:
        informed = float((self.values * rate).sum(axis=0) @ self.weight)
        return informed / (informed + self.evidence.noise)

    def _resample(self) -> None:
        """Replace unlikely particles with copies of likely ones."""
        points = (np.arange(self.particles) + self.rng.random()) / self.particles
        chosen = np.searchsorted(np.cumsum(self.weight), points)
        chosen = np.minimum(chosen, self.particles - 1)
        self.log_rate = self.log_rate[chosen]
        self.values = self.values[:, chosen]
        self.weight = np.full(self.particles, 1 / self.particles)


def filter_tape(models: list[FlowModel], tape: Tape) -> np.ndarray:
    """Expected fair value minus the mid at every sample, one column per model.

    The informed rate stays at its usual level, so no particles are needed. The models
    must share their volatility and jumps.
    """
    if tape.step != STEP:
        raise ValueError(f"the filter works in steps of {STEP} seconds")
    if len({astuple(model)[:3] for model in models}) > 1:
        raise ValueError("the models must share their volatility and jumps")
    moves = models[0].transition()
    columns = zip(*(astuple(model)[3:] for model in models), strict=True)
    evidence = _Evidence(*(np.array(column, dtype=np.float32) for column in columns))

    steps = len(tape.bid)
    at = np.ceil(tape.trade_time / STEP - 1e-9).astype(int)
    inside = at < steps
    buys, sells = (
        np.bincount(at[inside & (tape.trade_side == side)], minlength=steps).tolist()
        for side in (1, -1)
    )
    values = _start(len(models))
    means = np.zeros((steps, len(models)))
    books = map(Book, tape.bid.tolist(), tape.ask.tolist())
    before = next(books)
    known = {}
    for i, after in enumerate(books, 1):
        values = moves @ values
        spread = before.ask - before.bid
        if spread not in known:
            known[spread] = evidence.wants(before)
        evidence.apply(values, before, after, buys[i], sells[i], known[spread])
        values = _recentre(values, after.mid - before.mid)
        _normalise(values)
        means[i] = GRID[:, 0] @ values
        before = after
    return means


# --- Fitting -----------------------------------------------------------------------

HORIZONS = (0.5, 1.0, 5.0)  # Seconds ahead that `fit` predicts.
NUDGE = 0.03  # Change of a parameter that measures its effect.

# Informed traders are assumed to need at least one tick of profit. Prices alone hardly
# tell this edge from the rate at which they look, and the fit would push it to 0. The
# filter then expects far more informed trades than there are, and reports a rate that
# is a quarter of the usual one in a usual market. With one tick it stays close to 1.
EDGE = 1.0

# The fit starts from round numbers. Rates and errors must stay positive, so it works
# with their logarithms, and moves the offsets directly.
START = (0.1, 2.0, 1.0, 1.0, 1.0, 1.0)
_LOGS = np.array([True, True, False, True, False, True])
_LOW = np.array([math.log(0.001), math.log(0.05), 0.0, math.log(0.3), -5.0, math.log(0.3)])
_HIGH = np.array([math.log(10), math.log(50), 5.0, math.log(10), 5.0, math.log(10)])


def measure_jumps(tapes: list[Tape], horizon: float = 5.0) -> tuple[float, float, float]:
    """Volatility, jump rate and jump share from the sizes of public price moves.

    Without jumps, moves are normal. Their fourth and sixth cumulants would then be 0,
    and with jumps they give the number and the size of the jumps.
    """
    ahead = round(horizon / STEP)
    minute = round(60 / STEP)
    slow = np.concatenate([tape.mid[minute:] - tape.mid[:-minute] for tape in tapes])
    move = np.concatenate([tape.mid[ahead:] - tape.mid[:-ahead] for tape in tapes])
    second, fourth, sixth = (float(np.mean(move**k)) for k in (2, 4, 6))
    fourth_cumulant = fourth - 3 * second**2
    sixth_cumulant = sixth - 15 * fourth * second + 30 * second**3
    if fourth_cumulant <= 0 or sixth_cumulant <= 0:
        raise ValueError("no sign of jumps in these tapes, so use longer ones")
    jump_variance = sixth_cumulant / (5 * fourth_cumulant)
    rate = fourth_cumulant / (3 * jump_variance**2 * horizon)
    volatility = float(slow.std() / 60**0.5)
    share = min(max(rate * jump_variance / volatility**2, 0.05), 0.9)
    return volatility, share * volatility**2 / jump_variance, share


def _model(start: FlowModel, point: np.ndarray) -> FlowModel:
    noise, informed, *readings = np.where(_LOGS, np.exp(point), point).tolist()
    return FlowModel(*astuple(start)[:3], noise, informed, start.informed_edge, *readings)


def _errors(job: tuple[FlowModel, np.ndarray, Tape]) -> tuple[np.ndarray, np.ndarray, float]:
    """Curvature and slope of the squared prediction error on one tape, and the error."""
    start, point, tape = job
    points = [point, *(point + NUDGE * row for row in np.eye(len(point)))]
    means = filter_tape([_model(start, p) for p in points], tape)
    effect = (means[:, 1:] - means[:, :1]) / NUDGE
    curvature, slope, missed = 0.0, 0.0, 0.0
    for horizon in HORIZONS:
        ahead = round(horizon / STEP)
        move = tape.mid[ahead:] - tape.mid[:-ahead]
        error = move - means[:-ahead, 0]
        scale = 1 / float(move @ move)
        curvature = curvature + scale * effect[:-ahead].T @ effect[:-ahead]
        slope = slope + scale * effect[:-ahead].T @ error
        missed += scale * float(error @ error) / len(HORIZONS)
    return curvature, slope, missed


def fit(
    tapes: list[Tape],
    rounds: int = 15,
    run: Callable[[Callable, Iterable], Iterable] = map,
    report: Callable[[int, float, FlowModel], None] | None = None,
) -> FlowModel:
    """The parameters whose fair value best predicts the mid over the next seconds.

    Volatility and jumps come from the moves of the mid. The rest minimise the squared
    error with the Levenberg-Marquardt method. Maximum likelihood is the usual choice,
    but the readings are cruder than real quotes, and it then trusts them far too much:
    its fair value was a worse guess than the mid. `run` can be a pool's `map`.
    """
    start = FlowModel(*measure_jumps(tapes), *START[:2], EDGE, *START[2:])
    point = np.array(START)
    point[_LOGS] = np.log(point[_LOGS])

    def measure(at: np.ndarray):
        parts = list(run(_errors, [(start, at, tape) for tape in tapes]))
        return tuple(sum(column) / len(parts) for column in zip(*parts, strict=True))

    curvature, slope, missed = measure(point)
    caution = 0.1
    for i in range(rounds):
        # A parameter at its limit stays there while the data pushes it outwards.
        stuck = ((point <= _LOW) & (slope < 0)) | ((point >= _HIGH) & (slope > 0))
        free = np.flatnonzero(~stuck)
        part = curvature[np.ix_(free, free)]
        damped = part + caution * np.diag(np.diag(part) + 1e-9)
        step = np.zeros(len(point))
        step[free] = np.clip(np.linalg.solve(damped, slope[free]), -1, 1)
        trial = np.clip(point + step, _LOW, _HIGH)
        result = measure(trial)
        if result[2] < missed:
            gained = missed - result[2]
            point, (curvature, slope, missed) = trial, result
            caution /= 5
        else:
            gained = None
            caution *= 5
        if report:
            report(i, missed, _model(start, point))
        if (gained is not None and gained < 1e-6) or caution > 1e3:
            break
    return _model(start, point)
