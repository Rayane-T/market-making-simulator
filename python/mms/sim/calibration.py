"""Fits the market's parameters so that simulated moments match real ones."""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

from .market import MarketParams, simulate
from .moments import Tape, moments

# The range searched for each parameter, on a log scale except for those in _LINEAR.
BOUNDS: dict[str, tuple[float, float]] = {
    "volatility": (1.0, 5.0),
    "jump_rate": (0.005, 1.0),
    "jump_share": (0.05, 0.9),
    "burst_rate": (0.01, 1.0),
    "burst_continue": (0.05, 0.9),
    "burst_gap": (0.005, 2.0),
    "noise_reach": (0.3, 30.0),
    "order_size_median": (4.0, 30.0),
    "order_size_sigma": (0.7, 2.2),
    "informed_rate": (0.3, 30.0),
    "informed_edge": (0.05, 5.0),
    "informed_size_ratio": (0.3, 20.0),
    "fastest_refresh": (1.0, 20.0),
    "slowest_refresh": (0.02, 2.0),
    "half_spread": (0.05, 5.0),
    "widest_half_spread": (5.0, 80.0),
    "quote_noise": (0.05, 3.0),
    "maker_size": (3.0, 60.0),
    "size_growth": (0.0, 2.0),
}
_LINEAR = {"burst_continue", "jump_share", "size_growth"}
MAKERS = 12


def targets(days: list[dict[str, float]]) -> dict[str, tuple[float, float]]:
    """Mean of each moment over the days, and how far from it still counts as close.

    The tolerance is the spread between days, but at least 5% of the mean and 0.01.
    """
    result = {}
    for name in days[0]:
        values = np.array([day[name] for day in days])
        tolerance = max(values.std(ddof=1), 0.05 * abs(values.mean()), 0.01)
        result[name] = (float(values.mean()), float(tolerance))
    return result


def distance(simulated: dict[str, float], target: dict[str, tuple[float, float]]) -> float:
    """Mean squared gap in tolerances. Gaps above 10 count as 10, so none dominates."""
    gaps = [(simulated[name] - mean) / tolerance for name, (mean, tolerance) in target.items()]
    return float(np.mean(np.minimum(np.abs(np.nan_to_num(gaps, nan=10.0)), 10.0) ** 2))


def average_moments(params: MarketParams, seeds: Iterable[int], duration: float) -> dict:
    runs = [moments(Tape.from_result(simulate(params, seed, duration))) for seed in seeds]
    return {name: float(np.mean([run[name] for run in runs])) for name in runs[0]}


def _decode(point: np.ndarray) -> MarketParams:
    values = {}
    for x, (name, (low, high)) in zip(np.clip(point, 0, 1), BOUNDS.items(), strict=True):
        values[name] = low + x * (high - low) if name in _LINEAR else low * (high / low) ** x
    return MarketParams(makers=MAKERS, **values)


def _encode(params: MarketParams) -> np.ndarray:
    point = []
    for name, (low, high) in BOUNDS.items():
        value = getattr(params, name)
        point.append(
            (value - low) / (high - low)
            if name in _LINEAR
            else np.log(value / low) / np.log(high / low)
        )
    return np.array(point)


class Objective:
    """Distance to the target at a point of the search. Picklable, for a process pool."""

    def __init__(self, target, seeds=range(4), duration=3600.0):
        self.target, self.seeds, self.duration = target, tuple(seeds), duration

    def __call__(self, point: np.ndarray) -> float:
        # The same seeds every time, so two points differ only in their parameters.
        return distance(average_moments(_decode(point), self.seeds, self.duration), self.target)


def fit(
    objective: Callable[[np.ndarray], float],
    start: MarketParams,
    pool_map=map,
    generations: int = 40,
    population: int = 32,
    seed: int = 0,
    report: Callable[[str], None] = print,
) -> MarketParams:
    """Cross-entropy search: sample around the best points so far, and narrow down."""
    rng = np.random.default_rng(seed)
    centre = _encode(start)
    width = np.full(len(centre), 0.15)
    best_point, best_score = centre, np.inf
    for generation in range(generations):
        points = np.clip(centre + width * rng.normal(size=(population, len(centre))), 0, 1)
        points[0], points[1] = np.clip(centre, 0, 1), best_point
        scores = np.array(list(pool_map(objective, list(points))))
        elite = points[np.argsort(scores)[: population // 4]]
        if scores.min() < best_score:
            best_point, best_score = points[scores.argmin()], scores.min()
        centre = 0.3 * centre + 0.7 * elite.mean(axis=0)
        width = 0.4 * width + 0.6 * elite.std(axis=0) + 0.002
        report(f"generation {generation + 1}: best distance {best_score:.3f}")
    return _decode(best_point)
