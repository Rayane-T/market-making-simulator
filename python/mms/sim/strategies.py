"""Quoting strategies, from simplest to most elaborate."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .forecast import FlowFeatures, Forecast
from .market import Observation, Strategy
from .particle import Estimate, FlowModel, ParticleFilter


def _around(centre: float, half_spread: float) -> tuple[int, int]:
    # Rounding outwards never quotes a better price than the strategy asked for.
    return math.floor(centre - half_spread), math.ceil(centre + half_spread)


@dataclass
class FixedSpread(Strategy):
    """Quotes the same distance either side of the mid, whatever it holds."""

    half_spread: float

    def quote(self, observation: Observation) -> tuple[int, int]:
        return _around(observation.mid, self.half_spread)


@dataclass
class AvellanedaStoikov(Strategy):
    """Avellaneda and Stoikov (2008), with a constant time to the horizon.

    The paper trades until a closing time. Crypto never closes, so the time left is
    held at `horizon`. Fills are assumed to arrive at rate A * exp(-decay * distance),
    and inventory is counted in units of `lot_size` lots.

    The model assumes that fills say nothing about where the price goes next.
    `margin` widens both quotes to make up for that. It is 0 in the paper.
    """

    risk_aversion: float
    volatility: float  # Ticks per square root of a second.
    decay: float  # Per tick.
    horizon: float = 60.0
    lot_size: int = 10
    margin: float = 0.0  # Ticks.

    def centre(self, observation: Observation) -> float:
        held = observation.inventory / self.lot_size
        return observation.mid - held * self.risk_aversion * self.volatility**2 * self.horizon

    @property
    def half_spread(self) -> float:
        gamma = self.risk_aversion
        inventory_risk = gamma * self.volatility**2 * self.horizon / 2
        return inventory_risk + math.log1p(gamma / self.decay) / gamma + self.margin

    def quote(self, observation: Observation) -> tuple[int, int]:
        return _around(self.centre(observation), self.half_spread)


@dataclass
class OrderFlow(AvellanedaStoikov):
    """Avellaneda-Stoikov around a forecast of the price instead of the mid.

    When recent trades and the book point up, both quotes move up. The ask is then
    harder for informed buyers to take, and the bid is more likely to be filled.
    """

    forecast: Forecast = field(kw_only=True)

    def reset(self) -> None:
        self.features = FlowFeatures()

    def on_trade(self, time: float, side: int, size: int) -> None:
        self.features.on_trade(time, side, size)

    def centre(self, observation: Observation) -> float:
        features = self.features.on_quote(
            observation.time, observation.mid, observation.bid_size, observation.ask_size
        )
        return super().centre(observation) + self.forecast(features)


@dataclass
class FilteredValue(AvellanedaStoikov):
    """Avellaneda-Stoikov around a particle filter's estimate of the hidden fair value.

    The filter also estimates how often informed traders look at the book. The margin
    pays for losses to them. With `follow_flow` it grows and shrinks in proportion.
    """

    model: FlowModel = field(kw_only=True)
    follow_flow: bool = False

    def reset(self) -> None:
        self.filter = ParticleFilter(self.model)

    def on_trade(self, time: float, side: int, size: int) -> None:
        self.filter.on_trade(side)

    def see(self, observation: Observation) -> Estimate:
        return self.filter.on_quote(observation.bid, observation.ask)

    def quote(self, observation: Observation) -> tuple[int, int]:
        estimate = self.see(observation)
        centre = self.centre(observation) - observation.mid + estimate.fair_value
        extra = self.margin * (estimate.informed_rate - 1) if self.follow_flow else 0.0
        return _around(centre, self.half_spread + extra)
