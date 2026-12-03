"""Snapshot of all market data needed to value the book on one day."""

from __future__ import annotations

from dataclasses import dataclass, replace

from .curves import ZeroCurve
from .vol_surface import VolSurface


@dataclass(frozen=True)
class MarketState:
    day: int  # business-day index since the start of the simulation
    time: float  # valuation time in years (day / 252)
    spots: dict[str, float]
    dividend_yields: dict[str, float]
    curve: ZeroCurve
    surfaces: dict[str, VolSurface]

    # ----- immutable "with_" helpers used by bumps and by incident injection -----------
    def with_spot(self, name: str, value: float) -> MarketState:
        spots = dict(self.spots)
        spots[name] = value
        return replace(self, spots=spots)

    def with_curve(self, curve: ZeroCurve) -> MarketState:
        return replace(self, curve=curve)

    def with_surface(self, name: str, surface: VolSurface) -> MarketState:
        surfaces = dict(self.surfaces)
        surfaces[name] = surface
        return replace(self, surfaces=surfaces)

    def with_time(self, time: float) -> MarketState:
        """Same market quotes, different valuation time (used for theta)."""
        return replace(self, time=time)
