"""Common interface of every priced instrument.

Prices are *per unit* (one option contract, one EUR of bond / swap notional); the position
size lives in :class:`pnl_explain.portfolio.Trade`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from ..market import MarketState


class Instrument(ABC):
    desk: str = ""
    equity_underlyings: tuple[str, ...] = ()

    @abstractmethod
    def price(self, market: MarketState) -> float:
        """Dirty value per unit at ``market.time``."""

    def cashflow(self, t0: float, t1: float) -> float:
        """Cash paid to the holder in the interval (t0, t1], per unit."""
        return 0.0

    @property
    @abstractmethod
    def description(self) -> str: ...
