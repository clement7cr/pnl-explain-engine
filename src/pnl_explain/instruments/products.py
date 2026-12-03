"""Concrete instruments of the book: listed index options, fixed-rate bonds, IRS."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..market import MarketState
from .base import Instrument
from .black_scholes import bs_price


@dataclass
class EuropeanOption(Instrument):
    """European option on an equity index, priced off the implied-vol surface.

    The vol is read at the option's current moneyness K/S ("sticky moneyness"), so the
    delta computed by bump-and-reprice includes the skew effect.
    """

    underlying: str
    strike: float
    maturity: float  # absolute time in years since the simulation start
    is_call: bool
    multiplier: float = 10.0
    desk: str = "EQD"

    @property
    def equity_underlyings(self) -> tuple[str, ...]:  # type: ignore[override]
        return (self.underlying,)

    def price(self, market: MarketState) -> float:
        t = self.maturity - market.time
        s = market.spots[self.underlying]
        if t <= 0.0:
            payoff = max(s - self.strike, 0.0) if self.is_call else max(self.strike - s, 0.0)
            return self.multiplier * payoff
        vol = market.surfaces[self.underlying].vol(t, self.strike / s)
        r = float(market.curve.zero_rate(t))
        q = market.dividend_yields[self.underlying]
        return self.multiplier * bs_price(s, self.strike, t, r, q, vol, self.is_call)

    @property
    def description(self) -> str:
        kind = "Call" if self.is_call else "Put"
        return f"{self.underlying} {kind} K={self.strike:,.0f} T={self.maturity:.2f}y"


@dataclass
class IndexForward(Instrument):
    """Forward on an equity index (used by the desk to hedge its delta).

    Value per contract = multiplier * (S e^{-q tau} - K e^{-r tau}).
    """

    underlying: str
    strike: float
    maturity: float
    multiplier: float = 10.0
    desk: str = "EQD"

    @property
    def equity_underlyings(self) -> tuple[str, ...]:  # type: ignore[override]
        return (self.underlying,)

    def price(self, market: MarketState) -> float:
        t = max(self.maturity - market.time, 0.0)
        s = market.spots[self.underlying]
        q = market.dividend_yields[self.underlying]
        df = float(market.curve.discount(t)) if t > 0 else 1.0
        return self.multiplier * (s * np.exp(-q * t) - self.strike * df)

    @property
    def description(self) -> str:
        return f"{self.underlying} Forward K={self.strike:,.0f} T={self.maturity:.2f}y"


@dataclass
class FixedRateBond(Instrument):
    """Bullet bond with annual coupons, per unit of notional (dirty price)."""

    maturity: float
    coupon: float
    name: str = "BOND"
    desk: str = "RATES"

    def __post_init__(self) -> None:
        n = int(np.ceil(self.maturity + 1e-9)) + 1
        times = self.maturity - np.arange(n, dtype=float)
        self._times = np.sort(times[times > -1.0])
        flows = np.full(self._times.shape, self.coupon)
        flows[-1] += 1.0
        self._flows = flows

    def price(self, market: MarketState) -> float:
        tau = self._times - market.time
        alive = tau > 1e-12
        if not np.any(alive):
            return 0.0
        return float(np.sum(self._flows[alive] * market.curve.discount(tau[alive])))

    def cashflow(self, t0: float, t1: float) -> float:
        mask = (self._times > t0 + 1e-12) & (self._times <= t1 + 1e-12)
        return float(np.sum(self._flows[mask]))

    @property
    def description(self) -> str:
        return f"{self.name} {self.coupon:.2%} T={self.maturity:.2f}y"


@dataclass
class InterestRateSwap(Instrument):
    """Fixed-vs-float IRS with annual fixed payments, single-curve.

    Simplification (documented in the methodology): the floating leg is valued at par,
    i.e. ``1 - DF(T_n)``, ignoring the current fixing. Full reval and explain use the same
    pricer, so this assumption does not create artificial unexplained PnL.
    """

    maturity: float
    fixed_rate: float
    receive_fixed: bool
    desk: str = "RATES"

    def __post_init__(self) -> None:
        n = int(np.ceil(self.maturity + 1e-9)) + 1
        times = self.maturity - np.arange(n, dtype=float)
        self._times = np.sort(times[times > -1.0])

    def price(self, market: MarketState) -> float:
        tau = self._times - market.time
        alive = tau > 1e-12
        if not np.any(alive):
            return 0.0
        dfs = market.curve.discount(tau[alive])
        fixed_leg = self.fixed_rate * float(np.sum(dfs))
        float_leg = 1.0 - float(dfs[-1])
        value = fixed_leg - float_leg
        return value if self.receive_fixed else -value

    def cashflow(self, t0: float, t1: float) -> float:
        mask = (self._times > t0 + 1e-12) & (self._times <= t1 + 1e-12)
        fixed = self.fixed_rate * int(np.sum(mask))
        return fixed if self.receive_fixed else -fixed

    @property
    def description(self) -> str:
        side = "Rec" if self.receive_fixed else "Pay"
        return f"IRS {side} {self.fixed_rate:.2%} T={self.maturity:.2f}y"
