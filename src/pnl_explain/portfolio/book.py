"""Trades and the randomly generated (but realistic) trading book."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import TRADING_DAYS_PER_YEAR, BookConfig, SimulationConfig
from ..instruments import (
    EuropeanOption,
    FixedRateBond,
    IndexForward,
    Instrument,
    InterestRateSwap,
)
from ..market import MarketState


@dataclass(frozen=True)
class Trade:
    trade_id: str
    instrument: Instrument
    quantity: float  # contracts for options, EUR notional for bonds / swaps (signed)

    @property
    def desk(self) -> str:
        return self.instrument.desk


@dataclass
class Book:
    trades: list[Trade]

    def __len__(self) -> int:
        return len(self.trades)

    @property
    def trade_ids(self) -> list[str]:
        return [t.trade_id for t in self.trades]

    @property
    def desks(self) -> list[str]:
        return sorted({t.desk for t in self.trades})

    def desk_of(self) -> pd.Series:
        return pd.Series({t.trade_id: t.desk for t in self.trades}, name="desk")

    def value(self, market: MarketState) -> float:
        return sum(t.quantity * t.instrument.price(market) for t in self.trades)

    def to_frame(self, market: MarketState | None = None) -> pd.DataFrame:
        rows = []
        for t in self.trades:
            row = {
                "trade_id": t.trade_id,
                "desk": t.desk,
                "instrument": t.instrument.description,
                "quantity": t.quantity,
            }
            if market is not None:
                row["value_eur"] = t.quantity * t.instrument.price(market)
            rows.append(row)
        return pd.DataFrame(rows).set_index("trade_id")


def generate_book(
    book_cfg: BookConfig, sim_cfg: SimulationConfig, start_market: MarketState, rng: np.random.Generator
) -> Book:
    horizon = sim_cfg.n_days / TRADING_DAYS_PER_YEAR
    trades: list[Trade] = []
    names = [e.name for e in sim_cfg.equities]
    multipliers = {e.name: e.multiplier for e in sim_cfg.equities}

    for i in range(book_cfg.n_equity_options):
        und = names[int(rng.integers(len(names)))]
        spot0 = start_market.spots[und]
        strike = round(spot0 * rng.uniform(0.80, 1.20) / 25.0) * 25.0
        maturity = horizon + book_cfg.min_option_maturity_buffer + rng.uniform(0.0, 2.9)
        option = EuropeanOption(
            underlying=und,
            strike=strike,
            maturity=float(maturity),
            is_call=bool(rng.random() < 0.5),
            multiplier=multipliers[und],
        )
        qty = float(rng.choice([-1.0, 1.0]) * round(rng.uniform(100, 1500)))
        trades.append(Trade(f"EQD-{i + 1:03d}", option, qty))

    # Delta-hedge the option book at inception with one index forward per underlying,
    # as an equity-derivatives desk would. The hedge is static, so delta drifts with gamma.
    for und in names:
        spot0 = start_market.spots[und]
        bump = 0.01 * spot0
        up, dn = start_market.with_spot(und, spot0 + bump), start_market.with_spot(und, spot0 - bump)
        net_delta = sum(
            t.quantity * (t.instrument.price(up) - t.instrument.price(dn)) / (2 * bump)
            for t in trades
            if und in t.instrument.equity_underlyings
        )
        fwd_maturity = horizon + 0.25
        q = start_market.dividend_yields[und]
        r = float(start_market.curve.zero_rate(fwd_maturity))
        forward = IndexForward(
            underlying=und,
            strike=round(spot0 * np.exp((r - q) * fwd_maturity), 0),
            maturity=float(fwd_maturity),
            multiplier=multipliers[und],
        )
        fwd_delta = multipliers[und] * np.exp(-q * fwd_maturity)
        trades.append(Trade(f"EQD-H{und}", forward, float(-round(net_delta / fwd_delta))))

    for i in range(book_cfg.n_bonds):
        maturity = float(rng.uniform(horizon + 0.5, 30.0))
        par = float(start_market.curve.zero_rate(maturity))
        coupon = round((par + rng.uniform(-0.01, 0.01)) / 0.00125) * 0.00125
        coupon = max(coupon, 0.0)
        notional = float(rng.choice([1.0, 1.0, 1.0, -1.0]) * round(rng.uniform(5e6, 50e6), -5))
        bond = FixedRateBond(maturity=maturity, coupon=coupon, name=f"EGB{i + 1:02d}")
        trades.append(Trade(f"RAT-B{i + 1:02d}", bond, notional))

    for i in range(book_cfg.n_swaps):
        maturity = float(rng.uniform(horizon + 0.5, 30.0))
        par = float(start_market.curve.zero_rate(maturity))
        fixed = round((par + rng.uniform(-0.005, 0.005)) / 0.0001) * 0.0001
        notional = float(round(rng.uniform(10e6, 50e6), -6))
        swap = InterestRateSwap(maturity=maturity, fixed_rate=fixed, receive_fixed=bool(rng.random() < 0.5))
        trades.append(Trade(f"RAT-S{i + 1:02d}", swap, notional))

    # Neutralise the parallel DV01 of the rates desk with a 10Y par swap: the desk keeps
    # curve (slope / curvature) risk, which is what a real rates book typically runs.
    up = start_market.with_curve(start_market.curve.bumped_parallel(1e-4))
    dn = start_market.with_curve(start_market.curve.bumped_parallel(-1e-4))

    def dv01(trade_list: list[Trade]) -> float:
        return sum(t.quantity * (t.instrument.price(up) - t.instrument.price(dn)) / 2 for t in trade_list)

    rates_dv01 = dv01([t for t in trades if t.desk == "RATES"])
    hedge_mat = 10.0 + horizon
    # receiver value V(K) = K * annuity - float_leg  =>  par rate = float_leg / annuity
    v0 = InterestRateSwap(maturity=hedge_mat, fixed_rate=0.0, receive_fixed=True).price(start_market)
    v1 = InterestRateSwap(maturity=hedge_mat, fixed_rate=1.0, receive_fixed=True).price(start_market)
    par_rate = round(-v0 / (v1 - v0) / 0.0001) * 0.0001
    hedge = InterestRateSwap(maturity=hedge_mat, fixed_rate=par_rate, receive_fixed=True)
    unit_dv01 = (hedge.price(up) - hedge.price(dn)) / 2
    trades.append(Trade("RAT-H10Y", hedge, float(round(-rates_dv01 / unit_dv01, -5))))

    return Book(trades)
