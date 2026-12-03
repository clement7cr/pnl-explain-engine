"""Simulation of daily market data for an equity + rates trading book.

Stylised facts reproduced on purpose, because each one stresses the PnL explain:

* equity returns: GARCH(1,1) volatility clustering + multivariate Student-t shocks
  (fat tails and joint crashes -> large higher-order Taylor terms on stress days);
* implied vol: mean-reverting ATM level with a leverage effect (spot down -> vol up),
  a moving term-structure slope and a moving skew (moves that a parallel vega cannot explain);
* rates: Nelson-Siegel level / slope / curvature factors (non-parallel curve moves);
* a few genuine market-stress days. They are *not* incidents: a good detector must not
  flag them just because the market moved a lot.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import (
    CURVE_PILLARS,
    ONE_DAY,
    VOL_EXPIRIES,
    VOL_MONEYNESS,
    SimulationConfig,
)
from ..market import MarketState, VolSurface, ZeroCurve, nelson_siegel, parametric_grid


@dataclass
class SimulatedMarket:
    states: list[MarketState]
    dates: pd.DatetimeIndex
    market_event_days: list[int]
    factors: pd.DataFrame  # one row per day: spots, ATM 1Y vols, skews, NS factors


def _atm_term(level: float, slope: float, expiries: np.ndarray) -> np.ndarray:
    """ATM term structure: 1Y level plus a log-maturity slope."""
    return np.maximum(level + slope * np.log(expiries), 0.05)


def _pick_event_days(rng: np.random.Generator, n_days: int, n_events: int) -> list[int]:
    if n_events == 0:
        return []
    candidates = np.arange(60, n_days - 10)
    days: list[int] = []
    while len(days) < n_events:
        d = int(rng.choice(candidates))
        if all(abs(d - other) > 40 for other in days):
            days.append(d)
    return sorted(days)


def simulate_market(cfg: SimulationConfig, rng: np.random.Generator) -> SimulatedMarket:
    names = [e.name for e in cfg.equities]
    n_eq = len(names)
    n_days = cfg.n_days
    expiries = np.array(VOL_EXPIRIES)
    moneyness = np.array(VOL_MONEYNESS)
    pillars = np.array(CURVE_PILLARS)

    corr = np.full((n_eq, n_eq), cfg.equity_correlation)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)
    t_scale = np.sqrt((cfg.student_dof - 2.0) / cfg.student_dof)  # unit-variance Student-t

    long_run_var = np.array([(e.long_run_vol**2) * ONE_DAY for e in cfg.equities])
    omega = (1.0 - cfg.garch_alpha - cfg.garch_beta) * long_run_var
    event_days = _pick_event_days(rng, n_days, cfg.n_market_events)

    # state variables
    spots = np.array([e.spot for e in cfg.equities])
    h = long_run_var.copy()
    last_ret = np.zeros(n_eq)
    atm_level = np.array([e.atm_vol_1y for e in cfg.equities])
    atm_mean = atm_level.copy()
    ts_slope = np.full(n_eq, 0.008)
    ts_mean = ts_slope.copy()
    skew = np.array([e.skew for e in cfg.equities])
    skew_mean = skew.copy()
    ns = np.array(cfg.ns_initial, dtype=float)
    ns_mean = ns.copy()

    dates = pd.bdate_range(cfg.start_date, periods=n_days)
    states: list[MarketState] = []
    rows: list[dict[str, float]] = []

    for day in range(n_days):
        if day > 0:
            # --- equities: GARCH(1,1) + multivariate Student-t ---------------------------
            h = omega + cfg.garch_alpha * last_ret**2 + cfg.garch_beta * h
            z = chol @ rng.standard_normal(n_eq)
            w = rng.chisquare(cfg.student_dof) / cfg.student_dof
            eps = t_scale * z / np.sqrt(w)
            ret = np.sqrt(h) * eps
            vol_jump = np.zeros(n_eq)
            rate_jump = 0.0
            if day in event_days:
                base = rng.uniform(*cfg.market_event_equity_return)
                ret = base + 0.005 * rng.standard_normal(n_eq)
                vol_jump = np.full(n_eq, rng.uniform(*cfg.market_event_vol_jump))
                rate_jump = rng.uniform(*cfg.market_event_rate_move)
            spots = spots * np.exp(ret)
            last_ret = ret

            # --- implied vol: level, term-structure slope, skew -------------------------
            atm_level = (
                atm_level
                + cfg.vol_mean_reversion * (atm_mean - atm_level) * ONE_DAY
                + cfg.vol_spot_beta * ret
                + cfg.vol_noise * rng.standard_normal(n_eq)
                + vol_jump
            )
            atm_level = np.maximum(atm_level, 0.08)
            ts_slope = (
                ts_slope
                + cfg.vol_mean_reversion * (ts_mean - ts_slope) * ONE_DAY
                + 0.25 * ret
                - 0.25 * vol_jump
                + cfg.term_tilt_noise * rng.standard_normal(n_eq)
            )
            skew = (
                skew
                + cfg.vol_mean_reversion * (skew_mean - skew) * ONE_DAY
                + 0.3 * ret
                + cfg.skew_noise * rng.standard_normal(n_eq)
            )

            # --- rates: Nelson-Siegel factors ---------------------------------------------
            ns = (
                ns
                + cfg.ns_mean_reversion * (ns_mean - ns) * ONE_DAY
                + np.array(cfg.ns_daily_vol) * rng.standard_normal(3)
            )
            ns[0] += rate_jump

        zero = nelson_siegel(pillars, ns[0], ns[1], ns[2], cfg.ns_tau)
        surfaces = {}
        for i, eq in enumerate(cfg.equities):
            grid = parametric_grid(
                expiries, moneyness, _atm_term(atm_level[i], ts_slope[i], expiries), skew[i], eq.smile
            )
            surfaces[eq.name] = VolSurface(expiries, moneyness, grid)

        states.append(
            MarketState(
                day=day,
                time=day * ONE_DAY,
                spots={n: float(s) for n, s in zip(names, spots, strict=False)},
                dividend_yields={e.name: e.dividend_yield for e in cfg.equities},
                curve=ZeroCurve(pillars, zero),
                surfaces=surfaces,
            )
        )
        row: dict[str, float] = {}
        for i, n in enumerate(names):
            row[f"spot_{n}"] = float(spots[i])
            row[f"atm1y_{n}"] = float(surfaces[n].atm_vols()[list(expiries).index(1.0)])
            row[f"skew_{n}"] = float(skew[i])
        row.update({"ns_level": ns[0], "ns_slope": ns[1], "ns_curvature": ns[2]})
        rows.append(row)

    factors = pd.DataFrame(rows, index=dates)
    return SimulatedMarket(states=states, dates=dates, market_event_days=event_days, factors=factors)
