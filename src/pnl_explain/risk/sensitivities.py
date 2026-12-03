"""Bump-and-reprice risk engine.

For every day ``d`` and every trade ``i`` (per unit of quantity) we compute, on the *risk*
market data of day ``d``:

* ``price``         V
* ``delta``         dV/dS              central difference, bump h = 1% of spot
* ``gamma``         d2V/dS2            (V(S+h) - 2V + V(S-h)) / h^2
* ``vega[j]``       dV/dsigma_j        bucketed by expiry row j of the vol grid, bump 1 vol pt
* ``vanna``         d2V/dS dsigma      cross term, parallel vol bump (4-point stencil)
* ``volga``         d2V/dsigma2        parallel vol bump
* ``dv01[k]``       dV/dr_k per 1bp    key-rate, central difference, bump 1bp
* ``rate_gamma``    d2V/dr^2 per bp^2  parallel, bump 10bp
* ``theta``         V(t + 1 day) - V(t) + cash paid over the day, market frozen

These sensitivities, multiplied by the next day's market moves, give the risk-based PnL
explain (see :mod:`pnl_explain.risk.explain`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import CURVE_PILLARS, ONE_DAY, VOL_EXPIRIES
from ..market import MarketState
from ..portfolio import Book

SPOT_BUMP_REL = 0.01
VOL_BUMP = 0.01
RATE_BUMP = 1e-4
RATE_GAMMA_BUMP = 10e-4


@dataclass
class RiskCube:
    """All per-unit sensitivities, indexed [day, trade, (bucket)]."""

    trade_ids: list[str]
    underlying: list[str | None]  # equity underlying of each trade (None for rates trades)
    price: np.ndarray  # (D, N)
    delta: np.ndarray  # (D, N)       per index point
    gamma: np.ndarray  # (D, N)       per index point^2
    vega: np.ndarray  # (D, N, J)    per 1.00 of vol (multiply by a move like 0.005)
    vanna: np.ndarray  # (D, N)       per index point x 1.00 of vol
    volga: np.ndarray  # (D, N)       per (1.00 of vol)^2
    dv01: np.ndarray  # (D, N, K)    per 1bp
    rate_gamma: np.ndarray  # (D, N)       per bp^2 (parallel)
    theta: np.ndarray  # (D, N)       one business day, cash included


def price_matrix(book: Book, states: list[MarketState]) -> np.ndarray:
    """Unit prices of every trade on every day of a market path, shape (D, N)."""
    out = np.empty((len(states), len(book)))
    for d, mkt in enumerate(states):
        for i, trade in enumerate(book.trades):
            out[d, i] = trade.instrument.price(mkt)
    return out


def cash_matrix(book: Book, states: list[MarketState]) -> np.ndarray:
    """Cash received per unit between day d-1 and d (row 0 is zero), shape (D, N)."""
    out = np.zeros((len(states), len(book)))
    for d in range(1, len(states)):
        t0, t1 = states[d - 1].time, states[d].time
        for i, trade in enumerate(book.trades):
            out[d, i] = trade.instrument.cashflow(t0, t1)
    return out


def compute_risk(book: Book, states: list[MarketState]) -> RiskCube:
    n_days, n_trades = len(states), len(book)
    n_exp, n_pil = len(VOL_EXPIRIES), len(CURVE_PILLARS)
    trades = book.trades
    und = [t.instrument.equity_underlyings[0] if t.instrument.equity_underlyings else None for t in trades]
    has_vol = [hasattr(t.instrument, "is_call") for t in trades]

    cube = RiskCube(
        trade_ids=book.trade_ids,
        underlying=und,
        price=np.zeros((n_days, n_trades)),
        delta=np.zeros((n_days, n_trades)),
        gamma=np.zeros((n_days, n_trades)),
        vega=np.zeros((n_days, n_trades, n_exp)),
        vanna=np.zeros((n_days, n_trades)),
        volga=np.zeros((n_days, n_trades)),
        dv01=np.zeros((n_days, n_trades, n_pil)),
        rate_gamma=np.zeros((n_days, n_trades)),
        theta=np.zeros((n_days, n_trades)),
    )

    for d, mkt in enumerate(states):
        # Build every bumped market once per day and reuse it for all trades.
        spot_mkts = {}
        vol_mkts = {}
        cross_mkts = {}
        for name, s in mkt.spots.items():
            h = SPOT_BUMP_REL * s
            spot_mkts[name] = (mkt.with_spot(name, s + h), mkt.with_spot(name, s - h), h)
            surf = mkt.surfaces[name]
            vol_mkts[name] = [
                (
                    mkt.with_surface(name, surf.bumped_expiry(j, VOL_BUMP)),
                    mkt.with_surface(name, surf.bumped_expiry(j, -VOL_BUMP)),
                )
                for j in range(n_exp)
            ]
            s_up, s_dn = mkt.with_spot(name, s + h), mkt.with_spot(name, s - h)
            v_up, v_dn = surf.bumped_parallel(VOL_BUMP), surf.bumped_parallel(-VOL_BUMP)
            cross_mkts[name] = {
                "uu": s_up.with_surface(name, v_up),
                "ud": s_up.with_surface(name, v_dn),
                "du": s_dn.with_surface(name, v_up),
                "dd": s_dn.with_surface(name, v_dn),
                "vu": mkt.with_surface(name, v_up),
                "vd": mkt.with_surface(name, v_dn),
            }
        rate_mkts = [
            (
                mkt.with_curve(mkt.curve.bumped_pillar(k, RATE_BUMP)),
                mkt.with_curve(mkt.curve.bumped_pillar(k, -RATE_BUMP)),
            )
            for k in range(n_pil)
        ]
        par_up = mkt.with_curve(mkt.curve.bumped_parallel(RATE_GAMMA_BUMP))
        par_dn = mkt.with_curve(mkt.curve.bumped_parallel(-RATE_GAMMA_BUMP))
        tomorrow = mkt.with_time(mkt.time + ONE_DAY)

        for i, trade in enumerate(trades):
            inst = trade.instrument
            v0 = inst.price(mkt)
            cube.price[d, i] = v0
            cube.theta[d, i] = inst.price(tomorrow) - v0 + inst.cashflow(mkt.time, mkt.time + ONE_DAY)

            u = und[i]
            if u is not None:
                up, dn, h = spot_mkts[u]
                vu, vd = inst.price(up), inst.price(dn)
                cube.delta[d, i] = (vu - vd) / (2 * h)
                cube.gamma[d, i] = (vu - 2 * v0 + vd) / (h * h)
                if has_vol[i]:
                    for j, (m_up, m_dn) in enumerate(vol_mkts[u]):
                        cube.vega[d, i, j] = (inst.price(m_up) - inst.price(m_dn)) / (2 * VOL_BUMP)
                    cm = cross_mkts[u]
                    p = {key: inst.price(m) for key, m in cm.items()}
                    cube.vanna[d, i] = (p["uu"] - p["ud"] - p["du"] + p["dd"]) / (4 * h * VOL_BUMP)
                    cube.volga[d, i] = (p["vu"] - 2 * v0 + p["vd"]) / (VOL_BUMP * VOL_BUMP)

            for k, (m_up, m_dn) in enumerate(rate_mkts):
                cube.dv01[d, i, k] = (inst.price(m_up) - inst.price(m_dn)) / 2.0
            n_bp = RATE_GAMMA_BUMP / 1e-4
            cube.rate_gamma[d, i] = (inst.price(par_up) - 2 * v0 + inst.price(par_dn)) / (n_bp * n_bp)

    return cube
