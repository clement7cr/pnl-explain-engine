"""Value-at-Risk and Expected Shortfall of the book by historical simulation.

The VaR of day ``d`` is computed after the close of ``d`` for the PnL of day ``d + 1``, with the
positions of ``d`` frozen (the hypothetical PnL that regulators backtest against). Each of the last
``W`` daily market moves ``s`` (``d - W + 1 <= s <= d``) is applied to the market of day ``d``:

* equity spot:    S_d * S_s / S_{s-1}                       (relative move)
* ATM vol:        sigma_d,j + (sigma_s,j - sigma_{s-1},j)   per expiry j, whole expiry row shifted
* zero rate:      r_d,k + (r_s,k - r_{s-1},k)               per curve pillar k

and the valuation date moves one business day, so carry and cash flows are in the scenario PnL as
they are in the realised PnL. Three models:

* ``hs_full``    historical simulation, full revaluation of every trade in every scenario;
* ``hs_taylor``  the same scenarios through the risk system's Taylor expansion (the formula of the
                 RTPL, i.e. what the FRTB P&L attribution test checks);
* ``fhs_full``   filtered historical simulation (Hull and White, 1998): every factor's move is
                 rescaled by its EWMA volatility today over its EWMA volatility on the day of the
                 move (lambda = 0.94), so a calm year does not hide a volatile today, and the reverse.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from ..config import ONE_DAY, VOL_EXPIRIES
from ..market import MarketState, VolSurface, ZeroCurve
from ..portfolio import Book
from .sensitivities import RiskCube, price_matrix

MODELS = ("hs_full", "hs_taylor", "fhs_full")
LAMBDA = 0.94
VOL_FLOOR = 0.01  # shifted implied vols are floored at 1 vol point


@dataclass
class FactorMoves:
    """Daily moves of every risk factor, row d = move from d-1 to d (row 0 is zero)."""

    names: list[str]  # equity names, in the order of the spot and vol blocks
    spot_ret: np.ndarray  # (D, E) relative spot moves
    d_atm: np.ndarray  # (D, E, J) absolute ATM vol moves per expiry
    d_rate: np.ndarray  # (D, K) absolute zero-rate moves (decimal)

    def stacked(self) -> np.ndarray:
        """All factors side by side, (D, E + E*J + K): the unit the EWMA filter works on."""
        d = self.spot_ret.shape[0]
        return np.hstack([self.spot_ret, self.d_atm.reshape(d, -1), self.d_rate])

    def from_stacked(self, x: np.ndarray) -> FactorMoves:
        e, j = self.d_atm.shape[1], self.d_atm.shape[2]
        return FactorMoves(self.names, x[:, :e], x[:, e:e + e * j].reshape(-1, e, j), x[:, e + e * j:])


def factor_moves(states: list[MarketState]) -> FactorMoves:
    names = list(states[0].spots)
    spots = np.array([[s.spots[n] for n in names] for s in states])
    atm = np.array([[s.surfaces[n].atm_vols() for n in names] for s in states])
    rates = np.array([s.curve.zero_rates for s in states])
    ret = np.zeros_like(spots)
    ret[1:] = spots[1:] / spots[:-1] - 1.0
    d_atm = np.zeros_like(atm)
    d_atm[1:] = atm[1:] - atm[:-1]
    d_rate = np.zeros_like(rates)
    d_rate[1:] = rates[1:] - rates[:-1]
    return FactorMoves(names, ret, d_atm, d_rate)


def ewma_vol(x: np.ndarray, lam: float = LAMBDA, init: int = 20) -> np.ndarray:
    """Predictive EWMA volatility per column: row t uses moves up to t-1 (rows 1.. are moves).

    sigma_t^2 = lam * sigma_{t-1}^2 + (1 - lam) * x_{t-1}^2, started at the mean square of the
    first ``init`` moves. Row D (one past the last move) is the forecast for the next day.
    """
    n, f = x.shape
    out = np.empty((n + 1, f))
    var = np.mean(x[1:1 + init] ** 2, axis=0)
    out[0] = out[1] = np.sqrt(var)
    for t in range(2, n + 1):
        var = lam * var + (1.0 - lam) * x[t - 1] ** 2
        out[t] = np.sqrt(var)
    return out


def filtered_moves(moves: FactorMoves, d: int, idx: np.ndarray, sigma: np.ndarray) -> FactorMoves:
    """Moves of days ``idx`` rescaled to the volatility forecast for day d + 1."""
    x = moves.stacked()[idx]
    s_move = sigma[idx]
    floor = 0.1 * np.median(sigma[idx], axis=0)
    scale = sigma[d + 1] / np.maximum(s_move, np.maximum(floor, 1e-12))
    return moves.from_stacked(x * scale)


def scenario_state(base: MarketState, names: list[str], ret: np.ndarray, d_atm: np.ndarray,
                   d_rate: np.ndarray, carry: bool = True) -> MarketState:
    spots = {n: base.spots[n] * (1.0 + ret[e]) for e, n in enumerate(names)}
    surfaces = {}
    for e, n in enumerate(names):
        s = base.surfaces[n]
        surfaces[n] = VolSurface(s.expiries, s.moneyness, np.maximum(s.vols + d_atm[e][:, None], VOL_FLOOR))
    curve = ZeroCurve(base.curve.pillars, base.curve.zero_rates + d_rate)
    return replace(base, time=base.time + (ONE_DAY if carry else 0.0), spots=spots, surfaces=surfaces, curve=curve)


def full_reval_pnl(book: Book, q: np.ndarray, base: MarketState, base_price: np.ndarray,
                   moves: FactorMoves, idx: np.ndarray | None = None, carry: bool = True) -> np.ndarray:
    """Per-trade scenario PnL, shape (S, N), by full revaluation. carry=False: instantaneous shocks
    (no time decay, no cash flow), as for the regulatory 10-day ES."""
    rows = range(len(moves.spot_ret)) if idx is None else idx
    states = [scenario_state(base, moves.names, moves.spot_ret[s], moves.d_atm[s], moves.d_rate[s], carry)
              for s in rows]
    cash = np.array([t.instrument.cashflow(base.time, base.time + ONE_DAY) if carry else 0.0 for t in book.trades])
    return (price_matrix(book, states) - base_price[None, :] + cash[None, :]) * q[None, :]


def taylor_pnl(cube: RiskCube, d: int, q: np.ndarray, spots: dict[str, float], moves: FactorMoves,
               idx: np.ndarray | None = None) -> np.ndarray:
    """Per-trade scenario PnL, shape (S, N), with the sensitivities of day d (the RTPL formula)."""
    rows = np.arange(len(moves.spot_ret)) if idx is None else idx
    j1y = list(VOL_EXPIRIES).index(1.0)
    n_s, n_t = len(rows), len(cube.trade_ids)
    d_s = np.zeros((n_s, n_t))
    d_atm = np.zeros((n_s, n_t, cube.vega.shape[2]))
    for i, u in enumerate(cube.underlying):
        if u is not None:
            e = moves.names.index(u)
            d_s[:, i] = spots[u] * moves.spot_ret[rows, e]
            d_atm[:, i, :] = moves.d_atm[rows, e, :]
    dr_bp = moves.d_rate[rows] * 1e4
    drp = dr_bp.mean(axis=1)[:, None]
    pnl = (cube.theta[d][None, :]
           + cube.delta[d] * d_s + 0.5 * cube.gamma[d] * d_s**2
           + np.einsum("snj,nj->sn", d_atm, cube.vega[d])
           + dr_bp @ cube.dv01[d].T + 0.5 * cube.rate_gamma[d][None, :] * drp**2
           + cube.vanna[d] * d_s * d_atm[:, :, j1y] + 0.5 * cube.volga[d] * d_atm[:, :, j1y] ** 2)
    return pnl * q[None, :]


def var_es(pnl: np.ndarray, level: float) -> tuple[float, float]:
    """VaR and ES at ``level`` (e.g. 0.99) of scenario PnLs, both as positive losses.

    VaR: minus the (1 - level) empirical quantile (linear interpolation). ES: minus the mean of the
    worst n(1 - level) scenarios, the fractional one weighted (Acerbi and Tasche, 2002).
    """
    x = np.sort(np.asarray(pnl, dtype=float))
    a = (1.0 - level) * len(x)
    k = int(np.floor(a))
    tail = x[:k].sum() + (a - k) * (x[k] if k < len(x) else 0.0)
    return float(-np.quantile(x, 1.0 - level)), float(-tail / a)


def var_series(book: Book, cube: RiskCube, states: list[MarketState], desks: list[str],
               window: int = 250, models: tuple[str, ...] = MODELS, lam: float = LAMBDA) -> pd.DataFrame:
    """VaR 99%, VaR 97.5% and ES 97.5% of every desk and of the whole book, for every day d with a full
    lookback (d >= window), for the PnL of day d + 1. One row per (day, desk, model)."""
    moves = factor_moves(states)
    sigma = ewma_vol(moves.stacked(), lam)
    q = np.array([t.quantity for t in book.trades])
    trade_desk = np.array([t.desk for t in book.trades])
    groups = {**{dk: trade_desk == dk for dk in desks}, "BOOK": np.ones(len(q), bool)}
    rows = []
    for d in range(window, len(states) - 1):
        idx = np.arange(d - window + 1, d + 1)
        per_model = {}
        if "hs_full" in models:
            per_model["hs_full"] = full_reval_pnl(book, q, states[d], cube.price[d], moves, idx)
        if "hs_taylor" in models:
            per_model["hs_taylor"] = taylor_pnl(cube, d, q, states[d].spots, moves, idx)
        if "fhs_full" in models:
            fm = filtered_moves(moves, d, idx, sigma)
            per_model["fhs_full"] = full_reval_pnl(book, q, states[d], cube.price[d], fm)
        for model, pnl in per_model.items():
            for g, mask in groups.items():
                p = pnl[:, mask].sum(axis=1)
                v99, _ = var_es(p, 0.99)
                v975, es975 = var_es(p, 0.975)
                rows.append({"day": d, "desk": g, "model": model, "var99": v99, "var975": v975, "es975": es975})
    return pd.DataFrame(rows)
