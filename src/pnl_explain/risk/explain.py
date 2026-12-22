"""Risk-based PnL explain (Taylor expansion of the book value).

For trade i between day d-1 and day d (sensitivities taken at d-1, quantity q_i):

    explained_i = q_i * [ theta
                          + delta * dS + 1/2 * gamma * dS^2                       (equity)
                          + sum_j vega_j * d(sigma_ATM,j)                         (vol, bucketed)
                          + sum_k DV01_k * dr_k + 1/2 * Gamma_r * (mean_k dr_k)^2 ] (rates, bp)

    unexplained_i = full-revaluation PnL_i - explained_i

Six explain "levels" are computed from the same sensitivities to show how each risk
factor reduces the unexplained PnL:

    L1_delta          theta + delta + parallel DV01
    L2_gamma          + equity gamma + rates convexity
    L3_parallel_vega  + parallel vega (1Y ATM move applied to total vega)
    L4_bucketed       bucketed vega + key-rate DV01 instead of the parallel versions
    L5_cross          + vanna * dS * dsigma + 1/2 volga * dsigma^2, dsigma = 1Y ATM move for every option
    L6_strike         vega, vanna and volga with the vol move at EACH option's own expiry and strike

Why L6. The Black-Scholes value of an option depends on ONE vol, the one read at its own (expiry, strike). Write its
move between two days as (move of the reading point on yesterday's surface) + (move of the surface at today's point):

    sigma_d(T_d, K/S_d) - sigma_{d-1}(T_{d-1}, K/S_{d-1})
        = [sigma_{d-1}(T_d, K/S_d) - sigma_{d-1}(T_{d-1}, K/S_{d-1})]   already in delta, gamma and theta (bump-and-reprice)
        + [sigma_d(T_d, K/S_d) - sigma_{d-1}(T_d, K/S_d)]               = dsigma_i, used here

so vega_i * dsigma_i + vanna_i * dS * dsigma_i + 1/2 volga_i * dsigma_i^2 is the exact second-order expansion, whatever
the shape of the move: level, term structure, skew or smile. It needs no extra revaluation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import VOL_EXPIRIES
from ..market import MarketState
from ..portfolio import Book
from .sensitivities import RiskCube

EXPLAIN_LEVELS = ("L1_delta", "L2_gamma", "L3_parallel_vega", "L4_bucketed", "L5_cross", "L6_strike")
BUCKETED_COMPONENTS = ("theta", "delta", "gamma", "vega", "rates_delta", "rates_convexity")
FULL_COMPONENTS = (*BUCKETED_COMPONENTS, "vanna", "volga")
STRIKE_COMPONENTS = ("theta", "delta", "gamma", "rates_delta", "rates_convexity", "vega_strike", "vanna_strike", "volga_strike")


@dataclass
class MarketMoves:
    d_spot: dict[str, np.ndarray]  # (D,)   index points
    d_atm: dict[str, np.ndarray]  # (D, J) absolute vol
    d_rates_bp: np.ndarray  # (D, K)


@dataclass
class Explain:
    """Explained PnL in EUR, per component, shape (D, N) each (row 0 = 0)."""

    components: dict[str, np.ndarray]
    production: str = "L5_cross"  # level used by the risk system for the official explain

    def level(self, name: str) -> np.ndarray:
        c = self.components
        l1 = c["theta"] + c["delta"] + c["rates_parallel"]
        if name == "L1_delta":
            return l1
        l2 = l1 + c["gamma"] + c["rates_convexity"]
        if name == "L2_gamma":
            return l2
        if name == "L3_parallel_vega":
            return l2 + c["vega_parallel"]
        if name == "L4_bucketed":
            return sum(c[k] for k in BUCKETED_COMPONENTS)  # type: ignore[return-value]
        if name == "L5_cross":
            return sum(c[k] for k in FULL_COMPONENTS)  # type: ignore[return-value]
        if name == "L6_strike":
            return sum(c[k] for k in STRIKE_COMPONENTS)  # type: ignore[return-value]
        raise ValueError(f"unknown explain level {name!r}")

    @property
    def total(self) -> np.ndarray:
        """Production explain (RTPL)."""
        return self.level(self.production)

    @property
    def production_components(self) -> tuple[str, ...]:
        return STRIKE_COMPONENTS if self.production == "L6_strike" else FULL_COMPONENTS


def market_moves(states: list[MarketState]) -> MarketMoves:
    names = list(states[0].spots)
    spots = {n: np.array([s.spots[n] for s in states]) for n in names}
    atm = {n: np.array([s.surfaces[n].atm_vols() for s in states]) for n in names}
    rates = np.array([s.curve.zero_rates for s in states])

    def diff(a: np.ndarray) -> np.ndarray:
        out = np.zeros_like(a)
        out[1:] = a[1:] - a[:-1]
        return out

    return MarketMoves(
        d_spot={n: diff(v) for n, v in spots.items()},
        d_atm={n: diff(v) for n, v in atm.items()},
        d_rates_bp=diff(rates) * 1e4,
    )


def strike_vol_moves(book: Book, states: list[MarketState]) -> np.ndarray:
    """dsigma_i: move of the surface at each option's own point, read at today's expiry and moneyness, shape (D, N)."""
    out = np.zeros((len(states), len(book)))
    for i, trade in enumerate(book.trades):
        inst = trade.instrument
        if not hasattr(inst, "is_call"):
            continue
        for d in range(1, len(states)):
            t = inst.maturity - states[d].time
            if t <= 0:
                continue
            m = inst.strike / states[d].spots[inst.underlying]
            out[d, i] = (states[d].surfaces[inst.underlying].vol(t, m)
                         - states[d - 1].surfaces[inst.underlying].vol(t, m))
    return out


def explain_pnl(cube: RiskCube, moves: MarketMoves, quantities: np.ndarray, strike_vol: np.ndarray | None = None,
                production: str = "L5_cross") -> Explain:
    """Risk-based explain with the *risk system* positions ``quantities`` (shape (N,)).

    ``strike_vol`` (from :func:`strike_vol_moves`) enables the L6 level.
    """
    n_days, n_trades = cube.price.shape
    j_1y = list(VOL_EXPIRIES).index(1.0)
    q = np.asarray(quantities, dtype=float)[None, :]

    # sensitivities of the previous day, aligned on the PnL day
    def prev(a: np.ndarray) -> np.ndarray:
        out = np.zeros_like(a)
        out[1:] = a[:-1]
        return out

    delta, gamma, theta = prev(cube.delta), prev(cube.gamma), prev(cube.theta)
    vega, dv01, rgamma = prev(cube.vega), prev(cube.dv01), prev(cube.rate_gamma)
    vanna, volga = prev(cube.vanna), prev(cube.volga)

    d_s = np.zeros((n_days, n_trades))
    d_atm = np.zeros((n_days, n_trades, vega.shape[2]))
    for i, u in enumerate(cube.underlying):
        if u is not None:
            d_s[:, i] = moves.d_spot[u]
            d_atm[:, i, :] = moves.d_atm[u]
    dr = moves.d_rates_bp  # (D, K)
    dr_parallel = dr.mean(axis=1)  # (D,)

    theta[0] = 0.0  # no PnL on the first day
    comps = {
        "theta": theta,
        "delta": delta * d_s,
        "gamma": 0.5 * gamma * d_s**2,
        "vega": np.einsum("dnj,dnj->dn", vega, d_atm),
        "vega_parallel": vega.sum(axis=2) * d_atm[:, :, j_1y],
        "rates_delta": np.einsum("dnk,dk->dn", dv01, dr),
        "rates_parallel": dv01.sum(axis=2) * dr_parallel[:, None],
        "rates_convexity": 0.5 * rgamma * dr_parallel[:, None] ** 2,
        "vanna": vanna * d_s * d_atm[:, :, j_1y],
        "volga": 0.5 * volga * d_atm[:, :, j_1y] ** 2,
    }
    if strike_vol is not None:
        comps["vega_strike"] = vega.sum(axis=2) * strike_vol
        comps["vanna_strike"] = vanna * d_s * strike_vol
        comps["volga_strike"] = 0.5 * volga * strike_vol**2
    elif production == "L6_strike":
        raise ValueError("the L6_strike explain needs strike_vol")
    return Explain({k: v * q for k, v in comps.items()}, production)
