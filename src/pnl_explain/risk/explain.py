"""Risk-based PnL explain (Taylor expansion of the book value).

For trade i between day d-1 and day d (sensitivities taken at d-1, quantity q_i):

    explained_i = q_i * [ theta
                          + delta * dS + 1/2 * gamma * dS^2                       (equity)
                          + sum_j vega_j * d(sigma_ATM,j)                         (vol, bucketed)
                          + sum_k DV01_k * dr_k + 1/2 * Gamma_r * (mean_k dr_k)^2 ] (rates, bp)

    unexplained_i = full-revaluation PnL_i - explained_i

Five explain "levels" are computed from the same sensitivities to show how each risk
factor reduces the unexplained PnL:

    L1_delta          theta + delta + parallel DV01
    L2_gamma          + equity gamma + rates convexity
    L3_parallel_vega  + parallel vega (1Y ATM move applied to total vega)
    L4_bucketed       bucketed vega + key-rate DV01 instead of the parallel versions
    L5_cross          + vanna * dS * dsigma + 1/2 volga * dsigma^2   (production explain)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import VOL_EXPIRIES
from ..market import MarketState
from .sensitivities import RiskCube

EXPLAIN_LEVELS = ("L1_delta", "L2_gamma", "L3_parallel_vega", "L4_bucketed", "L5_cross")
BUCKETED_COMPONENTS = ("theta", "delta", "gamma", "vega", "rates_delta", "rates_convexity")
FULL_COMPONENTS = (*BUCKETED_COMPONENTS, "vanna", "volga")


@dataclass
class MarketMoves:
    d_spot: dict[str, np.ndarray]  # (D,)   index points
    d_atm: dict[str, np.ndarray]  # (D, J) absolute vol
    d_rates_bp: np.ndarray  # (D, K)


@dataclass
class Explain:
    """Explained PnL in EUR, per component, shape (D, N) each (row 0 = 0)."""

    components: dict[str, np.ndarray]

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
        raise ValueError(f"unknown explain level {name!r}")

    @property
    def total(self) -> np.ndarray:
        """Production explain (RTPL): the most complete level."""
        return self.level("L5_cross")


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


def explain_pnl(cube: RiskCube, moves: MarketMoves, quantities: np.ndarray) -> Explain:
    """Risk-based explain with the *risk system* positions ``quantities`` (shape (N,))."""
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
    return Explain({k: v * q for k, v in comps.items()})
