"""Implied-volatility surface stored as a grid of quotes.

Storing the surface as a grid (expiry x moneyness) rather than as a parametric formula is
deliberate: market-data incidents in real life hit *individual quotes*, and the anomaly
detectors must be able to see a single corrupted node.

Interpolation: linear in expiry, linear in log-moneyness ``ln(K/S)``, flat extrapolation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VolSurface:
    expiries: np.ndarray  # years, increasing
    moneyness: np.ndarray  # K/S, increasing
    vols: np.ndarray  # shape (n_expiries, n_moneyness)

    def __post_init__(self) -> None:
        expiries = np.asarray(self.expiries, dtype=float)
        moneyness = np.asarray(self.moneyness, dtype=float)
        vols = np.asarray(self.vols, dtype=float)
        if vols.shape != (expiries.size, moneyness.size):
            raise ValueError("vols must have shape (n_expiries, n_moneyness)")
        object.__setattr__(self, "expiries", expiries)
        object.__setattr__(self, "moneyness", moneyness)
        object.__setattr__(self, "vols", vols)
        object.__setattr__(self, "_log_m", np.log(moneyness))

    @property
    def atm_index(self) -> int:
        return int(np.argmin(np.abs(self.moneyness - 1.0)))

    def atm_vols(self) -> np.ndarray:
        return self.vols[:, self.atm_index].copy()

    def vol(self, expiry: float, moneyness: float) -> float:
        x = math.log(moneyness)
        exps = self.expiries
        log_m = self._log_m  # type: ignore[attr-defined]
        if expiry <= exps[0]:
            return float(np.interp(x, log_m, self.vols[0]))
        if expiry >= exps[-1]:
            return float(np.interp(x, log_m, self.vols[-1]))
        j = int(np.searchsorted(exps, expiry))
        w = (expiry - exps[j - 1]) / (exps[j] - exps[j - 1])
        lo = np.interp(x, log_m, self.vols[j - 1])
        hi = np.interp(x, log_m, self.vols[j])
        return float((1.0 - w) * lo + w * hi)

    # ----- bumps ---------------------------------------------------------------------
    def bumped_expiry(self, j: int, bump: float) -> VolSurface:
        """Shift every quote of expiry row ``j`` (bucketed vega)."""
        vols = self.vols.copy()
        vols[j, :] += bump
        return VolSurface(self.expiries, self.moneyness, vols)

    def bumped_parallel(self, bump: float) -> VolSurface:
        return VolSurface(self.expiries, self.moneyness, self.vols + bump)

    def with_node(self, j: int, k: int, value: float) -> VolSurface:
        vols = self.vols.copy()
        vols[j, k] = value
        return VolSurface(self.expiries, self.moneyness, vols)


def parametric_grid(
    expiries: np.ndarray,
    moneyness: np.ndarray,
    atm_term: np.ndarray,
    skew: float,
    smile: float,
    floor: float = 0.03,
) -> np.ndarray:
    """Build a grid from an ATM term structure plus a sticky-moneyness skew/smile.

    sigma(T, m) = atm(T) + skew * z + smile * z^2,   z = ln(m) / sqrt(T)
    The 1/sqrt(T) scaling makes short-dated skews steeper, as observed on equity indices.
    """
    expiries = np.asarray(expiries, dtype=float)
    z = np.log(np.asarray(moneyness, dtype=float))[None, :] / np.sqrt(expiries)[:, None]
    grid = np.asarray(atm_term, dtype=float)[:, None] + skew * z + smile * z**2
    return np.maximum(grid, floor)
