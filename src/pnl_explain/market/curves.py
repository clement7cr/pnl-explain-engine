"""Zero-coupon discount curve.

The curve is stored as continuously-compounded zero rates on fixed pillars, expressed in
*time-to-maturity* (years from the valuation date). Rates are linearly interpolated between
pillars and flat-extrapolated outside. Because the pillars are relative to the valuation date,
"freezing the market" while time passes automatically produces the roll-down effect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ZeroCurve:
    pillars: np.ndarray  # years, strictly increasing
    zero_rates: np.ndarray  # continuously compounded

    def __post_init__(self) -> None:
        pillars = np.asarray(self.pillars, dtype=float)
        rates = np.asarray(self.zero_rates, dtype=float)
        if pillars.shape != rates.shape:
            raise ValueError("pillars and zero_rates must have the same shape")
        if np.any(np.diff(pillars) <= 0):
            raise ValueError("pillars must be strictly increasing")
        object.__setattr__(self, "pillars", pillars)
        object.__setattr__(self, "zero_rates", rates)

    def zero_rate(self, t: np.ndarray | float) -> np.ndarray | float:
        return np.interp(t, self.pillars, self.zero_rates)

    def discount(self, t: np.ndarray | float) -> np.ndarray | float:
        t_arr = np.asarray(t, dtype=float)
        df = np.exp(-np.interp(t_arr, self.pillars, self.zero_rates) * t_arr)
        return df if df.ndim else float(df)

    # ----- bumps used by the risk engine -------------------------------------------------
    def bumped_pillar(self, index: int, bump: float) -> ZeroCurve:
        rates = self.zero_rates.copy()
        rates[index] += bump
        return ZeroCurve(self.pillars, rates)

    def bumped_parallel(self, bump: float) -> ZeroCurve:
        return ZeroCurve(self.pillars, self.zero_rates + bump)


def nelson_siegel(t: np.ndarray, beta0: float, beta1: float, beta2: float, tau: float) -> np.ndarray:
    """Nelson-Siegel zero rate: level (beta0), slope (beta1) and curvature (beta2)."""
    t = np.asarray(t, dtype=float)
    x = t / tau
    loading = (1.0 - np.exp(-x)) / x
    return beta0 + beta1 * loading + beta2 * (loading - np.exp(-x))
