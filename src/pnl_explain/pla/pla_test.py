"""FRTB P&L attribution (PLA) test, BCBS MAR32.

Per trading desk, on the last 250 trading days of hypothetical PnL (HPL, front office) and
risk-theoretical PnL (RTPL, risk model):

* Spearman rank correlation  r_s = corr(rank(HPL), rank(RTPL))
* Kolmogorov-Smirnov statistic KS = sup_x |F_HPL(x) - F_RTPL(x)|

Zones:  green  if r_s > 0.80 and KS < 0.09
        red    if r_s < 0.70 or  KS > 0.12
        amber  otherwise
A desk in the red zone loses the internal-model approach and falls back to the standardised
approach; amber triggers a capital surcharge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import ks_2samp, spearmanr

SPEARMAN_GREEN, SPEARMAN_RED = 0.80, 0.70
KS_GREEN, KS_RED = 0.09, 0.12


@dataclass(frozen=True)
class PLAResult:
    spearman: float
    ks: float
    zone: str
    n_obs: int


def pla_zone(spearman: float, ks: float) -> str:
    if spearman < SPEARMAN_RED or ks > KS_RED:
        return "red"
    if spearman > SPEARMAN_GREEN and ks < KS_GREEN:
        return "green"
    return "amber"


def pla_test(hpl: np.ndarray, rtpl: np.ndarray) -> PLAResult:
    hpl, rtpl = np.asarray(hpl, dtype=float), np.asarray(rtpl, dtype=float)
    if hpl.shape != rtpl.shape:
        raise ValueError("HPL and RTPL must have the same length")
    rs = float(spearmanr(hpl, rtpl).statistic)
    ks = float(ks_2samp(hpl, rtpl).statistic)
    return PLAResult(spearman=rs, ks=ks, zone=pla_zone(rs, ks), n_obs=int(hpl.size))
