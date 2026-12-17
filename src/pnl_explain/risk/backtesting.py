"""Backtests of VaR and Expected Shortfall.

* Kupiec (1995) proportion-of-failures test: is the number of exceptions consistent with 1 - level?
* Christoffersen (1998) independence test: do exceptions cluster (an exception today makes one
  tomorrow more likely)? Conditional coverage = both tests together.
* Basel traffic light for 250 days at 99%: green 0-4 exceptions, yellow 5-9, red 10 or more, i.e.
  the zone where the binomial probability of observing at most that many exceptions with a correct
  model reaches 95% (yellow) and 99.99% (red).
* FRTB desk-level backtest (MAR32): a desk stays on the internal model with at most 12 exceptions at
  99% and at most 30 at 97.5% over 250 days.
* Acerbi and Szekely (2014) Z2 test of Expected Shortfall: Z2 = 1 + sum_t X_t I_t / (T alpha ES_t),
  with X_t the PnL, I_t = 1{X_t < -VaR_t}; about 0 for a correct model, negative when the tail losses
  are more frequent or larger than the ES says. The authors' indicative thresholds: -0.70 (5%) and
  -1.8 (0.01%).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import stats


def _xlogy(x: float, y: float) -> float:
    return 0.0 if x == 0 else x * math.log(y)


def kupiec(n_exceptions: int, n: int, p: float) -> tuple[float, float]:
    """Likelihood-ratio statistic and p-value (chi-square, 1 degree of freedom)."""
    x = n_exceptions
    pi = x / n
    ll0 = _xlogy(n - x, 1 - p) + _xlogy(x, p)
    ll1 = _xlogy(n - x, 1 - pi) + _xlogy(x, pi)
    lr = -2.0 * (ll0 - ll1)
    return lr, float(stats.chi2.sf(lr, 1))


def christoffersen(hits: np.ndarray) -> tuple[float, float]:
    """Independence of exceptions: LR statistic and p-value (chi-square, 1 degree of freedom)."""
    h = np.asarray(hits, dtype=int)
    a, b = h[:-1], h[1:]
    n00, n01 = int(np.sum((a == 0) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    n10, n11 = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 1) & (b == 1)))
    if n01 + n11 == 0:
        return 0.0, 1.0
    p01 = n01 / (n00 + n01) if n00 + n01 else 0.0
    p11 = n11 / (n10 + n11) if n10 + n11 else 0.0
    p = (n01 + n11) / (n00 + n01 + n10 + n11)
    ll0 = _xlogy(n00 + n10, 1 - p) + _xlogy(n01 + n11, p)
    ll1 = _xlogy(n00, 1 - p01) + _xlogy(n01, p01) + _xlogy(n10, 1 - p11) + _xlogy(n11, p11)
    lr = -2.0 * (ll0 - ll1)
    return lr, float(stats.chi2.sf(lr, 1))


def traffic_light(n_exceptions: int, n: int = 250, p: float = 0.01) -> str:
    cdf = stats.binom.cdf(n_exceptions, n, p)
    if cdf < 0.95:
        return "green"
    return "yellow" if cdf < 0.9999 else "red"


def acerbi_szekely_z2(pnl: np.ndarray, var: np.ndarray, es: np.ndarray, alpha: float = 0.025) -> float:
    pnl, var, es = (np.asarray(a, dtype=float) for a in (pnl, var, es))
    hit = pnl < -var
    return float(1.0 + np.sum(pnl[hit] / es[hit]) / (len(pnl) * alpha))


def backtest(pnl: np.ndarray, var99: np.ndarray, var975: np.ndarray, es975: np.ndarray) -> dict:
    """All the backtests of one VaR / ES series against the realised PnL (same length, aligned)."""
    pnl = np.asarray(pnl, dtype=float)
    hit99, hit975 = pnl < -np.asarray(var99), pnl < -np.asarray(var975)
    n, x99, x975 = len(pnl), int(hit99.sum()), int(hit975.sum())
    lr_pof, p_pof = kupiec(x99, n, 0.01)
    lr_ind, p_ind = christoffersen(hit99)
    lr_cc = lr_pof + lr_ind
    return {
        "days": n,
        "exceptions_99": x99,
        "exceptions_975": x975,
        "expected_99": 0.01 * n,
        "kupiec_lr": lr_pof,
        "kupiec_p": p_pof,
        "christoffersen_lr": lr_ind,
        "christoffersen_p": p_ind,
        "conditional_coverage_p": float(stats.chi2.sf(lr_cc, 2)),
        "traffic_light": traffic_light(x99, n),
        "frtb_desk_pass": bool(x99 <= 12 * n / 250 and x975 <= 30 * n / 250),
        "es_z2": acerbi_szekely_z2(pnl, var975, es975),
    }
