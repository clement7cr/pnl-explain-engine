"""Black-Scholes-Merton formulas with a continuous dividend yield.

Scalar implementation on top of ``math`` (not ``scipy.stats``): the risk engine calls the
pricer hundreds of thousands of times and ``math.erf`` is ~100x faster than ``norm.cdf``.
The analytical Greeks are only used by the unit tests to validate bump-and-reprice.
"""

from __future__ import annotations

import math

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / _SQRT2))


def norm_pdf(x: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * x * x)


def _d1_d2(s: float, k: float, t: float, r: float, q: float, vol: float) -> tuple[float, float]:
    sig_sqrt_t = vol * math.sqrt(t)
    d1 = (math.log(s / k) + (r - q + 0.5 * vol * vol) * t) / sig_sqrt_t
    return d1, d1 - sig_sqrt_t


def bs_price(s: float, k: float, t: float, r: float, q: float, vol: float, is_call: bool) -> float:
    if t <= 0.0:
        return max(s - k, 0.0) if is_call else max(k - s, 0.0)
    d1, d2 = _d1_d2(s, k, t, r, q, vol)
    df_r, df_q = math.exp(-r * t), math.exp(-q * t)
    if is_call:
        return s * df_q * norm_cdf(d1) - k * df_r * norm_cdf(d2)
    return k * df_r * norm_cdf(-d2) - s * df_q * norm_cdf(-d1)


def bs_delta(s: float, k: float, t: float, r: float, q: float, vol: float, is_call: bool) -> float:
    d1, _ = _d1_d2(s, k, t, r, q, vol)
    df_q = math.exp(-q * t)
    return df_q * norm_cdf(d1) if is_call else -df_q * norm_cdf(-d1)


def bs_gamma(s: float, k: float, t: float, r: float, q: float, vol: float) -> float:
    d1, _ = _d1_d2(s, k, t, r, q, vol)
    return math.exp(-q * t) * norm_pdf(d1) / (s * vol * math.sqrt(t))


def bs_vega(s: float, k: float, t: float, r: float, q: float, vol: float) -> float:
    """dPrice / dvol for an absolute vol move of 1.0 (i.e. 100 vol points)."""
    d1, _ = _d1_d2(s, k, t, r, q, vol)
    return s * math.exp(-q * t) * norm_pdf(d1) * math.sqrt(t)
