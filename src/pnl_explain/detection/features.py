"""Daily feature matrix for the anomaly detectors.

Two blocks of features, both available at the end of day d (no look-ahead):

* PnL block (per desk): signed unexplained PnL and full-reval PnL;
* market block (risk feed): equity returns and their powers, ATM vol / skew moves, a
  spot-vol cross term, and rates level / slope / curvature moves.

The market block is built from the *Taylor remainder*: what the explain leaves out is
driven by dS^3 (third order), dS * dsigma (vanna), skew moves and curve-shape moves. A
detector that conditions on these features can tell "big unexplained because the market
moved a lot" (normal) from "big unexplained for no market reason" (operational issue).
"""

from __future__ import annotations

import pandas as pd

from ..config import CURVE_PILLARS, VOL_EXPIRIES, VOL_MONEYNESS
from ..market import MarketState


def market_features(states: list[MarketState]) -> pd.DataFrame:
    j1 = list(VOL_EXPIRIES).index(1.0)
    k90, k110 = list(VOL_MONEYNESS).index(0.9), list(VOL_MONEYNESS).index(1.1)
    pil = list(CURVE_PILLARS)
    i2, i5, i30 = pil.index(2.0), pil.index(5.0), pil.index(30.0)
    rows = []
    for d in range(len(states)):
        if d == 0:
            rows.append(None)
            continue
        cur, prev = states[d], states[d - 1]
        row: dict[str, float] = {}
        for n in cur.spots:
            ret = cur.spots[n] / prev.spots[n] - 1.0
            k_atm = cur.surfaces[n].atm_index
            d_atm = cur.surfaces[n].vols[j1, k_atm] - prev.surfaces[n].vols[j1, k_atm]
            skew_now = cur.surfaces[n].vols[j1, k90] - cur.surfaces[n].vols[j1, k110]
            skew_prev = prev.surfaces[n].vols[j1, k90] - prev.surfaces[n].vols[j1, k110]
            row[f"{n}_ret"] = ret
            row[f"{n}_ret2"] = ret**2
            row[f"{n}_ret3"] = ret**3
            row[f"{n}_datm"] = d_atm
            row[f"{n}_dskew"] = skew_now - skew_prev
            row[f"{n}_vanna"] = ret * d_atm
        dz = (cur.curve.zero_rates - prev.curve.zero_rates) * 1e4
        row["rates_level"] = float(dz.mean())
        row["rates_slope"] = float(dz[i30] - dz[i2])
        row["rates_curvature"] = float(2 * dz[i5] - dz[i2] - dz[i30])
        row["rates_level2"] = float(dz.mean() ** 2)
        rows.append(row)
    cols = list(rows[1].keys())
    rows[0] = dict.fromkeys(cols, 0.0)
    return pd.DataFrame(rows, columns=cols)


def pnl_features(hpl_desk: pd.DataFrame, unexplained_desk: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=hpl_desk.index)
    for desk in hpl_desk.columns:
        out[f"{desk}_unexplained"] = unexplained_desk[desk]
        out[f"{desk}_hpl"] = hpl_desk[desk]
    return out


def build_features(
    states: list[MarketState], hpl_desk: pd.DataFrame, unexplained_desk: pd.DataFrame
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Return (features, pnl_columns, market_columns)."""
    mkt = market_features(states)
    pnl = pnl_features(hpl_desk, unexplained_desk)
    mkt.index = pnl.index
    feats = pd.concat([pnl, mkt], axis=1)
    return feats, list(pnl.columns), list(mkt.columns)


def unexplained_columns(pnl_cols: list[str]) -> list[str]:
    return [c for c in pnl_cols if c.endswith("_unexplained")]


__all__ = ["build_features", "market_features", "pnl_features", "unexplained_columns"]
