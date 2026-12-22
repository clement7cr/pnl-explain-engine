"""Market path built from real LSEG (Refinitiv) data.

Input: the compact wide CSV produced by ``scripts/lseg_codebook_export.py`` (one column per
LSEG instrument code (RIC), one row per business day). Licensed data: keep it in
``data/raw/`` (git-ignored), never commit it.

What is real and what is modelled
---------------------------------
* **Equity spots**: EURO STOXX 50 (``.STOXX50E``) and CAC 40 (``.FCHI``) closes. Real.
* **EUR curve**: €STR OIS par rates (``EUREST<tenor>=``, 1M to 30Y), bootstrapped into
  continuously-compounded zero rates on the model pillars. Real.
* **ATM implied vol term structure**: VSTOXX sub-indices (``.V6I1`` ... ``.V6I8``: the 1, 2,
  3, 6, 9, 12, 18 and 24-month EURO STOXX 50 expiries), interpolated onto the model's
  expiry grid and held flat beyond 2 years. VSTOXX is a variance-swap level, a few vol
  points above ATM when the skew is steep: we use it as the ATM level (approximation).
  CAC 40 has no listed vol index: its ATM term structure is the VSTOXX one scaled by the
  60-day realised-vol ratio CAC / SX5E (clipped to [0.85, 1.15]).
* **Skew / smile**: not observable from these series, kept at the constant parametric
  values of the simulation. Skew *moves* are therefore absent from the real-data runs.
* **With** ``--surfaces`` (LSEG implied-vol surfaces by strike): both indices use their own surface, with the
  real level, term structure, skew and smile of each day. Nothing about volatility is modelled any more.
* **Stress days**: the days with the largest absolute EURO STOXX 50 returns (|r| >= 4%).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import (
    CURVE_PILLARS,
    ONE_DAY,
    VOL_EXPIRIES,
    VOL_MONEYNESS,
    SimulationConfig,
)
from ..market import MarketState, VolSurface, ZeroCurve, parametric_grid
from .market_simulator import SimulatedMarket

OIS_TENORS = {"1M": 1 / 12, "3M": 0.25, "6M": 0.5, "1Y": 1, "2Y": 2, "3Y": 3, "5Y": 5, "7Y": 7,
              "10Y": 10, "15Y": 15, "20Y": 20, "30Y": 30}
VSTOXX_SUB = {".V6I1": 1 / 12, ".V6I2": 2 / 12, ".V6I3": 3 / 12, ".V6I4": 6 / 12, ".V6I5": 9 / 12,
              ".V6I6": 1.0, ".V6I7": 1.5, ".V6I8": 2.0}
STRESS_RETURN = 0.04


# One-day spikes in a single tenor while the rest of the curve is quiet are treated as bad prints.
SPIKE_MULTIPLE = 8.0  # move larger than 8 x the median absolute daily move of the previous 60 days
SPIKE_REVERSAL = 0.7  # and at least 70% of it undone the next day
QUIET_VOL_PT = 1.0  # median move of the other tenors below 1 vol point that day


def clean_spikes(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Replace isolated one-day spikes of the VSTOXX sub-indices by the average of the neighbouring
    quotes; return the cleaned frame and the list of corrections.

    The long VSTOXX sub-indices (18 and 24 months) are thinly traded and their closes sometimes jump
    for one day while every other tenor is flat (e.g. .V6I8 21.81 -> 26.97 -> 20.64 on
    16 January 2025). Left in, such a print books a fake PnL of tens of millions and enters the VaR
    history for a year. This is a historical-data correction (it looks at the next day's quote), as
    an IPV or data-quality team would make after the fact; genuine stress days, when the other
    tenors move too, are kept. The €STR quotes are left as they are: their one-day wiggles are of a
    few basis points and some coincide with real money-market moves (March 2020).
    """
    out = df.copy()
    fixes = []
    cols = [c for c in out.columns if c.startswith(".V6I")]
    if cols:
        for c in cols:
            x = out[c].to_numpy(dtype=float).copy()
            others = out[[o for o in cols if o != c]].diff().abs().median(axis=1).to_numpy()
            for t in range(61, len(x) - 1):
                if not np.isfinite(x[t - 1:t + 2]).all():
                    continue
                d0, d1 = x[t] - x[t - 1], x[t + 1] - x[t]
                past = np.abs(np.diff(x[t - 61:t]))
                past = past[np.isfinite(past)]
                if past.size < 20:
                    continue
                ref = float(np.median(past))
                if (abs(d0) > SPIKE_MULTIPLE * max(ref, 1e-9) and np.sign(d1) == -np.sign(d0)
                        and abs(d1) > SPIKE_REVERSAL * abs(d0) and others[t] < QUIET_VOL_PT):
                    new = 0.5 * (x[t - 1] + x[t + 1])
                    fixes.append({"date": out.index[t].date(), "series": c, "before": x[t - 1], "quote": x[t],
                                  "after": x[t + 1], "replaced_by": new})
                    x[t] = new
            out[c] = x
    return out, pd.DataFrame(fixes)


def load_lseg_compact(path: str | Path, clean: bool = True) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True).sort_index()
    df = df[df[".STOXX50E"].notna()]  # trading days of the index only
    df = df.ffill()
    return clean_spikes(df)[0] if clean else df


def bootstrap_ois_zero(par: dict[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Zero rates (cont. comp.) from OIS par rates (in %), annual fixed leg beyond 1Y.

    Up to 1Y an OIS is a single exchange of fixed vs compounded overnight: DF = 1 / (1 + r T).
    Beyond, with annual payments: DF_n = (1 - r_n * sum_{i<n} DF_i) / (1 + r_n), the par rate
    of intermediate years being linearly interpolated.
    """
    tenors = np.array(sorted(par))
    rates = np.array([par[t] for t in tenors]) / 100.0
    times, dfs = [], []
    for t, r in zip(tenors, rates, strict=True):
        if t <= 1.0:
            times.append(t)
            dfs.append(1.0 / (1.0 + r * t))
    annual = {1.0: dfs[times.index(1.0)]}
    for n in range(2, int(tenors.max()) + 1):
        r = float(np.interp(n, tenors, rates))
        annuity = sum(annual[i] for i in range(1, n))
        annual[n] = (1.0 - r * annuity) / (1.0 + r)
    for n, df in annual.items():
        if n > 1:
            times.append(float(n))
            dfs.append(df)
    times_a, dfs_a = np.array(times), np.array(dfs)
    order = np.argsort(times_a)
    return times_a[order], -np.log(dfs_a[order]) / times_a[order]


def _atm_term(vstoxx_row: pd.Series) -> np.ndarray:
    mats = np.array(list(VSTOXX_SUB.values()))
    vols = np.array([vstoxx_row[k] for k in VSTOXX_SUB]) / 100.0
    ok = np.isfinite(vols)
    return np.interp(np.array(VOL_EXPIRIES), mats[ok], vols[ok])  # flat beyond 2y


SURFACE_RICS = {"SX5E": ".STOXX50E", "CAC": ".FCHI"}


def surface_grid(t: np.ndarray, m: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """Quotes of one day -> model grid: linear in log-moneyness per listed expiry, then linear in total variance
    between expiries at fixed moneyness. Flat vol before the first and after the last expiry."""
    grid_t, grid_k = np.array(VOL_EXPIRIES), np.log(np.array(VOL_MONEYNESS))
    exps = np.unique(t)
    rows = []
    for x in exps:
        i = np.flatnonzero(t == x)
        i = i[np.argsort(m[i])]
        rows.append(np.interp(grid_k, np.log(m[i]), vol[i]))
    w = np.array(rows) ** 2 * exps[:, None]
    out = np.empty((grid_t.size, grid_k.size))
    for k in range(grid_k.size):
        v = np.sqrt(np.interp(grid_t, exps, w[:, k]) / grid_t)
        v = np.where(grid_t < exps[0], rows[0][k], v)
        out[:, k] = np.where(grid_t > exps[-1], rows[-1][k], v)
    return out


def load_lseg_surfaces(path: str | Path) -> dict[str, dict[pd.Timestamp, np.ndarray]]:
    """{index: {date: vols on the model grid}} from the LSEG surface export (licensed: keep it in data/raw)."""
    p = pd.read_csv(path, dtype={"x": str, "y": str}, low_memory=False)
    out: dict[str, dict[pd.Timestamp, np.ndarray]] = {}
    for name, ric in SURFACE_RICS.items():
        q = p[(p.kind == "S") & (p.name == ric)]
        t = (pd.to_datetime(q.x) - pd.to_datetime(q.date)).dt.days.to_numpy() / 365.0
        q = pd.DataFrame({"date": q.date.to_numpy(), "t": t, "m": q.y.astype(float).to_numpy(), "v": q.v.astype(float).to_numpy() / 100})
        q = q[(q.t > 0.03) & (q.v > 0.02)]
        out[name] = {pd.Timestamp(d): surface_grid(g.t.to_numpy(), g.m.to_numpy(), g.v.to_numpy())
                     for d, g in q.groupby("date") if g.t.nunique() >= 4}
    return out


def usable_surface_days(df: pd.DataFrame, surfaces: dict[str, dict[pd.Timestamp, np.ndarray]]) -> list[pd.Timestamp]:
    """Days with both surfaces and a 3-month ATM vol consistent with VSTOXX (a corrupted surface is off by 30% or more)."""
    j, k = VOL_EXPIRIES.index(0.25), VOL_MONEYNESS.index(1.0)
    keep = []
    for d in df.index:
        if all(d in s for s in surfaces.values()):
            ratios = [100 * s[d][j, k] / df.at[d, ".V6I3"] for s in surfaces.values()]
            if all(0.5 < r < 1.15 for r in ratios):
                keep.append(d)
    return keep


def real_market_path(df: pd.DataFrame, start: str, n_days: int, cfg: SimulationConfig,
                     surface_data: dict[str, dict[pd.Timestamp, np.ndarray]] | None = None) -> SimulatedMarket:
    """``n_days`` consecutive trading days starting at ``start`` (first date >= start)."""
    if surface_data is not None:
        df = df.loc[usable_surface_days(df, surface_data)]
    df = df.loc[pd.Timestamp(start):].iloc[:n_days]
    if len(df) < n_days:
        raise ValueError(f"only {len(df)} days available after {start}, {n_days} requested")
    ois_cols = {OIS_TENORS[c[6:-1]]: c for c in df.columns if c.startswith("EUREST")}
    if df[list(ois_cols.values())].isna().any().any():
        raise ValueError("€STR OIS curve incomplete in this window (it starts in October 2019)")
    ret_sx = np.log(df[".STOXX50E"]).diff()
    ret_cac = np.log(df[".FCHI"]).diff()
    ratio = (ret_cac.rolling(60, min_periods=20).std() / ret_sx.rolling(60, min_periods=20).std()).clip(0.85, 1.15)
    ratio = ratio.bfill().fillna(1.0)

    pillars = np.array(CURVE_PILLARS)
    expiries, moneyness = np.array(VOL_EXPIRIES), np.array(VOL_MONEYNESS)
    eq = {e.name: e for e in cfg.equities}
    states, rows = [], []
    for day, (date, row) in enumerate(df.iterrows()):
        t_z, z = bootstrap_ois_zero({t: row[c] for t, c in ois_cols.items()})
        zero = np.interp(pillars, t_z, z)
        atm_sx = _atm_term(row)
        atm = {"SX5E": atm_sx, "CAC": atm_sx * ratio.iloc[day]}
        if surface_data is not None:
            grids = {n: surface_data[n][date] for n in ("SX5E", "CAC")}
            atm = {n: g[:, VOL_MONEYNESS.index(1.0)] for n, g in grids.items()}
        surfaces = {n: VolSurface(expiries, moneyness, g) for n, g in grids.items()} if surface_data is not None else {
            name: VolSurface(expiries, moneyness, parametric_grid(expiries, moneyness, atm[name], eq[name].skew, eq[name].smile))
            for name in ("SX5E", "CAC")
        }
        spots = {"SX5E": float(row[".STOXX50E"]), "CAC": float(row[".FCHI"])}
        states.append(
            MarketState(
                day=day,
                time=day * ONE_DAY,
                spots=spots,
                dividend_yields={n: eq[n].dividend_yield for n in spots},
                curve=ZeroCurve(pillars, zero),
                surfaces=surfaces,
            )
        )
        rows.append({"spot_SX5E": spots["SX5E"], "spot_CAC": spots["CAC"],
                     "atm1y_SX5E": float(atm["SX5E"][list(VOL_EXPIRIES).index(1.0)]),
                     "atm1y_CAC": float(atm["CAC"][list(VOL_EXPIRIES).index(1.0)]),
                     "eur_10y_zero": float(np.interp(10.0, t_z, z))})
    events = [int(i) for i in np.flatnonzero(np.abs(ret_sx.to_numpy()) >= STRESS_RETURN) if i > 0]
    return SimulatedMarket(states=states, dates=pd.DatetimeIndex(df.index), market_event_days=events,
                           factors=pd.DataFrame(rows, index=df.index))
