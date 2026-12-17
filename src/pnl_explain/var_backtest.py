"""VaR / ES backtest of the book on real market windows (``pnl-explain var``)."""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd

from .config import RunConfig
from .pipeline import run_pipeline
from .risk.backtesting import backtest
from .risk.var import MODELS, var_series

WINDOW = 250


def run_one(seed: int, market_data: str, start: str, models: tuple[str, ...] = MODELS) -> pd.DataFrame:
    """Daily VaR / ES of one book on one 500-day window, with the realised clean HPL of the next day."""
    res = run_pipeline(RunConfig(seed=seed, market_data=market_data, market_start=start))
    desks = list(res.hpl_clean.columns)
    v = var_series(res.book, res.cube, res.market.states, desks, WINDOW, models)
    hpl = res.hpl_clean.copy()
    hpl["BOOK"] = hpl.sum(axis=1)
    v["date"] = res.dates[v["day"].to_numpy()]
    v["pnl_date"] = res.dates[v["day"].to_numpy() + 1]
    v["pnl_next"] = [hpl[g].iloc[d + 1] for d, g in zip(v["day"], v["desk"], strict=True)]
    v["seed"], v["window"] = seed, start
    return v


def summarize(daily: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (w, s, g, m), x in daily.groupby(["window", "seed", "desk", "model"], sort=False):
        x = x.sort_values("day")
        rows.append({"window": w, "seed": s, "desk": g, "model": m,
                     "first_pnl_date": x["pnl_date"].iloc[0].date(), "last_pnl_date": x["pnl_date"].iloc[-1].date(),
                     "mean_var99": x["var99"].mean(), "mean_es975": x["es975"].mean(),
                     **backtest(x["pnl_next"].to_numpy(), x["var99"].to_numpy(), x["var975"].to_numpy(),
                                x["es975"].to_numpy())})
    return pd.DataFrame(rows)


def run(market_data: str, windows: list[str], seeds: list[int], out: str | Path, log=print) -> pd.DataFrame:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    cache = out / "parts"
    cache.mkdir(exist_ok=True)
    for w in windows:
        for s in seeds:
            f = cache / f"{w}_{s}.csv"
            if f.exists():  # resume an interrupted run
                parts.append(pd.read_csv(f, parse_dates=["date", "pnl_date"]))
                continue
            t0 = time.perf_counter()
            parts.append(run_one(s, market_data, w))
            parts[-1].to_csv(f, index=False)
            log(f"[var] window {w}, seed {s}: {time.perf_counter() - t0:.0f}s")
    daily = pd.concat(parts, ignore_index=True)
    daily.to_csv(out / "var_daily.csv", index=False, float_format="%.2f")
    summary = summarize(daily)
    summary.to_csv(out / "var_backtest.csv", index=False, float_format="%.4f")
    return summary
