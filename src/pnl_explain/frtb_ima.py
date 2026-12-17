"""FRTB internal models approach (IMA): the capital of the book for modellable risk factors.

Following the Basel framework, chapter MAR33 (in force since 1 January 2023):

1. **ES at 97.5% on a 10-day horizon**, from overlapping 10-day moves of the risk factors applied
   instantly to today's positions and market (full revaluation, no scaling from 1 day: MAR33.4).
2. **Liquidity horizons** (MAR33.4 and Table 2 of MAR33.12): EUR interest rates and large-cap
   equity prices 10 days, large-cap equity volatilities 20 days. With Q_j the factors whose horizon
   is at least LH_j (10, 20, 40, 60, 120 days):

       ES = sqrt( ES_T(Q_1)^2 + sum_{j>=2} ( ES_T(Q_j) * sqrt((LH_j - LH_{j-1}) / T) )^2 ),  T = 10

   Here Q_1 = every factor and Q_2 = the equity vols only, so ES = sqrt(ES(all)^2 + ES(vols)^2).
3. **Stressed calibration** (MAR33.5 to 33.7): the ES is computed on the 12-month window of
   history that maximises the capital of today's portfolio (FAQ to MAR33.7). The rule asks for a
   history back to 2007 and allows a reduced set of factors for the old years; our LSEG history
   of the full factor set starts in October 2019, so the search covers October 2019 onwards, with
   the full set (the reduced-set ratio ES_F,C / ES_R,C is then 1).
4. **IMCC** (MAR33.15): 0.5 x the unconstrained ES + 0.5 x the sum of the ES of each risk class
   (equity, interest rate) computed alone, all on the same stress window.
5. **Capital** (MAR33.41 and 33.42): max(IMCC of yesterday, m_c x average IMCC of the last 60 days),
   with m_c = 1.5 + the backtesting add-on of MAR32.9 (0 in the green zone, 0.20 to 0.42 in the amber
   zone, 0.50 in the red zone), from the exceptions of the 1-day 99% VaR over the last 250 days.

Not covered: non-modellable risk factors (SES; the index levels, VSTOXX and €STR quotes are assumed
to pass the risk-factor eligibility test), the default risk charge, and the PLA amber surcharge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .market import MarketState
from .portfolio import Book
from .risk.var import FactorMoves, factor_moves, full_reval_pnl, var_es

T = 10  # base horizon (days)
LH = (10, 20, 40, 60, 120)
RHO = 0.5
STRESS_WINDOW = 250
AVG_DAYS = 60
# backtesting zones of MAR32.9, Table 1: multiplier added on top of 1.5
PLUS_FACTOR = {5: 0.20, 6: 0.26, 7: 0.33, 8: 0.38, 9: 0.42}

# factor blocks: (name, liquidity horizon, risk class)
BLOCKS = (("equity_spot", 10, "equity"), ("equity_vol", 20, "equity"), ("rates", 10, "interest_rate"))


def plus_factor(exceptions: int) -> float:
    if exceptions <= 4:
        return 0.0
    return PLUS_FACTOR.get(exceptions, 0.50)


def ten_day_moves(moves: FactorMoves, horizon: int = T) -> FactorMoves:
    """Overlapping moves over ``horizon`` days: row s = move from s - horizon to s (rows < horizon are 0)."""
    growth = np.cumprod(1.0 + moves.spot_ret, axis=0)
    ret = np.zeros_like(moves.spot_ret)
    ret[horizon:] = growth[horizon:] / growth[:-horizon] - 1.0
    c_atm, c_rate = np.cumsum(moves.d_atm, axis=0), np.cumsum(moves.d_rate, axis=0)
    d_atm, d_rate = np.zeros_like(c_atm), np.zeros_like(c_rate)
    d_atm[horizon:] = c_atm[horizon:] - c_atm[:-horizon]
    d_rate[horizon:] = c_rate[horizon:] - c_rate[:-horizon]
    return FactorMoves(moves.names, ret, d_atm, d_rate)


def subset(moves: FactorMoves, blocks: set[str]) -> FactorMoves:
    """Moves with every factor outside ``blocks`` held constant."""
    return FactorMoves(
        moves.names,
        moves.spot_ret if "equity_spot" in blocks else np.zeros_like(moves.spot_ret),
        moves.d_atm if "equity_vol" in blocks else np.zeros_like(moves.d_atm),
        moves.d_rate if "rates" in blocks else np.zeros_like(moves.d_rate),
    )


def lh_subsets(risk_class: str | None) -> list[set[str]]:
    """Q_j for j = 1..5: the factors (of one risk class, or all) whose liquidity horizon is >= LH_j."""
    blocks = [b for b in BLOCKS if risk_class is None or b[2] == risk_class]
    return [{name for name, lh, _ in blocks if lh >= lh_j} for lh_j in LH]


SETS = {
    "all": None,
    "equity": "equity",
    "interest_rate": "interest_rate",
}


def lh_adjusted_es(es_by_j: list[float]) -> float:
    total = es_by_j[0] ** 2
    for j in range(1, len(LH)):
        total += (es_by_j[j] * np.sqrt((LH[j] - LH[j - 1]) / T)) ** 2
    return float(np.sqrt(total))


@dataclass
class ScenarioPnL:
    """Portfolio PnL of every historical 10-day move, for every factor subset needed."""

    pnl: dict[frozenset, np.ndarray]  # subset -> (S,)
    first: int  # first row with a full 10-day move

    def es(self, blocks: set[str], rows: np.ndarray) -> float:
        if not blocks:
            return 0.0
        return var_es(self.pnl[frozenset(blocks)][rows], 0.975)[1]


def scenario_pnl(book: Book, base: MarketState, base_price: np.ndarray, moves10: FactorMoves,
                 rows: np.ndarray) -> ScenarioPnL:
    q = np.array([t.quantity for t in book.trades])
    needed = {frozenset(b) for rc in SETS.values() for b in lh_subsets(rc) if b}
    out = {}
    for b in needed:
        p = full_reval_pnl(book, q, base, base_price, subset(moves10, set(b)), rows, carry=False).sum(axis=1)
        full = np.full(len(moves10.spot_ret), np.nan)
        full[rows] = p
        out[b] = full
    return ScenarioPnL(out, int(rows.min()))


def imcc(sp: ScenarioPnL, rows: np.ndarray) -> dict:
    """IMCC and its parts on the scenarios ``rows`` (one 12-month window)."""
    es = {name: lh_adjusted_es([sp.es(b, rows) for b in lh_subsets(rc)]) for name, rc in SETS.items()}
    constrained = es["equity"] + es["interest_rate"]
    return {"es_unconstrained": es["all"], "es_equity": es["equity"], "es_interest_rate": es["interest_rate"],
            "es_sum_of_classes": constrained, "imcc": RHO * es["all"] + (1 - RHO) * constrained}


def find_stress_window(sp: ScenarioPnL, last_row: int, step: int = 5) -> tuple[int, dict]:
    """End row of the 250-scenario window (ending at or before ``last_row``) with the largest IMCC."""
    best_end, best = -1, {"imcc": -np.inf}
    for end in range(sp.first + STRESS_WINDOW - 1, last_row + 1, step):
        r = imcc(sp, np.arange(end - STRESS_WINDOW + 1, end + 1))
        if r["imcc"] > best["imcc"]:
            best_end, best = end, r
    return best_end, best


def ima_capital(book: Book, window_states: list[MarketState], window_prices: np.ndarray, window_dates: pd.DatetimeIndex,
                history_states: list[MarketState], history_dates: pd.DatetimeIndex, day: int,
                var_exceptions_99: int) -> dict:
    """IMA capital of ``book`` on day ``day`` of its window.

    window_states / window_prices: the market path and unit prices of the book's own run (the book's
    maturities live in that path's time frame). history_states: the long real-market history the
    moves are taken from (factor moves do not depend on the time frame)."""
    moves10 = ten_day_moves(factor_moves(history_states))
    hist_pos = {d: i for i, d in enumerate(history_dates)}
    today = hist_pos[window_dates[day]]
    all_rows = np.arange(T, today + 1)

    # stress window: searched once, for today's positions and market
    sp_today = scenario_pnl(book, window_states[day], window_prices[day], moves10, all_rows)
    stress_end, stressed_today = find_stress_window(sp_today, today)
    stress_rows = np.arange(stress_end - STRESS_WINDOW + 1, stress_end + 1)
    current_rows = np.arange(today - STRESS_WINDOW + 1, today + 1)
    current = imcc(sp_today, current_rows)

    # IMCC of each of the last 60 days, on the same stress window, with that day's market
    series = []
    for d in range(day - AVG_DAYS + 1, day + 1):
        sp = scenario_pnl(book, window_states[d], window_prices[d], moves10, stress_rows)
        series.append(imcc(sp, stress_rows)["imcc"])
    series = np.array(series)
    m_c = 1.5 + plus_factor(var_exceptions_99)
    capital = max(series[-2], m_c * series.mean())
    return {
        "date": window_dates[day].date(),
        "stress_window": (history_dates[stress_end - STRESS_WINDOW + 1 - T].date(), history_dates[stress_end].date()),
        "es_current_10d": current["es_unconstrained"],
        "es_stressed_10d": stressed_today["es_unconstrained"],
        "es_stressed_equity": stressed_today["es_equity"],
        "es_stressed_interest_rate": stressed_today["es_interest_rate"],
        "imcc_today": stressed_today["imcc"],
        "imcc_yesterday": float(series[-2]),
        "imcc_avg60": float(series.mean()),
        "var_exceptions_99": var_exceptions_99,
        "m_c": m_c,
        "capital": float(capital),
    }


def run_report(market_data: str, windows: list[str], seeds: list[int], var_csv: str | None, out: str,
               log=print) -> pd.DataFrame:
    """IMA capital on the last day of each (window, book), with the VaR exceptions of the backtest."""
    from pathlib import Path

    from .config import RunConfig, SimulationConfig
    from .pipeline import run_pipeline
    from .simulation.real_market import load_lseg_compact, real_market_path

    df = load_lseg_compact(market_data)
    hist = real_market_path(df, "2019-10-02", len(df.loc["2019-10-02":]), SimulationConfig())
    bt = pd.read_csv(var_csv) if var_csv else None
    rows = []
    for w in windows:
        for s in seeds:
            res = run_pipeline(RunConfig(seed=s, market_data=market_data, market_start=w))
            exc = 0
            if bt is not None:
                m = bt[(bt.window == w) & (bt.seed == s) & (bt.desk == "BOOK") & (bt.model == "hs_full")]
                exc = int(m["exceptions_99"].iloc[0]) if len(m) else 0
            r = ima_capital(res.book, res.market.states, res.cube.price, res.dates, hist.states, hist.dates,
                            len(res.dates) - 1, exc)
            rows.append({"window": w, "seed": s, **r})
            log(f"[ima] window {w}, seed {s}: capital {r['capital'] / 1e6:,.1f}m (m_c {r['m_c']:.2f})")
    tab = pd.DataFrame(rows)
    Path(out).mkdir(parents=True, exist_ok=True)
    tab.to_csv(Path(out) / "ima_capital.csv", index=False, float_format="%.0f")
    return tab
