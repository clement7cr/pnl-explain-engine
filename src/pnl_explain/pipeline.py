"""End-to-end daily PnL control pipeline.

    simulate market  ->  generate book  ->  risk system: sensitivities + explain (RTPL)
                     ->  FO system: corrupted feed + full reval (HPL)
                     ->  unexplained = HPL - RTPL  ->  features  ->  walk-forward detectors
                     ->  evaluation  +  FRTB PLA test
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache, partial

import numpy as np
import pandas as pd

from .config import RunConfig
from .detection import (
    ALL_DETECTORS,
    build_features,
    detection_by_size,
    detection_by_type,
    evaluate_detector,
    evaluation_labels,
    unexplained_columns,
    walk_forward_scores,
)
from .incidents import FrontOfficeFeed, inject_incidents
from .pla import pla_test
from .portfolio import Book, generate_book
from .risk import (
    EXPLAIN_LEVELS,
    Explain,
    RiskCube,
    cash_matrix,
    compute_risk,
    explain_pnl,
    hypothetical_pnl,
    market_moves,
    price_matrix,
    strike_vol_moves,
)
from .simulation import SimulatedMarket, simulate_market
from .simulation.real_market import load_lseg_compact, load_lseg_surfaces, real_market_path

MATERIALITY_EUR = 100_000.0


@cache
def _load_market_file(path: str) -> pd.DataFrame:
    return load_lseg_compact(path)


@cache
def _load_surface_file(path: str) -> dict:
    return load_lseg_surfaces(path)


@dataclass
class PipelineResult:
    config: RunConfig
    market: SimulatedMarket
    book: Book
    cube: RiskCube
    explain: Explain
    fo: FrontOfficeFeed
    dates: pd.DatetimeIndex
    hpl_clean: pd.DataFrame  # per desk
    hpl_prod: pd.DataFrame  # per desk
    rtpl: pd.DataFrame  # per desk
    unexplained_prod: pd.DataFrame  # per desk
    explain_components: pd.DataFrame  # per desk x component (MultiIndex columns)
    per_trade_unexplained: pd.DataFrame  # (days x trades) production
    features: pd.DataFrame
    ratios: dict[str, pd.Series]
    metrics: pd.DataFrame
    detection_types: pd.DataFrame
    detection_sizes: pd.DataFrame
    eval_labels: pd.DataFrame
    pla: pd.DataFrame
    explain_levels: pd.DataFrame
    material: pd.Series
    break_size: pd.Series
    desk_break: pd.DataFrame  # |FO HPL - clean HPL| per desk
    eval_mask: np.ndarray


def _by_desk(matrix: np.ndarray, desks: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    return pd.DataFrame({d: matrix[:, desks == d].sum(axis=1) for d in sorted(set(desks))}, index=index)


def run_pipeline(cfg: RunConfig | None = None, detectors=ALL_DETECTORS, verbose: bool = False) -> PipelineResult:
    cfg = cfg or RunConfig()
    rng = np.random.default_rng(cfg.seed)

    def log(msg: str) -> None:
        if verbose:
            print(msg, flush=True)

    # 1. market and book ---------------------------------------------------------------
    if cfg.market_data:
        log(f"[1/6] loading real market data from {cfg.market_data} and generating the book")
        market = real_market_path(_load_market_file(cfg.market_data), cfg.market_start or "2019-10-02",
                                  cfg.simulation.n_days, cfg.simulation,
                                  _load_surface_file(cfg.market_surfaces) if cfg.market_surfaces else None)
    else:
        log("[1/6] simulating market data and generating the book")
        market = simulate_market(cfg.simulation, rng)
    book = generate_book(cfg.book, cfg.simulation, market.states[0], rng)
    dates = market.dates
    desks = np.array([t.desk for t in book.trades])
    q = np.array([t.quantity for t in book.trades])

    # 2. risk system: sensitivities and explain ------------------------------------------
    log("[2/6] risk system: bump-and-reprice sensitivities and PnL explain")
    cube = compute_risk(book, market.states)
    cash = cash_matrix(book, market.states)
    moves = market_moves(market.states)
    explain = explain_pnl(cube, moves, q, strike_vol_moves(book, market.states), cfg.explain_level)
    hpl_clean_trade = hypothetical_pnl(cube.price, cash, q)

    # 3. front office: corrupted feed and official PnL -----------------------------------
    log("[3/6] front office: injecting incidents and running full revaluation")
    fo = inject_incidents(cfg.incidents, rng, market.states, book, market.market_event_days)
    fo_prices = cube.price.copy()
    for d, (fo_state, risk_state) in enumerate(zip(fo.states, market.states, strict=False)):
        if fo_state is not risk_state:
            fo_prices[d] = price_matrix(book, [fo_state])[0]
    hpl_prod_trade = hypothetical_pnl(fo_prices, cash, fo.quantities)
    unexplained_trade = hpl_prod_trade - explain.total

    hpl_clean = _by_desk(hpl_clean_trade, desks, dates)
    hpl_prod = _by_desk(hpl_prod_trade, desks, dates)
    rtpl = _by_desk(explain.total, desks, dates)
    unexplained = hpl_prod - rtpl
    comps = {
        (d, c.removesuffix("_strike")): explain.components[c][:, desks == d].sum(axis=1)
        for d in sorted(set(desks))
        for c in explain.production_components
    }
    explain_components = pd.DataFrame(comps, index=dates)
    per_trade_unexplained = pd.DataFrame(unexplained_trade, index=dates, columns=book.trade_ids)

    # break size of each incident (what the analyst must explain), materiality flag
    # break size = largest desk-level PnL error caused by the incident (net of offsets)
    desk_break = _by_desk(hpl_prod_trade - hpl_clean_trade, desks, dates).abs()
    break_size = pd.Series(desk_break.max(axis=1).to_numpy(), index=range(len(dates)))
    material = (break_size > MATERIALITY_EUR) & fo.labels["is_incident_day"]

    # 4. features and walk-forward detection ---------------------------------------------
    log("[4/6] walk-forward anomaly detection")
    features, pnl_cols, mkt_cols = build_features(market.states, hpl_prod, unexplained)
    features = features.reset_index(drop=True)
    unexp_cols = unexplained_columns(pnl_cols)
    confirmed = fo.labels["label"].to_numpy()
    ratios: dict[str, pd.Series] = {}
    for det_cls in detectors:
        factory = partial(det_cls, pnl_cols, mkt_cols, unexp_cols, cfg.seed)
        scores = walk_forward_scores(
            factory,
            features,
            confirmed,
            cfg.detection.initial_train_days,
            cfg.detection.refit_every,
            cfg.detection.alarm_quantile,
        )
        ratios[det_cls.name] = scores["ratio"]
        log(f"      - {det_cls.name}")

    # 5. evaluation -----------------------------------------------------------------------
    log("[5/6] evaluation")
    eval_labels, eval_mask = evaluation_labels(
        fo.labels, break_size, MATERIALITY_EUR, cfg.detection.initial_train_days
    )
    metrics = pd.DataFrame({name: evaluate_detector(r, eval_labels, eval_mask) for name, r in ratios.items()}).T
    detection_types = detection_by_type(ratios, eval_labels, eval_mask)
    detection_sizes = detection_by_size(ratios, eval_labels, eval_mask)

    # 6. FRTB PLA test and explain quality per level --------------------------------------
    log("[6/6] FRTB PLA test")
    window = slice(len(dates) - cfg.pla_window, len(dates))
    pla_rows = []
    level_rows = []
    for level in EXPLAIN_LEVELS:
        rtpl_level = _by_desk(explain.level(level), desks, dates)
        for desk in hpl_clean.columns:
            for source, hpl in (("clean", hpl_clean), ("production", hpl_prod)):
                res = pla_test(hpl[desk].iloc[window].to_numpy(), rtpl_level[desk].iloc[window].to_numpy())
                pla_rows.append(
                    {"level": level, "desk": desk, "hpl_source": source, "spearman": res.spearman, "ks": res.ks, "zone": res.zone}
                )
            un = hpl_clean[desk].iloc[1:] - rtpl_level[desk].iloc[1:]
            level_rows.append(
                {
                    "level": level,
                    "desk": desk,
                    "hpl_std": hpl_clean[desk].iloc[1:].std(),
                    "unexplained_std": un.std(),
                    "unexplained_ratio": un.std() / hpl_clean[desk].iloc[1:].std(),
                    "max_abs_unexplained": un.abs().max(),
                }
            )
    pla = pd.DataFrame(pla_rows)
    explain_levels = pd.DataFrame(level_rows)

    return PipelineResult(
        config=cfg,
        market=market,
        book=book,
        cube=cube,
        explain=explain,
        fo=fo,
        dates=dates,
        hpl_clean=hpl_clean,
        hpl_prod=hpl_prod,
        rtpl=rtpl,
        unexplained_prod=unexplained,
        explain_components=explain_components,
        per_trade_unexplained=per_trade_unexplained,
        features=features,
        ratios=ratios,
        metrics=metrics,
        detection_types=detection_types,
        detection_sizes=detection_sizes,
        eval_labels=eval_labels,
        pla=pla,
        explain_levels=explain_levels,
        material=material,
        break_size=break_size,
        desk_break=desk_break,
        eval_mask=eval_mask,
    )
