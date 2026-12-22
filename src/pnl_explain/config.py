"""Central configuration of a pipeline run.

Every number that drives the simulation, the book or the detection lives here so a run is
fully reproducible from ``(config, seed)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TRADING_DAYS_PER_YEAR = 252
ONE_DAY = 1.0 / TRADING_DAYS_PER_YEAR

# Zero-curve pillars (years) and implied-vol grid (years x moneyness K/S)
CURVE_PILLARS: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)
VOL_EXPIRIES: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0)
VOL_MONEYNESS: tuple[float, ...] = (0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3)


@dataclass(frozen=True)
class EquityParams:
    """Initial level and dynamics of one equity index."""

    name: str
    spot: float
    dividend_yield: float
    long_run_vol: float  # annualised, drives the GARCH unconditional variance
    atm_vol_1y: float  # initial 1Y ATM implied vol
    skew: float  # d sigma / d (ln(K/S)/sqrt(T))
    smile: float  # convexity of the smile
    multiplier: float = 10.0  # EUR per index point (EURO STOXX 50 / CAC 40 listed options)


@dataclass(frozen=True)
class SimulationConfig:
    n_days: int = 500
    start_date: str = "2025-01-02"
    equities: tuple[EquityParams, ...] = (
        EquityParams("SX5E", 4900.0, 0.030, 0.18, 0.170, -0.20, 0.05),
        EquityParams("CAC", 7400.0, 0.032, 0.19, 0.180, -0.22, 0.05),
    )
    equity_correlation: float = 0.90
    garch_alpha: float = 0.08
    garch_beta: float = 0.90
    student_dof: float = 5.0
    # implied vol dynamics
    vol_mean_reversion: float = 3.0  # per year
    vol_spot_beta: float = -0.6  # d(ATM vol) per unit equity return (-1% -> +0.6 vol pt)
    vol_noise: float = 0.003  # daily idiosyncratic ATM vol move (0.3 vol pt)
    skew_noise: float = 0.002
    term_tilt_noise: float = 0.002
    # Nelson-Siegel curve: initial factors and daily vols
    ns_tau: float = 2.0
    ns_initial: tuple[float, float, float] = (0.029, -0.009, 0.005)
    ns_daily_vol: tuple[float, float, float] = (0.0004, 0.0005, 0.0006)
    ns_mean_reversion: float = 0.5  # per year towards the initial factors
    # genuine market stress days (NOT operational incidents)
    n_market_events: int = 3
    market_event_equity_return: tuple[float, float] = (-0.075, -0.045)
    market_event_vol_jump: tuple[float, float] = (0.04, 0.09)
    market_event_rate_move: tuple[float, float] = (-0.0020, -0.0008)


@dataclass(frozen=True)
class BookConfig:
    n_equity_options: int = 40
    n_bonds: int = 10
    n_swaps: int = 10
    min_option_maturity_buffer: float = 0.10  # years left at the end of the horizon


@dataclass(frozen=True)
class IncidentConfig:
    n_incidents: int = 40
    first_day: int = 10
    types: tuple[str, ...] = (
        "stale_spot",
        "stale_vol_surface",
        "vol_point_spike",
        "curve_pillar_error",
        "missing_trade",
        "quantity_error",
    )


@dataclass(frozen=True)
class DetectionConfig:
    initial_train_days: int = 150
    refit_every: int = 25
    alarm_quantile: float = 0.99  # threshold = this quantile of clean training scores


@dataclass(frozen=True)
class RunConfig:
    seed: int = 42
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    book: BookConfig = field(default_factory=BookConfig)
    incidents: IncidentConfig = field(default_factory=IncidentConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    pla_window: int = 250
    # Real market data (LSEG / Refinitiv export, see scripts/lseg_codebook_export.py).
    # When set, the market path is read from this file instead of being simulated;
    # the book and the incidents are still generated from the seed.
    market_data: str | None = None
    market_start: str | None = None
    # LSEG implied-vol surfaces by strike (kind, name, date, x = expiry, y = spot moneyness, v = vol in %).
    # When set, they replace the VSTOXX-based ATM level and the constant parametric skew.
    market_surfaces: str | None = None
    # Explain level used as the official risk-based PnL
    explain_level: str = "L5_cross"
