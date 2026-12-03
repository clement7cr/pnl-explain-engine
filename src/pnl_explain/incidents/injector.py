"""Injection of labelled operational incidents into the front-office (FO) feed.

Two systems see the same book:

* the **risk system** uses clean ("golden source") market data and positions; it produces
  the sensitivities and the risk-based explain (RTPL-like);
* the **front-office system** produces the official full-revaluation PnL (HPL-like) from its
  own feed. Incidents corrupt *this* feed on one day and are corrected the next day.

Because yesterday's official value is never restated, every incident creates a break on the
incident day *and* a reversal on the next day. Both days are labelled positive; the
incident day is the one an analyst must catch.

Incident types and their real-life counterparts:

=====================  ===============================================================
stale_spot             index close not updated (feed outage, holiday calendar issue)
stale_vol_surface      whole vol surface not refreshed
vol_point_spike        one bad broker quote on a single (expiry, strike) node
curve_pillar_error     wrong quote on one zero-curve pillar
missing_trade          trade missing from the position feed (booking / interface)
quantity_error         fat finger: sign flipped or quantity off by a factor
=====================  ===============================================================
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from ..config import CURVE_PILLARS, VOL_EXPIRIES, VOL_MONEYNESS, IncidentConfig
from ..market import MarketState
from ..portfolio import Book


@dataclass(frozen=True)
class Incident:
    incident_id: int
    day: int
    type: str
    target: str
    detail: str


@dataclass
class FrontOfficeFeed:
    states: list[MarketState]  # FO market data (corrupted on incident days)
    quantities: np.ndarray  # (D, N) FO positions
    incidents: list[Incident]
    labels: pd.DataFrame  # one row per day: is_incident_day, is_reversal_day, label, type

    def incidents_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(i) for i in self.incidents]).set_index("incident_id")


def _choose_days(
    rng: np.random.Generator, n_days: int, n: int, first_day: int, forbidden: set[int]
) -> list[int]:
    chosen: list[int] = []
    candidates = [d for d in range(first_day, n_days - 1) if d not in forbidden]
    rng.shuffle(candidates)
    for d in candidates:
        if all(abs(d - c) >= 3 for c in chosen):
            chosen.append(d)
        if len(chosen) == n:
            break
    return sorted(chosen)


def inject_incidents(
    cfg: IncidentConfig,
    rng: np.random.Generator,
    states: list[MarketState],
    book: Book,
    market_event_days: list[int],
) -> FrontOfficeFeed:
    n_days = len(states)
    base_q = np.array([t.quantity for t in book.trades])
    fo_states = list(states)
    fo_q = np.tile(base_q, (n_days, 1))
    names = list(states[0].spots)

    # keep incidents away from genuine stress days so false alarms there are measurable
    forbidden = {d + k for d in market_event_days for k in (-1, 0, 1, 2)}
    days = _choose_days(rng, n_days, cfg.n_incidents, cfg.first_day, forbidden)
    types = [cfg.types[i % len(cfg.types)] for i in range(len(days))]
    rng.shuffle(types)

    incidents: list[Incident] = []
    for k, (day, kind) in enumerate(zip(days, types, strict=False)):
        mkt, prev = states[day], states[day - 1]
        if kind == "stale_spot":
            und = names[int(rng.integers(len(names)))]
            fo_states[day] = mkt.with_spot(und, prev.spots[und])
            move = mkt.spots[und] / prev.spots[und] - 1
            target, detail = und, f"close not updated, true move {move:+.2%}"
        elif kind == "stale_vol_surface":
            und = names[int(rng.integers(len(names)))]
            fo_states[day] = mkt.with_surface(und, prev.surfaces[und])
            j1 = list(VOL_EXPIRIES).index(1.0)
            move = mkt.surfaces[und].atm_vols()[j1] - prev.surfaces[und].atm_vols()[j1]
            target, detail = und, f"surface not refreshed, true 1Y ATM move {move * 100:+.2f} vol pts"
        elif kind == "vol_point_spike":
            und = names[int(rng.integers(len(names)))]
            j = int(rng.integers(1, len(VOL_EXPIRIES) - 1))
            kk = int(rng.integers(2, len(VOL_MONEYNESS) - 2))
            surf = mkt.surfaces[und]
            spike = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.03, 0.10))
            fo_states[day] = mkt.with_surface(und, surf.with_node(j, kk, surf.vols[j, kk] + spike))
            target = f"{und} vol {VOL_EXPIRIES[j]}y x {VOL_MONEYNESS[kk]:.0%}"
            detail = f"bad quote {spike * 100:+.1f} vol pts"
        elif kind == "curve_pillar_error":
            k_pil = int(rng.integers(3, len(CURVE_PILLARS)))
            err = float(rng.choice([-1.0, 1.0]) * rng.uniform(5e-4, 25e-4))
            fo_states[day] = mkt.with_curve(mkt.curve.bumped_pillar(k_pil, err))
            target, detail = f"EUR zero {CURVE_PILLARS[k_pil]}y", f"wrong quote {err * 1e4:+.1f} bp"
        elif kind == "missing_trade":
            i = int(rng.integers(len(book)))
            fo_q[day, i] = 0.0
            target, detail = book.trades[i].trade_id, "trade missing from FO position feed"
        elif kind == "quantity_error":
            i = int(rng.integers(len(book)))
            factor = float(rng.choice([-1.0, 2.0, 0.5, 10.0]))
            fo_q[day, i] = base_q[i] * factor
            target, detail = book.trades[i].trade_id, f"quantity x {factor:g}"
        else:  # pragma: no cover - guarded by config
            raise ValueError(kind)
        incidents.append(Incident(k + 1, day, kind, target, detail))

    labels = pd.DataFrame(
        {
            "is_incident_day": np.zeros(n_days, dtype=bool),
            "is_reversal_day": np.zeros(n_days, dtype=bool),
            "is_market_event": np.zeros(n_days, dtype=bool),
            "incident_type": [""] * n_days,
            "incident_id": np.zeros(n_days, dtype=int),
        }
    )
    for inc in incidents:
        labels.loc[inc.day, ["is_incident_day", "incident_type", "incident_id"]] = [True, inc.type, inc.incident_id]
        labels.loc[inc.day + 1, ["is_reversal_day", "incident_type", "incident_id"]] = [
            True,
            inc.type,
            inc.incident_id,
        ]
    labels.loc[market_event_days, "is_market_event"] = True
    labels["label"] = labels["is_incident_day"] | labels["is_reversal_day"]
    return FrontOfficeFeed(states=fo_states, quantities=fo_q, incidents=incidents, labels=labels)
