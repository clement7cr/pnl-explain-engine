"""Detectors, walk-forward discipline, PLA zones, incident injection."""

from __future__ import annotations

from functools import partial

import numpy as np
import pandas as pd
import pytest

from pnl_explain.detection import (
    MarketConditioned,
    RobustMahalanobis,
    RuleBased,
    evaluate_detector,
    walk_forward_scores,
)
from pnl_explain.pla import pla_test, pla_zone


def _synthetic(n=400, seed=0, market_driven=True):
    """Unexplained = f(market) + noise, plus planted breaks on known days.

    With ``market_driven`` the unexplained has a market-driven, heteroskedastic component
    (like a Taylor remainder); without it, it is plain Gaussian noise.
    """
    rng = np.random.default_rng(seed)
    m = rng.standard_t(4, size=(n, 3))
    if market_driven:
        u = 2.0 * m[:, 0] ** 2 * np.sign(m[:, 0]) + 0.5 * rng.standard_normal(n) * (1 + np.abs(m[:, 1]))
    else:
        u = rng.standard_normal(n)
    breaks = np.zeros(n, dtype=bool)
    days = rng.choice(np.arange(150, n), 15, replace=False)
    breaks[days] = True
    u[days] += rng.choice([-1, 1], 15) * rng.uniform(8, 15, 15)
    x = pd.DataFrame({"D_unexplained": u, "D_hpl": u + m[:, 0], "m0": m[:, 0], "m1": m[:, 1], "m2": m[:, 2]})
    return x, breaks


@pytest.mark.parametrize("cls", [RuleBased, RobustMahalanobis, MarketConditioned])
def test_detectors_find_planted_breaks(cls):
    x, breaks = _synthetic(market_driven=False)
    det = cls(["D_unexplained", "D_hpl"], ["m0", "m1", "m2"], ["D_unexplained"], 0)
    det.fit(x.iloc[:150])
    scores = det.score(x.iloc[150:])
    top = np.argsort(scores)[::-1][:15]
    hit_rate = breaks[150:][top].mean()
    assert hit_rate >= 0.5


def test_market_conditioned_beats_rule_on_heteroskedastic_noise():
    x, breaks = _synthetic(seed=3)
    args = (["D_unexplained", "D_hpl"], ["m0", "m1", "m2"], ["D_unexplained"], 0)
    from sklearn.metrics import average_precision_score

    ap = {}
    for cls in (RuleBased, MarketConditioned):
        det = cls(*args).fit(x.iloc[:150])
        ap[cls.__name__] = average_precision_score(breaks[150:], det.score(x.iloc[150:]))
    assert ap["MarketConditioned"] > ap["RuleBased"]


def test_walk_forward_never_uses_future_days():
    x, breaks = _synthetic()
    seen_max_index = []

    class Spy(RuleBased):
        def fit(self, data):
            seen_max_index.append(int(data.index.max()))
            return super().fit(data)

    factory = partial(Spy, ["D_unexplained", "D_hpl"], ["m0"], ["D_unexplained"], 0)
    out = walk_forward_scores(factory, x, breaks, initial_train=150, refit_every=50, alarm_quantile=0.99)
    starts = list(range(150, len(x), 50))
    # each final fit (one per block, after the 5 out-of-fold fits) only saw days < block start
    final_fits = seen_max_index[5::6]
    assert all(m < s for m, s in zip(final_fits, starts, strict=False))
    assert out["ratio"].iloc[:150].isna().all()
    assert out["ratio"].iloc[150:].notna().all()


def test_evaluation_counts():
    labels = pd.DataFrame(
        {
            "label": [False, True, True, False, False],
            "is_incident_day": [False, True, False, False, False],
            "is_market_event": [False, False, False, True, False],
            "incident_type": ["", "x", "x", "", ""],
        }
    )
    ratio = pd.Series([0.5, 2.0, 0.5, 1.5, 0.2])
    m = evaluate_detector(ratio, labels, np.ones(5, dtype=bool))
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)
    assert m["incident_day_detection"] == 1.0
    assert m["alarms_on_market_events"] == 1
    assert m["false_alarm_rate_clean_days"] == 0.0


def test_pla_zones():
    assert pla_zone(0.95, 0.05) == "green"
    assert pla_zone(0.75, 0.05) == "amber"
    assert pla_zone(0.95, 0.10) == "amber"
    assert pla_zone(0.65, 0.05) == "red"
    assert pla_zone(0.95, 0.15) == "red"
    rng = np.random.default_rng(1)
    h = rng.standard_normal(250)
    assert pla_test(h, h).zone == "green"
    assert pla_test(h, rng.standard_normal(250)).zone == "red"
