"""End-to-end smoke test on a short horizon, plus incident-injection invariants."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pnl_explain.config import (
    BookConfig,
    DetectionConfig,
    IncidentConfig,
    RunConfig,
    SimulationConfig,
)
from pnl_explain.detection import MarketConditioned, RuleBased
from pnl_explain.pipeline import run_pipeline


@pytest.fixture(scope="module")
def small_run():
    cfg = RunConfig(
        seed=7,
        simulation=replace(SimulationConfig(), n_days=260, n_market_events=1),
        book=replace(BookConfig(), n_equity_options=12, n_bonds=4, n_swaps=4),
        incidents=replace(IncidentConfig(), n_incidents=20),
        detection=replace(DetectionConfig(), initial_train_days=120, refit_every=40),
        pla_window=120,
    )
    return run_pipeline(cfg, detectors=(RuleBased, MarketConditioned))


def test_simulation_is_reproducible():
    cfg = RunConfig(seed=3, simulation=replace(SimulationConfig(), n_days=30, n_market_events=0))
    a = run_pipeline(cfg, detectors=())
    b = run_pipeline(cfg, detectors=())
    np.testing.assert_array_equal(a.hpl_prod.to_numpy(), b.hpl_prod.to_numpy())


def test_clean_feed_is_well_explained(small_run):
    clean_un = small_run.hpl_clean - small_run.rtpl
    ratio = clean_un.iloc[1:].std() / small_run.hpl_clean.iloc[1:].std()
    assert (ratio < 0.25).all()


def test_incidents_only_break_the_front_office_pnl(small_run):
    diff = (small_run.hpl_prod - small_run.hpl_clean).abs().sum(axis=1).to_numpy()
    labels = small_run.fo.labels
    affected = labels["is_incident_day"] | labels["is_reversal_day"]
    assert np.all(diff[~affected.to_numpy()] < 1e-6)


def test_reversal_follows_incident(small_run):
    """A one-day FO error reverses the next day (official values are not restated)."""
    for inc in small_run.fo.incidents:
        d = inc.day
        brk = (small_run.hpl_prod - small_run.hpl_clean).iloc[d].sum()
        rev = (small_run.hpl_prod - small_run.hpl_clean).iloc[d + 1].sum()
        if abs(brk) > 1e3:
            assert rev == pytest.approx(-brk, rel=0.05, abs=5e3)


def test_outputs_have_expected_shape(small_run):
    assert set(small_run.metrics.index) == {RuleBased.name, MarketConditioned.name}
    assert small_run.pla["zone"].isin(["green", "amber", "red"]).all()
    assert len(small_run.explain_levels) == 5 * 2
