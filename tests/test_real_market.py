"""Real-market loader, tested on a synthetic file with the LSEG export layout (no licensed data)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from pnl_explain.config import SimulationConfig
from pnl_explain.simulation.real_market import (
    OIS_TENORS,
    VSTOXX_SUB,
    bootstrap_ois_zero,
    load_lseg_compact,
    real_market_path,
)


def test_bootstrap_flat_par_curve():
    times, zeros = bootstrap_ois_zero({t: 3.0 for t in (0.25, 0.5, 1, 2, 5, 10, 30)})
    # a flat 3% annual par curve has DF(n) = 1.03^-n, i.e. zero = ln(1.03)
    assert np.allclose(zeros[times >= 1], math.log(1.03), atol=1e-12)
    assert zeros[times == 0.25][0] == pytest.approx(math.log(1 + 0.03 * 0.25) / 0.25)


def test_bootstrap_reprices_par_swaps():
    par = {1: 2.0, 2: 2.4, 5: 2.9, 10: 3.2, 30: 3.5}
    times, zeros = bootstrap_ois_zero(par)
    df = {int(t): math.exp(-z * t) for t, z in zip(times, zeros, strict=True) if t >= 1}
    for n in (2, 5, 10, 30):
        r = par[n] / 100
        assert r * sum(df[i] for i in range(1, n + 1)) + df[n] == pytest.approx(1.0, abs=1e-12)


@pytest.fixture
def fake_export(tmp_path):
    dates = pd.bdate_range("2020-01-01", periods=320)
    rng = np.random.default_rng(0)
    data = {
        ".STOXX50E": 3700 * np.exp(np.cumsum(0.01 * rng.standard_normal(len(dates)))),
        ".FCHI": 6000 * np.exp(np.cumsum(0.011 * rng.standard_normal(len(dates)))),
    }
    for ric, mat in VSTOXX_SUB.items():
        data[ric] = 18 + 2 * mat + rng.standard_normal(len(dates))
    for tenor, t in OIS_TENORS.items():
        data[f"EUREST{tenor}="] = 2.0 + 0.05 * t + 0.01 * rng.standard_normal(len(dates))
    df = pd.DataFrame(data, index=dates)
    df.iloc[5, 0] = np.nan  # an index holiday is dropped
    path = tmp_path / "compact.csv"
    df.rename_axis("date").to_csv(path)
    return path


def test_real_market_path_shapes_and_units(fake_export):
    df = load_lseg_compact(fake_export)
    assert len(df) == 319
    m = real_market_path(df, "2020-01-01", 250, SimulationConfig())
    assert len(m.states) == 250 and len(m.dates) == 250
    s0 = m.states[0]
    assert s0.spots["SX5E"] == pytest.approx(df[".STOXX50E"].iloc[0])
    assert 0.15 < s0.surfaces["SX5E"].atm_vols()[0] < 0.30  # VSTOXX points converted to decimals
    assert 0.015 < float(s0.curve.zero_rate(10.0)) < 0.03  # percent par rates converted to decimals
    with pytest.raises(ValueError):
        real_market_path(df, "2020-01-01", 400, SimulationConfig())


def test_spike_filter_fixes_an_isolated_print_and_keeps_real_stress():
    import pandas as pd

    from pnl_explain.simulation.real_market import clean_spikes

    idx = pd.bdate_range("2024-01-01", periods=120)
    rng = np.random.default_rng(0)
    base = 20 + np.cumsum(rng.normal(0, 0.1, 120))
    df = pd.DataFrame({".V6I1": base, ".V6I6": base + 1, ".V6I8": base + 2}, index=idx)
    df.iloc[80, 2] += 6.0  # bad print on the 24-month tenor only
    df.iloc[100:, :] += 8.0  # a genuine stress jump on every tenor (no reversal)
    out, fixes = clean_spikes(df)
    assert len(fixes) == 1 and fixes.iloc[0]["series"] == ".V6I8"
    assert abs(out.iloc[80, 2] - (df.iloc[79, 2] + df.iloc[81, 2]) / 2) < 1e-12
    assert np.allclose(out.iloc[100:].to_numpy(), df.iloc[100:].to_numpy())
