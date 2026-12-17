"""FRTB IMA building blocks (MAR32.9, MAR33)."""

from __future__ import annotations

import numpy as np
import pytest

from pnl_explain import frtb_ima as ima
from pnl_explain.risk.var import FactorMoves


def test_liquidity_horizon_formula():
    # Q1 = every factor, Q2 = the 20-day factors: ES = sqrt(ES1^2 + (ES2 * sqrt((20 - 10) / 10))^2)
    assert ima.lh_adjusted_es([3.0, 4.0, 0, 0, 0]) == pytest.approx(5.0)
    # a 120-day factor alone: sqrt(1 + 1 + 2 + 2 + 6) times its ES
    assert ima.lh_adjusted_es([1.0] * 5) == pytest.approx(np.sqrt(1 + 1 + 2 + 2 + 6))


def test_subsets_follow_the_liquidity_horizons():
    assert ima.lh_subsets(None)[:2] == [{"equity_spot", "equity_vol", "rates"}, {"equity_vol"}]
    assert ima.lh_subsets(None)[2:] == [set(), set(), set()]
    assert ima.lh_subsets("equity")[:2] == [{"equity_spot", "equity_vol"}, {"equity_vol"}]
    assert ima.lh_subsets("interest_rate")[:2] == [{"rates"}, set()]


def test_backtesting_multiplier_table_of_mar32_9():
    m = [1.5 + ima.plus_factor(k) for k in range(12)]
    assert m == pytest.approx([1.5] * 5 + [1.70, 1.76, 1.83, 1.88, 1.92] + [2.0] * 2)


def test_ten_day_moves_and_subsets():
    rng = np.random.default_rng(0)
    n = 40
    mv = FactorMoves(["A"], rng.normal(0, 0.01, (n, 1)), rng.normal(0, 0.005, (n, 1, 3)), rng.normal(0, 1e-4, (n, 4)))
    mv.spot_ret[0], mv.d_atm[0], mv.d_rate[0] = 0, 0, 0
    m10 = ima.ten_day_moves(mv)
    level = np.cumprod(1 + mv.spot_ret[:, 0])
    assert m10.spot_ret[25, 0] == pytest.approx(level[25] / level[15] - 1)
    assert m10.d_rate[25] == pytest.approx(mv.d_rate[16:26].sum(axis=0))
    assert np.all(m10.spot_ret[:10] == 0)
    only_vol = ima.subset(m10, {"equity_vol"})
    assert np.all(only_vol.spot_ret == 0) and np.all(only_vol.d_rate == 0)
    assert np.array_equal(only_vol.d_atm, m10.d_atm)


def test_imcc_mixes_unconstrained_and_class_sums():
    rows = np.arange(400)
    rng = np.random.default_rng(1)
    eq, ir = rng.standard_normal(400) * 10, rng.standard_normal(400) * 3
    vol = 0.5 * eq
    pnl = {frozenset(b): v for b, v in {
        ("equity_spot", "equity_vol", "rates"): eq + ir,
        ("equity_spot", "equity_vol"): eq,
        ("equity_vol",): vol,
        ("rates",): ir,
    }.items()}
    sp = ima.ScenarioPnL(pnl, 0)
    r = ima.imcc(sp, rows)
    assert r["imcc"] == pytest.approx(0.5 * r["es_unconstrained"] + 0.5 * (r["es_equity"] + r["es_interest_rate"]))
    assert r["es_sum_of_classes"] >= r["es_unconstrained"] - 1e-9  # diversification across classes
