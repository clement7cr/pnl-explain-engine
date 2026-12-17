"""VaR / ES engine and its backtests."""

from __future__ import annotations

import numpy as np
import pytest

from pnl_explain.config import RunConfig, SimulationConfig
from pnl_explain.portfolio import generate_book
from pnl_explain.risk import compute_risk
from pnl_explain.risk.backtesting import acerbi_szekely_z2, christoffersen, kupiec, traffic_light
from pnl_explain.risk.var import (
    ewma_vol,
    factor_moves,
    filtered_moves,
    full_reval_pnl,
    taylor_pnl,
    var_es,
    var_series,
)
from pnl_explain.simulation import simulate_market


def test_var_es_on_a_known_sample():
    v, es = var_es(np.arange(1000, dtype=float) - 999.0, 0.99)  # 1000 scenarios -999 .. 0
    assert v == pytest.approx(999.0 - 9.99, abs=1e-9)  # 1% quantile, linear interpolation
    # ES 99% = mean of the 10 worst: -999 .. -990
    assert es == pytest.approx(np.mean(np.arange(990, 1000)))


def test_basel_traffic_light_matches_the_published_table():
    zones = [traffic_light(k) for k in range(12)]
    assert zones == ["green"] * 5 + ["yellow"] * 5 + ["red"] * 2


def test_kupiec_and_christoffersen():
    lr, p = kupiec(7, 250, 0.01)
    assert lr == pytest.approx(5.497, abs=1e-3) and p < 0.05  # worked example of the README
    assert kupiec(2, 250, 0.01)[1] > 0.5
    clustered = np.zeros(250, int)
    clustered[[100, 101, 102, 103]] = 1
    spread = np.zeros(250, int)
    spread[[20, 80, 140, 200]] = 1
    assert christoffersen(clustered)[1] < 0.01 < christoffersen(spread)[1]


def test_z2_is_zero_when_the_tail_matches_the_es():
    rng = np.random.default_rng(0)
    pnl = rng.standard_normal(200_000)
    var, es = 1.959964, 2.337803  # 97.5% VaR and ES of a standard normal
    z = acerbi_szekely_z2(pnl, np.full_like(pnl, var), np.full_like(pnl, es))
    assert abs(z) < 0.03
    assert acerbi_szekely_z2(1.5 * pnl, np.full_like(pnl, var), np.full_like(pnl, es)) < -0.7


@pytest.fixture(scope="module")
def small_world():
    cfg = RunConfig(seed=3, simulation=SimulationConfig(n_days=60, n_market_events=0))
    market = simulate_market(cfg.simulation, np.random.default_rng(3))
    book = generate_book(cfg.book, cfg.simulation, market.states[0], np.random.default_rng(3))
    return book, market.states, compute_risk(book, market.states)


def test_taylor_scenarios_match_full_revaluation_for_small_moves(small_world):
    book, states, cube = small_world
    moves = factor_moves(states)
    q = np.array([t.quantity for t in book.trades])
    d, idx = 40, np.arange(21, 41)
    small = moves.from_stacked(moves.stacked() * 0.2)  # small moves: the Taylor expansion is accurate
    full = full_reval_pnl(book, q, states[d], cube.price[d], small, idx).sum(axis=1)
    tay = taylor_pnl(cube, d, q, states[d].spots, small, idx).sum(axis=1)
    scale = np.abs(full).max()
    assert np.max(np.abs(full - tay)) < 0.03 * scale


def test_zero_move_scenario_is_one_day_of_carry(small_world):
    book, states, cube = small_world
    moves = factor_moves(states)
    q = np.array([t.quantity for t in book.trades])
    flat = moves.from_stacked(np.zeros_like(moves.stacked()))
    d = 30
    full = full_reval_pnl(book, q, states[d], cube.price[d], flat, np.array([5]))
    assert full.sum() == pytest.approx((cube.theta[d] * q).sum(), rel=1e-6, abs=1e-3)


def test_filtered_moves_rescale_to_todays_volatility():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((400, 3)) * 0.01
    x[300:] *= 3.0  # volatility triples in the last 100 days
    sig = ewma_vol(x)
    assert sig[400, 0] > 2.0 * sig[250, 0]

    class M:  # minimal stand-in with the FactorMoves stacking interface
        def __init__(self, a):
            self.a = a

        def stacked(self):
            return self.a

        def from_stacked(self, b):
            return M(b)

    out = filtered_moves(M(x), 399, np.arange(150, 300), sig).a
    assert np.std(out[:, 0]) > 2.0 * np.std(x[150:300, 0])


def test_var_series_is_causal(small_world):
    """The VaR of day d must not change when the market after d changes."""
    book, states, cube = small_world
    a = var_series(book, cube, states, ["EQD", "RATES"], window=20, models=("hs_taylor",))
    b = var_series(book, cube, states[:45], ["EQD", "RATES"], window=20, models=("hs_taylor",))
    a = a[a.day <= 43].reset_index(drop=True)
    np.testing.assert_allclose(a[["var99", "es975"]].to_numpy(), b[["var99", "es975"]].to_numpy())
