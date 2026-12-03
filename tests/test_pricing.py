"""Pricers: closed forms, no-arbitrage identities, bump-and-reprice vs analytical Greeks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from pnl_explain.instruments import EuropeanOption, FixedRateBond, IndexForward, InterestRateSwap
from pnl_explain.instruments.black_scholes import bs_delta, bs_gamma, bs_price, bs_vega
from pnl_explain.market import ZeroCurve, nelson_siegel


def test_black_scholes_reference_value():
    # Hull, Options Futures and Other Derivatives: S=42, K=40, r=10%, sigma=20%, T=0.5 -> 4.76
    assert bs_price(42, 40, 0.5, 0.10, 0.0, 0.20, True) == pytest.approx(4.759, abs=1e-3)
    assert bs_price(42, 40, 0.5, 0.10, 0.0, 0.20, False) == pytest.approx(0.8086, abs=1e-3)


@pytest.mark.parametrize("k", [80.0, 100.0, 125.0])
def test_put_call_parity(k):
    s, t, r, q, vol = 100.0, 1.3, 0.025, 0.01, 0.27
    call = bs_price(s, k, t, r, q, vol, True)
    put = bs_price(s, k, t, r, q, vol, False)
    assert call - put == pytest.approx(s * math.exp(-q * t) - k * math.exp(-r * t), abs=1e-10)


def test_expired_option_pays_intrinsic():
    assert bs_price(105, 100, 0.0, 0.03, 0.0, 0.2, True) == 5.0
    assert bs_price(105, 100, 0.0, 0.03, 0.0, 0.2, False) == 0.0


def test_bump_and_reprice_matches_analytical_greeks(flat_market):
    opt = EuropeanOption("IDX", strike=5200.0, maturity=1.0, is_call=True, multiplier=1.0)
    s, h = 5000.0, 50.0
    v0 = opt.price(flat_market)
    vu = opt.price(flat_market.with_spot("IDX", s + h))
    vd = opt.price(flat_market.with_spot("IDX", s - h))
    args = (s, 5200.0, 1.0, 0.03, 0.02, 0.20)
    assert (vu - vd) / (2 * h) == pytest.approx(bs_delta(*args, True), rel=1e-4)
    assert (vu - 2 * v0 + vd) / h**2 == pytest.approx(bs_gamma(*args), rel=1e-3)
    surf = flat_market.surfaces["IDX"]
    vv = opt.price(flat_market.with_surface("IDX", surf.bumped_parallel(0.01)))
    vw = opt.price(flat_market.with_surface("IDX", surf.bumped_parallel(-0.01)))
    assert (vv - vw) / 0.02 == pytest.approx(bs_vega(*args), rel=1e-3)


def test_forward_value_zero_at_fair_strike(flat_market):
    t = 2.0
    fair = 5000.0 * math.exp((0.03 - 0.02) * t)
    fwd = IndexForward("IDX", strike=fair, maturity=t, multiplier=1.0)
    assert fwd.price(flat_market) == pytest.approx(0.0, abs=1e-8)


def test_bond_price_flat_curve_closed_form(flat_market):
    bond = FixedRateBond(maturity=5.0, coupon=0.04)
    expected = sum(0.04 * math.exp(-0.03 * t) for t in range(1, 6)) + math.exp(-0.03 * 5)
    assert bond.price(flat_market) == pytest.approx(expected, abs=1e-12)


def test_bond_coupon_cash_offsets_price_drop(flat_market):
    """Crossing a coupon date: value drop is exactly compensated by the cash paid."""
    bond = FixedRateBond(maturity=3.0, coupon=0.05)
    before = flat_market.with_time(0.999)
    after = flat_market.with_time(1.001)
    pnl = bond.price(after) - bond.price(before) + bond.cashflow(0.999, 1.001)
    assert abs(pnl) < 1e-3  # only two days of carry


def test_swap_at_par_rate_is_worth_zero(flat_market):
    probe0 = InterestRateSwap(maturity=10.0, fixed_rate=0.0, receive_fixed=True).price(flat_market)
    probe1 = InterestRateSwap(maturity=10.0, fixed_rate=1.0, receive_fixed=True).price(flat_market)
    par = -probe0 / (probe1 - probe0)
    swap = InterestRateSwap(maturity=10.0, fixed_rate=par, receive_fixed=True)
    assert swap.price(flat_market) == pytest.approx(0.0, abs=1e-12)
    payer = InterestRateSwap(maturity=10.0, fixed_rate=par + 0.01, receive_fixed=False)
    assert payer.price(flat_market) < 0  # paying above par loses money


def test_key_rate_dv01_sums_to_parallel_dv01(flat_market):
    bond = FixedRateBond(maturity=12.3, coupon=0.03)
    curve = flat_market.curve
    key = sum(
        (bond.price(flat_market.with_curve(curve.bumped_pillar(k, 1e-4)))
         - bond.price(flat_market.with_curve(curve.bumped_pillar(k, -1e-4)))) / 2
        for k in range(len(curve.pillars))
    )
    par = (bond.price(flat_market.with_curve(curve.bumped_parallel(1e-4)))
           - bond.price(flat_market.with_curve(curve.bumped_parallel(-1e-4)))) / 2
    assert key == pytest.approx(par, rel=1e-6)
    assert par < 0  # long bond loses when rates rise


def test_curve_interpolation_and_nelson_siegel():
    curve = ZeroCurve(np.array([1.0, 2.0]), np.array([0.01, 0.03]))
    assert curve.zero_rate(1.5) == pytest.approx(0.02)
    assert curve.zero_rate(10.0) == pytest.approx(0.03)  # flat extrapolation
    assert curve.discount(0.0) == pytest.approx(1.0)
    # NS long end tends to beta0, short end to beta0 + beta1
    assert nelson_siegel(np.array([200.0]), 0.03, -0.01, 0.0, 2.0)[0] == pytest.approx(0.03, abs=2e-4)
    assert nelson_siegel(np.array([1e-6]), 0.03, -0.01, 0.0, 2.0)[0] == pytest.approx(0.02, abs=1e-6)
