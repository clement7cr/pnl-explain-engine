"""PnL explain: Taylor accuracy, consistency between full reval and explain."""

from __future__ import annotations

import numpy as np
import pytest

from pnl_explain.config import ONE_DAY
from pnl_explain.instruments import EuropeanOption, FixedRateBond
from pnl_explain.portfolio import Book, Trade
from pnl_explain.risk import cash_matrix, compute_risk, explain_pnl, hypothetical_pnl, market_moves


def _two_day_path(market, spot_move=0.0, vol_move=0.0, rate_move=0.0):
    nxt = market.with_time(market.time + ONE_DAY)
    nxt = nxt.with_spot("IDX", market.spots["IDX"] * (1 + spot_move))
    nxt = nxt.with_surface("IDX", market.surfaces["IDX"].bumped_parallel(vol_move))
    nxt = nxt.with_curve(market.curve.bumped_parallel(rate_move))
    return [market, nxt]


def _book():
    return Book(
        [
            Trade("OPT", EuropeanOption("IDX", 5100.0, 1.5, True, 10.0), 1000.0),
            Trade("PUT", EuropeanOption("IDX", 4600.0, 0.8, False, 10.0), -700.0),
            Trade("BOND", FixedRateBond(7.4, 0.035), 20e6),
        ]
    )


def _unexplained(path, book):
    cube = compute_risk(book, path)
    q = np.array([t.quantity for t in book.trades])
    hpl = hypothetical_pnl(cube.price, cash_matrix(book, path), q)
    ex = explain_pnl(cube, market_moves(path), q)
    return hpl[1], ex.total[1]


def test_theta_only_day_is_fully_explained(flat_market):
    hpl, rtpl = _unexplained(_two_day_path(flat_market), _book())
    np.testing.assert_allclose(hpl, rtpl, atol=1e-6)


@pytest.mark.parametrize("spot_move", [0.002, -0.005])
def test_small_moves_are_explained_to_second_order(flat_market, spot_move):
    path = _two_day_path(flat_market, spot_move=spot_move, vol_move=0.002, rate_move=2e-4)
    hpl, rtpl = _unexplained(path, _book())
    total_hpl, total_un = hpl.sum(), (hpl - rtpl).sum()
    assert abs(total_un) < 0.01 * abs(total_hpl)


def test_unexplained_grows_like_third_power_of_the_move(flat_market):
    """Delta-gamma explain leaves an O(dS^3) remainder: doubling the move ~ x8 unexplained."""
    book = Book([Trade("OPT", EuropeanOption("IDX", 5000.0, 0.5, True, 10.0), 1000.0)])
    un = []
    for move in (0.02, 0.04):
        hpl, rtpl = _unexplained(_two_day_path(flat_market, spot_move=move), book)
        un.append(abs(hpl.sum() - rtpl.sum()))
    assert 5.0 < un[1] / un[0] < 11.0


def test_explain_levels_are_nested(flat_market):
    path = _two_day_path(flat_market, spot_move=-0.03, vol_move=0.03, rate_move=-5e-4)
    book = _book()
    cube = compute_risk(book, path)
    q = np.array([t.quantity for t in book.trades])
    hpl = hypothetical_pnl(cube.price, cash_matrix(book, path), q)[1].sum()
    ex = explain_pnl(cube, market_moves(path), q)
    un = {lvl: abs(hpl - ex.level(lvl)[1].sum()) for lvl in ("L1_delta", "L2_gamma", "L5_cross")}
    assert un["L5_cross"] < un["L2_gamma"] < un["L1_delta"]
