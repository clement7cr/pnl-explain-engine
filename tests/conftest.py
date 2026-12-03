from __future__ import annotations

import numpy as np
import pytest

from pnl_explain.config import CURVE_PILLARS, VOL_EXPIRIES, VOL_MONEYNESS
from pnl_explain.market import MarketState, VolSurface, ZeroCurve


@pytest.fixture
def flat_market() -> MarketState:
    """Flat 3% curve, flat 20% vol, one index at 5000 with a 2% dividend yield."""
    curve = ZeroCurve(np.array(CURVE_PILLARS), np.full(len(CURVE_PILLARS), 0.03))
    surface = VolSurface(
        np.array(VOL_EXPIRIES), np.array(VOL_MONEYNESS), np.full((len(VOL_EXPIRIES), len(VOL_MONEYNESS)), 0.20)
    )
    return MarketState(
        day=0,
        time=0.0,
        spots={"IDX": 5000.0},
        dividend_yields={"IDX": 0.02},
        curve=curve,
        surfaces={"IDX": surface},
    )
