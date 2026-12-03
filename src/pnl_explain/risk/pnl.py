"""Full-revaluation (hypothetical) PnL.

HPL_d = sum_i [ q_i(d) * V_i(market_d) - q_i(d-1) * V_i(market_{d-1}) + q_i(d-1) * cash_i(d) ]

``q(d)`` and ``market_d`` are the positions and market data *as seen by the system that
produces the PnL*. On a clean day they equal the risk system's; on an incident day the
front-office feed is corrupted, which is exactly what the explain process must catch.
"""

from __future__ import annotations

import numpy as np


def hypothetical_pnl(prices: np.ndarray, cash: np.ndarray, quantities: np.ndarray) -> np.ndarray:
    """Per-trade HPL in EUR, shape (D, N); row 0 is zero.

    prices      (D, N) unit prices
    cash        (D, N) unit cash received between d-1 and d
    quantities  (D, N) positions per day, or (N,) for a static book
    """
    q = np.asarray(quantities, dtype=float)
    if q.ndim == 1:
        q = np.broadcast_to(q, prices.shape)
    value = q * prices
    out = np.zeros_like(prices)
    out[1:] = value[1:] - value[:-1] + q[:-1] * cash[1:]
    return out
