"""Walk-forward (expanding-window) scoring: no information from the future, ever.

Days [0, initial_train) are the first training set. Then, every ``refit_every`` days:

1. train on all *past* days, except incidents already confirmed by analysts
   (in production a flagged break is investigated and removed from the history);
2. calibrate the alarm threshold on *out-of-fold* scores of the training days
   (blocked 5-fold split inside the past window), because in-sample scores are too
   optimistic and would produce too many alarms out-of-sample;
3. score the next ``refit_every`` days with the model fitted on the whole training window.

A shuffled K-fold, as in a generic ML course, would leak future volatility regimes into
the training set and overstate performance.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from .detectors import Detector


def _oof_scores(factory: Callable[[], Detector], x_train: pd.DataFrame, n_blocks: int = 5) -> np.ndarray:
    n = len(x_train)
    edges = np.linspace(0, n, n_blocks + 1).astype(int)
    oof = np.empty(n)
    for b in range(n_blocks):
        lo, hi = edges[b], edges[b + 1]
        mask = np.ones(n, dtype=bool)
        mask[lo:hi] = False
        model = factory().fit(x_train.iloc[mask])
        oof[lo:hi] = model.score(x_train.iloc[lo:hi])
    return oof


def walk_forward_scores(
    factory: Callable[[], Detector],
    features: pd.DataFrame,
    confirmed_incident: np.ndarray,
    initial_train: int,
    refit_every: int,
    alarm_quantile: float,
) -> pd.DataFrame:
    """Return a frame indexed like ``features`` with columns score, threshold, ratio.

    ``ratio = score / threshold`` is comparable across refits; ``ratio > 1`` is an alarm.
    Days before ``initial_train`` are NaN (no model yet).
    """
    n = len(features)
    out = pd.DataFrame(np.nan, index=features.index, columns=["score", "threshold", "ratio"])
    for start in range(initial_train, n, refit_every):
        stop = min(start + refit_every, n)
        train_mask = np.zeros(n, dtype=bool)
        train_mask[1:start] = True  # day 0 has no PnL
        train_mask &= ~confirmed_incident
        x_train = features.iloc[train_mask]
        threshold = float(np.quantile(_oof_scores(factory, x_train), alarm_quantile))
        model = factory().fit(x_train)
        scores = model.score(features.iloc[start:stop])
        out.iloc[start:stop, 0] = scores
        out.iloc[start:stop, 1] = threshold
        out.iloc[start:stop, 2] = scores / threshold
    return out
