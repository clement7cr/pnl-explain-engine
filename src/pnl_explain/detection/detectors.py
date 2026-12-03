"""Anomaly detectors with a common ``fit`` / ``score`` interface (higher score = stranger).

=========================  ===========================================================
RuleBased                  what most desks do today: |unexplained| above k robust sigmas
RobustMahalanobis          multivariate distance with a robust (MCD) covariance
PCAReconstruction          error when projecting the day on the main components
GaussianMixtureDensity     negative log-likelihood under a Gaussian mixture (BIC choice)
IsolationForestDetector    tree-based isolation depth
MarketConditioned          unexplained PnL *conditional on market moves*: robust
                           regression on Taylor-remainder features, then a robust
                           Mahalanobis distance on the residuals
=========================  ===========================================================
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd
from sklearn.covariance import MinCovDet
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler


def _robust_scale(x: np.ndarray) -> np.ndarray:
    """1.4826 * MAD: a standard deviation estimate that ignores outliers."""
    med = np.median(x, axis=0)
    mad = np.median(np.abs(x - med), axis=0)
    return np.where(mad > 0, 1.4826 * mad, np.std(x, axis=0) + 1e-12)


class Detector(ABC):
    name: str = "detector"

    def __init__(self, pnl_cols: list[str], market_cols: list[str], unexplained_cols: list[str], seed: int = 0):
        self.pnl_cols = pnl_cols
        self.market_cols = market_cols
        self.unexplained_cols = unexplained_cols
        self.seed = seed

    @property
    def columns(self) -> list[str]:
        return self.pnl_cols + self.market_cols

    @abstractmethod
    def fit(self, x: pd.DataFrame) -> Detector: ...

    @abstractmethod
    def score(self, x: pd.DataFrame) -> np.ndarray: ...


class RuleBased(Detector):
    name = "Rule-based threshold"

    def fit(self, x: pd.DataFrame) -> RuleBased:
        u = x[self.unexplained_cols].to_numpy()
        self.center_ = np.median(u, axis=0)
        self.scale_ = _robust_scale(u)
        return self

    def score(self, x: pd.DataFrame) -> np.ndarray:
        u = x[self.unexplained_cols].to_numpy()
        return np.max(np.abs(u - self.center_) / self.scale_, axis=1)


class _ScaledDetector(Detector):
    """Base class for detectors working on robust-scaled joint features."""

    def _fit_scaler(self, x: pd.DataFrame) -> np.ndarray:
        self.scaler_ = RobustScaler(quantile_range=(10.0, 90.0)).fit(x[self.columns].to_numpy())
        return self._transform(x)

    def _transform(self, x: pd.DataFrame) -> np.ndarray:
        # same tail compression as the market-conditioned detector, for a fair comparison
        z = self.scaler_.transform(x[self.columns].to_numpy())
        return np.sign(z) * np.log1p(np.abs(z))


class RobustMahalanobis(_ScaledDetector):
    name = "Robust Mahalanobis (MCD)"

    def fit(self, x: pd.DataFrame) -> RobustMahalanobis:
        z = self._fit_scaler(x)
        self.mcd_ = MinCovDet(random_state=self.seed, support_fraction=0.9).fit(z)
        return self

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return self.mcd_.mahalanobis(self._transform(x))


class PCAReconstruction(_ScaledDetector):
    name = "PCA reconstruction error"

    def fit(self, x: pd.DataFrame) -> PCAReconstruction:
        z = self._fit_scaler(x)
        self.pca_ = PCA(n_components=0.90, random_state=self.seed).fit(z)
        return self

    def score(self, x: pd.DataFrame) -> np.ndarray:
        z = self._transform(x)
        recon = self.pca_.inverse_transform(self.pca_.transform(z))
        return np.sum((z - recon) ** 2, axis=1)


class GaussianMixtureDensity(_ScaledDetector):
    name = "Gaussian mixture density"

    def fit(self, x: pd.DataFrame) -> GaussianMixtureDensity:
        z = self._fit_scaler(x)
        best, best_bic = None, np.inf
        for k in (1, 2, 3):
            gmm = GaussianMixture(k, covariance_type="full", reg_covar=1e-2, random_state=self.seed).fit(z)
            bic = gmm.bic(z)
            if bic < best_bic:
                best, best_bic = gmm, bic
        self.gmm_ = best
        return self

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return -self.gmm_.score_samples(self._transform(x))


class IsolationForestDetector(_ScaledDetector):
    name = "Isolation Forest"

    def fit(self, x: pd.DataFrame) -> IsolationForestDetector:
        z = self._fit_scaler(x)
        self.forest_ = IsolationForest(n_estimators=200, random_state=self.seed).fit(z)
        return self

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return -self.forest_.score_samples(self._transform(x))


class MarketConditioned(Detector):
    """Is today's unexplained PnL abnormal *given* today's market moves?

    Step 1 - mean model: for each desk, a Huber (outlier-robust) regression predicts the
             unexplained PnL from the Taylor-remainder market features
             (dS^2, dS^3, vanna, skew, curve shape...).
    Step 2 - scale model: a ridge regression of log|residual| on |market features| predicts
             how large the residual *should* be today (big market day -> big residual is
             normal). Residuals are divided by this predicted scale.
    Step 3 - the standardised residual vector across desks is scored with a robust (MCD)
             Mahalanobis distance.

    Without step 2, and under a Gaussian model, the score is exactly the conditional
    Mahalanobis distance of the PnL block given the market block
    (see docs/METHODOLOGY_FR.md, section 6).
    """

    name = "Market-conditioned (ours)"
    mean_alpha: float = 10.0  # L2 penalty of the Huber mean model
    scale_alpha: float = 10.0  # L2 penalty of the ridge scale model
    scale_cap_margin: float = 0.5  # max extrapolation of log-scale above the training range

    def _market(self, x: pd.DataFrame) -> np.ndarray:
        """Robust-scaled market features, tails compressed with sign(z) * log(1 + |z|).

        Market moves have very fat tails (kurtosis > 100 for dS^3): without compression a
        linear model extrapolates wildly on crash days and the exp() of the scale model
        explodes.
        """
        z = self.scaler_.transform(x[self.market_cols].to_numpy())
        return np.sign(z) * np.log1p(np.abs(z))

    def fit(self, x: pd.DataFrame) -> MarketConditioned:
        self.scaler_ = RobustScaler(quantile_range=(10.0, 90.0)).fit(x[self.market_cols].to_numpy())
        zm = self._market(x)
        u = x[self.unexplained_cols].to_numpy()
        self.u_scale_ = _robust_scale(u)
        self.mean_models_, self.scale_models_, self.log_scale_range_ = [], [], []
        std_resid = np.empty_like(u)
        for c in range(u.shape[1]):
            target = u[:, c] / self.u_scale_[c]
            mean_model = HuberRegressor(epsilon=1.35, alpha=self.mean_alpha, max_iter=5000).fit(zm, target)
            resid = target - mean_model.predict(zm)
            scale_model = Ridge(alpha=self.scale_alpha).fit(np.abs(zm), np.log(np.abs(resid) + 0.05))
            log_scale = scale_model.predict(np.abs(zm))
            self.mean_models_.append(mean_model)
            self.scale_models_.append(scale_model)
            self.log_scale_range_.append((float(log_scale.min()), float(log_scale.max())))
            std_resid[:, c] = resid / np.exp(log_scale)
        self.resid_scale_ = _robust_scale(std_resid)
        self.mcd_ = MinCovDet(random_state=self.seed, support_fraction=0.9).fit(std_resid / self.resid_scale_)
        return self

    def residuals(self, x: pd.DataFrame) -> np.ndarray:
        """Standardised residuals: (unexplained - expected) / expected size, per desk."""
        zm = self._market(x)
        u = x[self.unexplained_cols].to_numpy() / self.u_scale_
        out = np.empty_like(u)
        for c, (mm, sm) in enumerate(zip(self.mean_models_, self.scale_models_, strict=False)):
            lo, hi = self.log_scale_range_[c]
            log_scale = np.clip(sm.predict(np.abs(zm)), lo, hi + self.scale_cap_margin)
            out[:, c] = (u[:, c] - mm.predict(zm)) / np.exp(log_scale)
        return out / self.resid_scale_

    def score(self, x: pd.DataFrame) -> np.ndarray:
        return self.mcd_.mahalanobis(self.residuals(x))


ALL_DETECTORS: tuple[type[Detector], ...] = (
    RuleBased,
    RobustMahalanobis,
    PCAReconstruction,
    GaussianMixtureDensity,
    IsolationForestDetector,
    MarketConditioned,
)
