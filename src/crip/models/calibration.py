"""Probability calibration diagnostics and calibration methods (Platt / sigmoid, isotonic)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss

EPS = 1e-6


def _clip(p) -> np.ndarray:
    return np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)


def brier(y, p) -> float:
    return float(brier_score_loss(np.asarray(y), _clip(p)))


def logloss(y, p) -> float:
    return float(log_loss(np.asarray(y), _clip(p), labels=[0, 1]))


def calibration_curve_data(y, p, n_bins: int = 10) -> pd.DataFrame:
    """Quantile-binned calibration curve: mean forecast vs observed default rate per bin."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        edges = np.array([p.min() - 1e-9, p.max() + 1e-9])
    bins = np.clip(np.searchsorted(edges[1:-1], p, side="right"), 0, len(edges) - 2)
    df = pd.DataFrame({"bin": bins, "y": y, "p": p})
    out = df.groupby("bin").agg(count=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean")).reset_index()
    out["gap"] = out["observed"] - out["mean_predicted"]
    return out


def expected_calibration_error(y, p, n_bins: int = 10) -> float:
    tbl = calibration_curve_data(y, p, n_bins)
    return float((tbl["count"] / tbl["count"].sum() * tbl["gap"].abs()).sum())


def calibration_intercept_slope(y, p) -> dict:
    """Fit y ~ a + b * logit(p) by logistic MLE. Perfect calibration: a = 0, b = 1.
    Also returns calibration-in-the-large (a with b fixed to 1) solves mean(expit(a + logit(p))) = mean(y)."""
    y = np.asarray(y, dtype=int)
    z = logit(_clip(p))
    lr = LogisticRegression(alpha=1e-6, max_iter=1000, solver="lbfgs").fit(z.reshape(-1, 1), y)
    slope = float(lr.coef_[0, 0])
    intercept = float(lr.intercept_[0])
    citl = float(brentq(lambda a: expit(z + a).mean() - y.mean(), -60, 60))
    return {"intercept": intercept, "slope": slope, "calibration_in_the_large": citl}


class Calibrator:
    """Wrap a calibrated probability mapping fitted on a calibration set (never the test set)."""

    def __init__(self, method: str = "sigmoid"):
        if method not in ("sigmoid", "isotonic"):
            raise ValueError("method must be 'sigmoid' (Platt) or 'isotonic'")
        self.method = method

    def fit(self, p, y) -> "Calibrator":
        p = np.asarray(p, dtype=float)
        y = np.asarray(y, dtype=int)
        if self.method == "sigmoid":
            z = logit(_clip(p)).reshape(-1, 1)
            self.model_ = LogisticRegression(alpha=1e-6, max_iter=1000).fit(z, y)
            self.slope_ = float(self.model_.coef_[0, 0])
            self.intercept_ = float(self.model_.intercept_[0])
        else:
            self.model_ = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)
        return self

    def transform(self, p) -> np.ndarray:
        p = np.asarray(p, dtype=float)
        if self.method == "sigmoid":
            return self.model_.predict_proba(logit(_clip(p)).reshape(-1, 1))[:, 1]
        return np.asarray(self.model_.predict(p), dtype=float)
