"""Weight of Evidence and Information Value.

Convention (risk-positive):
    WoE_b = ln( (Bad_b / Bad_total) / (Good_b / Good_total) )
    IV    = sum_b (Bad_b/Bad_total - Good_b/Good_total) * WoE_b     (always >= 0)
Positive WoE = the bin carries more risk than average; a positive logistic coefficient on a WoE
feature therefore increases PD. Zero cells are replaced by `smoothing` (default 0.5) so WoE/IV stay finite.
Everything is fitted on the training rows passed to `fit` only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from crip.features.binning import CategoricalBinner, fit_binner


def woe_table(labels: pd.Series, y: np.ndarray, smoothing: float = 0.5) -> tuple[pd.DataFrame, float]:
    y = np.asarray(y).astype(int)
    tbl = pd.DataFrame({"bin": np.asarray(labels, dtype=object), "y": y}).groupby("bin", sort=False)["y"]
    out = tbl.agg(count="size", bad="sum").reset_index()
    out["good"] = out["count"] - out["bad"]
    out["bad_rate"] = out["bad"] / out["count"]
    b = np.where(out["bad"] <= 0, smoothing, out["bad"])
    g = np.where(out["good"] <= 0, smoothing, out["good"])
    out["woe"] = np.log((b / b.sum()) / (g / g.sum()))
    out["iv"] = (b / b.sum() - g / g.sum()) * out["woe"]
    return out, float(out["iv"].sum())


class WoEEncoder:
    """Bins each feature on the training data and maps bins to WoE values."""

    def __init__(self, binner: str = "optimal", max_bins: int = 8, min_share: float = 0.05,
                 smoothing: float = 0.5, seed: int = 42, columns: list[str] | None = None):
        self.binner = binner
        self.max_bins = max_bins
        self.min_share = min_share
        self.smoothing = smoothing
        self.seed = seed
        self.columns = columns

    def fit(self, X: pd.DataFrame, y) -> "WoEEncoder":
        y = np.asarray(y)
        cols = [c for c in (self.columns or list(X.columns)) if c in X.columns]
        self.feature_names_ = cols
        self.iv_ = {}
        self.binners_ = {}
        self.maps_ = {}
        self.tables_ = {}
        for col in cols:
            x = X[col]
            if pd.api.types.is_numeric_dtype(x) and not pd.api.types.is_bool_dtype(x):
                b = fit_binner(self.binner, x, y, n_bins=self.max_bins, seed=self.seed,
                               min_bin_share=self.min_share, smoothing=self.smoothing)
            else:
                b = CategoricalBinner().fit(x)
            labels = b.transform(x)
            tbl, iv = woe_table(labels, y, self.smoothing)
            self.binners_[col] = b
            self.tables_[col] = tbl
            self.maps_[col] = dict(zip(tbl["bin"], tbl["woe"]))
            self.iv_[col] = iv
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in self.feature_names_:
            labels = self.binners_[col].transform(X[col])
            out[col] = labels.map(self.maps_[col]).astype(float).fillna(0.0).to_numpy()
        return pd.DataFrame(out, index=X.index)

    def fit_transform(self, X: pd.DataFrame, y) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def iv(self) -> pd.Series:
        return pd.Series(self.iv_, name="iv").sort_values(ascending=False)

    def summary(self) -> pd.DataFrame:
        rows = []
        for col, tbl in self.tables_.items():
            rows.append({"feature": col, "iv": self.iv_[col], "bins": len(tbl),
                         "binner": getattr(self.binners_[col], "method_", "categorical"),
                         "min_bin_share": float(tbl["count"].min() / tbl["count"].sum())})
        return pd.DataFrame(rows).sort_values("iv", ascending=False).reset_index(drop=True)
