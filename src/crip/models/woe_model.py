"""Traditional credit scorecard model: WoE bins -> logistic regression (log-odds linear in WoE)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from crip.features.woe import WoEEncoder


class WoEScorecardModel(BaseEstimator, ClassifierMixin):
    def __init__(self, C: float = 1.0, max_bins: int = 8, min_share: float = 0.05, binner: str = "optimal",
                 seed: int = 42, columns: list[str] | None = None, class_weight: str | None = None,
                 min_iv: float = 0.01, max_corr: float = 0.85, enforce_positive_coef: bool = True):
        self.C = C
        self.max_bins = max_bins
        self.min_share = min_share
        self.binner = binner
        self.seed = seed
        self.columns = columns
        self.class_weight = class_weight
        self.min_iv = min_iv
        self.max_corr = max_corr
        self.enforce_positive_coef = enforce_positive_coef

    def _select_features(self, Z: pd.DataFrame) -> list[str]:
        cols = list(self.columns_)
        if len(cols) <= 5:
            return cols
        ordered = sorted(cols, key=lambda c: -self.encoder_.iv_.get(c, 0.0))
        kept = [c for c in ordered if self.encoder_.iv_.get(c, 0.0) >= self.min_iv]
        if len(kept) < 5:
            kept = ordered[:5]
        # Greedy WoE correlation filter ordered by descending IV (eliminates exact/near collinear pairs)
        if self.max_corr < 1.0 and len(kept) > 1:
            corr = Z[kept].corr().abs()
            pruned: list[str] = []
            for c in kept:
                if all(not np.isfinite(corr.loc[c, p]) or corr.loc[c, p] <= self.max_corr for p in pruned):
                    pruned.append(c)
            kept = pruned or kept[:1]
        return kept

    def fit(self, X: pd.DataFrame, y):
        self.columns_ = list(self.columns) if self.columns is not None else list(X.columns)
        self.encoder_ = WoEEncoder(binner=self.binner, max_bins=self.max_bins, min_share=self.min_share,
                                   seed=self.seed, columns=self.columns_).fit(X, y)
        Z_all = self.encoder_.transform(X)
        selected = self._select_features(Z_all)
        clf = LogisticRegression(alpha=1.0 / self.C, max_iter=5000, solver="lbfgs", class_weight=self.class_weight)
        clf.fit(Z_all[selected], y)
        if self.enforce_positive_coef and len(selected) > 1:
            while len(selected) > 1 and float(np.min(clf.coef_[0])) < 0.0:
                worst = int(np.argmin(clf.coef_[0]))
                selected.pop(worst)
                clf = LogisticRegression(alpha=1.0 / self.C, max_iter=5000, solver="lbfgs",
                                         class_weight=self.class_weight)
                clf.fit(Z_all[selected], y)
        self.selected_features_ = selected
        self.clf_ = clf
        self.classes_ = self.clf_.classes_
        self.coef_table_ = pd.DataFrame({
            "feature": self.selected_features_,
            "coefficient": self.clf_.coef_[0],
            "iv": [self.encoder_.iv_[c] for c in self.selected_features_],
        }).sort_values("iv", ascending=False).reset_index(drop=True)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for col in self.selected_features_:
            labels = self.encoder_.binners_[col].transform(X[col])
            out[col] = labels.map(self.encoder_.maps_[col]).astype(float).fillna(0.0).to_numpy()
        return pd.DataFrame(out, index=X.index)

    def decision_function(self, X: pd.DataFrame) -> np.ndarray:
        return self.clf_.decision_function(self.transform(X))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.clf_.predict_proba(self.transform(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def score_points(self, X: pd.DataFrame, base_score: float = 600.0, pdo: float = 20.0,
                     base_odds: float = 50.0) -> pd.DataFrame:
        """Per-feature point contributions plus base_points so rows sum to total score."""
        factor = pdo / np.log(2)
        offset = base_score - factor * np.log(base_odds)
        Z = self.transform(X)
        w = self.clf_.coef_[0]
        contrib = -(Z.to_numpy() * w) * factor  # higher = more points = safer
        df = pd.DataFrame(contrib, columns=self.selected_features_, index=X.index)
        df.insert(0, "base_points", offset - factor * float(self.clf_.intercept_[0]))
        return df
