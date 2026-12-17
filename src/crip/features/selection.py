"""Feature selection helpers: mutual information, L1 logistic, correlation filter, stability of ranking."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from crip.features.engineering import feature_columns
from crip.features.stats_tests import correlation


def _numeric_matrix(X: pd.DataFrame, numeric: list[str] | None = None) -> tuple[pd.DataFrame, list[str]]:
    numeric = numeric or [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c]) and not pd.api.types.is_bool_dtype(X[c])]
    return X[numeric].astype(float).replace([np.inf, -np.inf], np.nan), list(numeric)


def mutual_information(X: pd.DataFrame, y, seed: int = 42, max_rows: int | None = 5000) -> pd.Series:
    """Mutual information (nats) between each numeric feature (median-imputed) and the binary target."""
    M, names = _numeric_matrix(X)
    imp = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(M)
    y = np.asarray(y)
    if max_rows and len(imp) > max_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(imp), max_rows, replace=False)
        imp, y = imp[idx], y[idx]
    mi = mutual_info_classif(imp, y, random_state=seed)
    return pd.Series(mi, index=names, name="mutual_information").sort_values(ascending=False)


def l1_selection(X: pd.DataFrame, y, alpha: float = 0.02, seed: int = 42) -> pd.Series:
    """L1-penalised logistic regression on standardised numeric features; returns |coefficients|."""
    M, names = _numeric_matrix(X)
    Z = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(M)
    Z = StandardScaler().fit_transform(Z)
    clf = LogisticRegression(alpha=alpha, l1_ratio=1.0, solver="newton-cd", max_iter=5000, random_state=seed)
    clf.fit(Z, np.asarray(y))
    return pd.Series(np.abs(clf.coef_[0]), index=names, name="l1_abs_coef").sort_values(ascending=False)


def correlation_filter(X: pd.DataFrame, threshold: float = 0.9) -> list[str]:
    """Drop (later) features whose |Pearson r| with an earlier feature exceeds threshold."""
    M, names = _numeric_matrix(X)
    corr = M.corr().abs()
    dropped = []
    for i, a in enumerate(names):
        if a in dropped:
            continue
        for b in names[i + 1:]:
            if b not in dropped and np.isfinite(corr.loc[a, b]) and corr.loc[a, b] > threshold:
                dropped.append(b)
    return dropped


def rank_stability(X_splits: dict[str, pd.DataFrame], y_splits: dict[str, np.ndarray], top_k: int = 20,
                   seed: int = 42) -> pd.DataFrame:
    """How consistent is mutual-information top-k across data slices (e.g. train / val / months)?"""
    ranks = {}
    for name, Xs in X_splits.items():
        mi = mutual_information(Xs, y_splits[name], seed=seed)
        ranks[name] = {f: i + 1 for i, f in enumerate(mi.index)}
    df = pd.DataFrame(ranks)
    df["mean_rank"] = df.mean(axis=1)
    df["rank_std"] = df.std(axis=1)
    return df.sort_values("mean_rank").head(top_k)
