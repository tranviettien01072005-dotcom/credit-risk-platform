"""Statistical validation: bootstrap CIs, DeLong test, McNemar test, Wilson interval."""
from __future__ import annotations

from typing import Callable

import numpy as np
from scipy import stats

from crip.evaluation import discrimination as disc


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (better than normal approx for small/rare counts)."""
    if n == 0:
        return (float("nan"), float("nan"))
    phat = k / n
    denom = 1 + z * z / n
    centre = (phat + z * z / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    low, high = float(max(0.0, centre - half)), float(min(1.0, centre + half))
    return (0.0 if k == 0 else low, high)


METRICS: dict[str, Callable] = {
    "roc_auc": disc.roc_auc,
    "gini": disc.gini,
    "ks": disc.ks_statistic,
    "pr_auc": disc.pr_auc,
}


def bootstrap_ci(y, p, metric: str = "roc_auc", n_boot: int = 1000, alpha: float = 0.05,
                 seed: int = 42) -> dict:
    """Percentile bootstrap CI. Resamples rows (stratified by class in expectation) with replacement."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    fn = METRICS[metric] if isinstance(metric, str) else metric
    rng = np.random.default_rng(seed)
    n = len(y)
    point = float(fn(y, p))
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(fn(y[idx], p[idx]))
    vals = np.asarray(vals, dtype=float)
    lo, hi = np.quantile(vals, [alpha / 2, 1 - alpha / 2])
    return {"metric": metric if isinstance(metric, str) else getattr(metric, "__name__", "metric"),
            "estimate": point, "ci_low": float(lo), "ci_high": float(hi), "se": float(vals.std(ddof=1)),
            "n_boot": int(len(vals)), "alpha": alpha, "seed": seed}


def paired_bootstrap_diff(y, p1, p2, metric: str = "roc_auc", n_boot: int = 1000, alpha: float = 0.05,
                          seed: int = 42) -> dict:
    """Paired bootstrap of metric(model1) - metric(model2) on the same rows."""
    y = np.asarray(y).astype(int)
    p1 = np.asarray(p1, dtype=float)
    p2 = np.asarray(p2, dtype=float)
    fn = METRICS[metric] if isinstance(metric, str) else metric
    rng = np.random.default_rng(seed)
    n = len(y)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(fn(y[idx], p1[idx]) - fn(y[idx], p2[idx]))
    diffs = np.asarray(diffs)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"metric": metric, "diff": float(fn(y, p1) - fn(y, p2)), "ci_low": float(lo), "ci_high": float(hi),
            "p_two_sided_bootstrap": float(2 * min((diffs <= 0).mean(), (diffs >= 0).mean())),
            "n_boot": int(len(diffs))}


def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    xs = x[order]
    n = len(x)
    ranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j < n and xs[j] == xs[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1.0  # 1-based average rank
        i = j
    out = np.empty(n, dtype=float)
    out[order] = ranks
    return out


def _delong_cov(y: np.ndarray, preds: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast DeLong (Sun & Xu, 2014): AUCs and covariance matrix for k correlated ROC curves."""
    y = np.asarray(y).astype(int)
    pos = preds[:, y == 1]
    neg = preds[:, y == 0]
    m, n = pos.shape[1], neg.shape[1]
    k = preds.shape[0]
    aucs = np.zeros(k)
    v10 = np.zeros((k, m))
    v01 = np.zeros((k, n))
    for r in range(k):
        tx = _midrank(pos[r])
        ty = _midrank(neg[r])
        tz = _midrank(np.concatenate([pos[r], neg[r]]))
        aucs[r] = tz[:m].sum() / (m * n) - (m + 1.0) / (2.0 * n)
        v10[r] = (tz[:m] - tx) / n
        v01[r] = 1.0 - (tz[m:] - ty) / m
    sx = np.atleast_2d(np.cov(v10))
    sy = np.atleast_2d(np.cov(v01))
    cov = sx / m + sy / n
    return aucs, cov


def delong_roc_test(y, p1, p2) -> dict:
    """Two-sided DeLong test for two correlated ROC curves (same test rows)."""
    y = np.asarray(y).astype(int)
    preds = np.vstack([np.asarray(p1, dtype=float), np.asarray(p2, dtype=float)])
    aucs, cov = _delong_cov(y, preds)
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    var = max(var, 1e-18)
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    p = float(2 * stats.norm.sf(abs(z)))
    return {"auc1": float(aucs[0]), "auc2": float(aucs[1]), "delta": float(aucs[0] - aucs[1]),
            "se_delta": float(np.sqrt(var)), "z": float(z), "p_value": p}


def mcnemar_test(y, pred1, pred2, continuity: bool = True) -> dict:
    """McNemar test on two binary predictions (arrays of 0/1) against the same labels."""
    y = np.asarray(y).astype(int)
    c1 = (np.asarray(pred1).astype(int) == y)
    c2 = (np.asarray(pred2).astype(int) == y)
    b = int(np.sum(c1 & ~c2))
    c = int(np.sum(~c1 & c2))
    if b + c == 0:
        return {"b": 0, "c": 0, "statistic": 0.0, "p_value": 1.0, "df": 1}
    stat = (abs(b - c) - 1.0) ** 2 / (b + c) if continuity else (b - c) ** 2 / (b + c)
    p = float(stats.chi2.sf(stat, df=1))
    return {"b": b, "c": c, "statistic": float(stat), "p_value": p, "df": 1, "continuity_corrected": continuity}
