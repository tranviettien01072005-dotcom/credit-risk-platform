"""Stability: PSI, CSI, KS drift, performance drift and stress scenarios."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EPS = 1e-6


def psi(expected, actual, n_bins: int = 10, eps: float = EPS) -> float:
    """Population Stability Index. Bins come from the EXPECTED (reference) distribution only."""
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e = e[~np.isnan(e)]
    a = a[~np.isnan(a)]
    if len(e) == 0 or len(a) == 0:
        return float("nan")
    edges = np.unique(np.quantile(e, np.linspace(0, 1, n_bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    pe = np.histogram(e, bins=edges)[0] / len(e)
    pa = np.histogram(a, bins=edges)[0] / len(a)
    pe = np.clip(pe, eps, None)
    pa = np.clip(pa, eps, None)
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def psi_categorical(expected, actual, eps: float = EPS) -> float:
    e = pd.Series(expected).astype("string").fillna("__MISSING__")
    a = pd.Series(actual).astype("string").fillna("__MISSING__")
    cats = sorted(set(e.unique()) | set(a.unique()))
    pe = np.array([max((e == c).mean(), eps) for c in cats])
    pa = np.array([max((a == c).mean(), eps) for c in cats])
    return float(np.sum((pa - pe) * np.log(pa / pe)))


def csi(expected: pd.DataFrame, actual: pd.DataFrame, numeric: list[str], categorical: list[str],
        n_bins: int = 10) -> pd.DataFrame:
    """Characteristic Stability Index per feature (PSI of that feature's distribution)."""
    rows = []
    for c in numeric:
        if c in expected and c in actual:
            rows.append({"feature": c, "kind": "numeric", "csi": psi(expected[c], actual[c], n_bins)})
    for c in categorical:
        if c in expected and c in actual:
            rows.append({"feature": c, "kind": "categorical", "csi": psi_categorical(expected[c], actual[c])})
    out = pd.DataFrame(rows).sort_values("csi", ascending=False).reset_index(drop=True)
    return out


def ks_drift(expected, actual) -> dict:
    e = np.asarray(expected, dtype=float)
    a = np.asarray(actual, dtype=float)
    e, a = e[~np.isnan(e)], a[~np.isnan(a)]
    res = stats.ks_2samp(e, a)
    return {"ks": float(res.statistic), "p_value": float(res.pvalue)}


def psi_band(value: float) -> str:
    """Rule of thumb (industry convention, not a regulation): < 0.10 stable, 0.10-0.25 monitor, > 0.25 shift."""
    if not np.isfinite(value):
        return "unknown"
    return "stable" if value < 0.10 else ("monitor" if value < 0.25 else "shift")


def performance_by_period(df: pd.DataFrame, period_col: str, y_col: str, p_col: str,
                          threshold: float = 0.5) -> pd.DataFrame:
    """Observed vs predicted default rate and AUC/KS per period (vintage / backtesting table)."""
    from crip.evaluation import discrimination as disc

    rows = []
    for period, g in df.groupby(period_col, sort=True):
        if g[y_col].nunique() < 2:
            auc = np.nan
        else:
            auc = disc.roc_auc(g[y_col], g[p_col])
        rows.append({
            "period": period, "n": int(len(g)), "observed_bad_rate": float(g[y_col].mean()),
            "mean_predicted_pd": float(g[p_col].mean()), "roc_auc": auc,
            "gini": 2 * auc - 1 if np.isfinite(auc) else np.nan,
            "approval_rate": float((g[p_col] < threshold).mean()),
        })
    return pd.DataFrame(rows)


def stress_scenarios(y, p, odds_multipliers: tuple[float, ...] = (1.0, 1.25, 1.5, 2.0)) -> pd.DataFrame:
    """Sensitivity/stress: multiply default ODDS by m (p' = m*p / (1 - p + m*p)); recompute metrics."""
    from crip.evaluation import discrimination as disc

    y = np.asarray(y).astype(int)
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    rows = []
    for m in odds_multipliers:
        ps = np.clip(m * p / (1 - p + m * p), 0, 1)
        rows.append({"odds_multiplier": m, "mean_pd": float(ps.mean()), "observed_bad_rate": float(y.mean()),
                     "roc_auc": disc.roc_auc(y, ps), "ks": disc.ks_statistic(y, ps),
                     "brier": float(np.mean((ps - y) ** 2)),
                     "top_decile_bad_rate": float(y[np.argsort(-ps)[: max(len(y) // 10, 1)]].mean())})
    return pd.DataFrame(rows)


def backtest_table(df: pd.DataFrame, period_col: str, y_col: str, p_col: str, threshold: float) -> pd.DataFrame:
    """Alias kept explicit for reporting: per-period performance plus expected vs observed bad rate gap."""
    tbl = performance_by_period(df, period_col, y_col, p_col, threshold)
    tbl["calibration_gap"] = tbl["observed_bad_rate"] - tbl["mean_predicted_pd"]
    return tbl
