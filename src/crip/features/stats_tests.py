"""Univariate statistical screening: correlation, MWU, KS, chi-square, effect sizes, BH FDR, VIF."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from crip.features import engineering as fe  # noqa: F401  (typing only)


def correlation(X: pd.DataFrame, method: str = "pearson") -> pd.DataFrame:
    return X.corr(method=method, numeric_only=True)


def mann_whitney(x: pd.Series, y: np.ndarray) -> dict:
    """Two-sided Mann-Whitney U (bad vs good) with rank-biserial effect size r = 2U/(n1*n0) - 1."""
    mask = x.notna().to_numpy()
    a = x.to_numpy(dtype=float)[mask & (y == 1)]
    b = x.to_numpy(dtype=float)[mask & (y == 0)]
    if len(a) < 2 or len(b) < 2:
        return {"statistic": np.nan, "p_value": np.nan, "effect_size": np.nan, "n": len(a) + len(b)}
    res = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = 2.0 * res.statistic / (len(a) * len(b)) - 1.0
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "effect_size": float(r), "n": len(a) + len(b)}


def ks_two_sample(x: pd.Series, y: np.ndarray) -> dict:
    mask = x.notna().to_numpy()
    a = x.to_numpy(dtype=float)[mask & (y == 1)]
    b = x.to_numpy(dtype=float)[mask & (y == 0)]
    if len(a) < 2 or len(b) < 2:
        return {"statistic": np.nan, "p_value": np.nan, "effect_size": np.nan, "n": len(a) + len(b)}
    res = stats.ks_2samp(a, b)
    return {"statistic": float(res.statistic), "p_value": float(res.pvalue), "effect_size": float(res.statistic), "n": len(a) + len(b)}


def chi2_test(x: pd.Series, y: np.ndarray) -> dict:
    """Chi-square independence test on categories with Cramér's V effect size (missing = own category)."""
    labels = x.astype("string").fillna("__MISSING__")
    table = pd.crosstab(labels, pd.Series(y))
    table = table[table.sum(axis=1) > 0]
    if table.shape[0] < 2 or table.shape[1] < 2:
        return {"statistic": np.nan, "p_value": np.nan, "effect_size": np.nan, "n": int(table.to_numpy().sum())}
    chi2, p, _, _ = stats.chi2_contingency(table.to_numpy(), correction=False)
    n = table.to_numpy().sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return {"statistic": float(chi2), "p_value": float(p), "effect_size": float(v), "n": int(n)}


def benjamini_hochberg(pvals: np.ndarray) -> np.ndarray:
    """BH adjusted p-values (q-values), NaN-safe, monotone from the largest p downwards."""
    p = np.asarray(pvals, dtype=float)
    q = np.full_like(p, np.nan)
    ok = ~np.isnan(p)
    m = int(ok.sum())
    if m == 0:
        return q
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / np.arange(1, m + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.clip(ranked, 0, 1)
    q[ok] = out
    return q


def univariate_screen(X: pd.DataFrame, y: np.ndarray, max_bins: int = 10) -> pd.DataFrame:
    """Screen every feature: numeric -> MWU (+KS, correlation), categorical -> chi-square. Adds BH q-values."""
    y = np.asarray(y)
    numeric, categorical = fe.feature_columns(X)
    rows = []
    for col in numeric:
        s = pd.to_numeric(X[col], errors="coerce")
        mw = mann_whitney(s, y)
        ks = ks_two_sample(s, y)
        valid = s.notna()
        corr = float(np.corrcoef(s[valid], y[valid])[0, 1]) if valid.sum() > 2 and s[valid].std() > 0 else np.nan
        rows.append({"feature": col, "kind": "numeric", "test": "mann_whitney_u", "statistic": mw["statistic"],
                     "p_value": mw["p_value"], "effect_size": mw["effect_size"], "ks_stat": ks["statistic"],
                     "ks_p_value": ks["p_value"], "corr_with_target": corr, "n": mw["n"],
                     "missing_rate": float(s.isna().mean())})
    for col in categorical:
        res = chi2_test(X[col], y)
        rows.append({"feature": col, "kind": "categorical", "test": "chi_square", "statistic": res["statistic"],
                     "p_value": res["p_value"], "effect_size": res["effect_size"], "ks_stat": np.nan,
                     "ks_p_value": np.nan, "corr_with_target": np.nan, "n": res["n"],
                     "missing_rate": float(X[col].isna().mean())})
    out = pd.DataFrame(rows)
    out["q_value_bh"] = benjamini_hochberg(out["p_value"].to_numpy())
    out["significant_5pct"] = out["q_value_bh"] < 0.05
    # rank by BH q-value (effect sizes of MWU and chi-square are not on the same scale)
    out["_abs_effect"] = out["effect_size"].abs()
    out = out.sort_values(["q_value_bh", "_abs_effect"], ascending=[True, False], na_position="last")
    return out.drop(columns="_abs_effect").reset_index(drop=True)


def vif_table(X: pd.DataFrame) -> pd.DataFrame:
    """Variance Inflation Factor for numeric columns (NaNs must be imputed by caller)."""
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    cols = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    Z = X[cols].astype(float).replace([np.inf, -np.inf], np.nan)
    Z = Z.fillna(Z.median()).fillna(0.0).copy().assign(_const=1.0)
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        vals = [variance_inflation_factor(Z.to_numpy(), i) for i in range(len(cols))]
    return pd.DataFrame({"feature": cols, "vif": vals}).sort_values("vif", ascending=False).reset_index(drop=True)


def select_by_vif(X: pd.DataFrame, threshold: float = 10.0) -> tuple[list[str], pd.DataFrame]:
    """Iteratively drop the highest-VIF feature above threshold (including infinite VIF from exact collinearity)."""
    keep = [c for c in X.columns if pd.api.types.is_numeric_dtype(X[c])]
    history = []
    while len(keep) > 1:
        v = vif_table(X[keep])
        top = v["vif"].iloc[0]
        if pd.isna(top) or (np.isfinite(top) and top <= threshold):
            break
        history.append({"dropped": v["feature"].iloc[0], "vif": float(top)})
        keep.remove(v["feature"].iloc[0])
    return keep, pd.DataFrame(history)
