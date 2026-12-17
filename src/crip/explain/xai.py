"""Model-agnostic explainability: SHAP (tree/linear), permutation importance, PDP, SHAP reason codes."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from crip.models.woe_model import WoEScorecardModel


def _to_2d(v) -> np.ndarray:
    if isinstance(v, list):
        v = v[1] if len(v) > 1 else v[0]
    v = np.asarray(v)
    if v.ndim == 3:
        v = v[:, :, 1]
    return v


def _transformed(model, name: str, X: pd.DataFrame) -> tuple[np.ndarray, list[str], object]:
    """Return (transformed X, feature names, fitted final estimator) using the model's own preprocessor."""
    if isinstance(model, WoEScorecardModel):
        Z = model.transform(X)
        return Z.to_numpy(float), list(Z.columns), model.clf_
    if isinstance(model, Pipeline):
        pre, clf = model.named_steps["pre"], model.named_steps["clf"]
        T = pre.transform(X)
        names = list(pre.get_feature_names_out())
        inner = getattr(clf, "model_", clf)  # CatBoostWrapper -> CatBoostClassifier
        if inner.__class__.__module__.startswith("catboost"):
            return T, names, inner  # keep strings for catboost.Pool
        if hasattr(T, "to_numpy"):
            T = T.to_numpy()
        T = np.asarray(T, dtype=float)
        return T, names, inner
    return X.to_numpy(float), list(X.columns), model


def shap_explain(model, X: pd.DataFrame, name: str, sample: int = 500, seed: int = 42) -> dict:
    """SHAP values on the native model scale for the positive (default) class.
    TreeExplainer for tree ensembles, LinearExplainer for logistic models, zeros for the dummy."""
    import shap

    T, names, est = _transformed(model, name, X)
    rng = np.random.default_rng(seed)
    idx = np.arange(len(T)) if len(T) <= sample else np.sort(rng.choice(len(T), sample, replace=False))
    Ts = T.iloc[idx] if hasattr(T, "iloc") else T[idx]
    if name == "dummy":
        values = np.zeros_like(Ts)
        base = 0.0
    elif name in ("logreg", "woe_logreg"):
        background = shap.sample(Ts, min(200, len(Ts)), random_state=seed)
        explainer = shap.LinearExplainer(est, background)
        values = _to_2d(explainer.shap_values(Ts))
        base = float(np.ravel(explainer.expected_value)[0])
    else:
        explainer = shap.TreeExplainer(est)
        if est.__class__.__module__.startswith("catboost"):
            import catboost

            cat_idx = [j for j, c in enumerate(names) if not pd.api.types.is_numeric_dtype(Ts[c])]
            values = _to_2d(explainer.shap_values(catboost.Pool(Ts, cat_features=cat_idx), check_additivity=False))
        else:
            values = _to_2d(explainer.shap_values(Ts, check_additivity=False))
        base = float(np.ravel(explainer.expected_value)[-1])
    return {"values": values, "feature_names": names, "base_value": base, "rows": idx,
            "sample_X": X.iloc[idx].reset_index(drop=True)}


def build_explainer(model, name: str):
    """Build a reusable SHAP TreeExplainer for tree-based models (None for linear/dummy/woe)."""
    if name in ("dummy", "woe_logreg", "logreg"):
        return None
    import shap

    if isinstance(model, Pipeline):
        clf = model.named_steps["clf"]
        est = getattr(clf, "model_", clf)
    else:
        est = model
    return shap.TreeExplainer(est)


def explain_batch(model, name: str, X: pd.DataFrame, top_k: int = 3, explainer=None) -> list[list[dict]]:
    """Vectorized adverse reason codes for a batch of application rows (avoids rebuilding TreeExplainer per row)."""
    if len(X) == 0:
        return []
    if name in ("dummy", "woe_logreg") or top_k <= 0:
        return [[] for _ in range(len(X))]
    T, names, est = _transformed(model, name, X)
    if name == "logreg":
        mat = np.asarray(T, dtype=float) * np.asarray(est.coef_, dtype=float)[0][None, :]
        method = "linear_contribution_baseline_zero"
    else:
        if explainer is None:
            import shap

            explainer = shap.TreeExplainer(est)
        if est.__class__.__module__.startswith("catboost"):
            import catboost

            cat_idx = [j for j, c in enumerate(names) if not pd.api.types.is_numeric_dtype(T[c])]
            raw_vals = explainer.shap_values(catboost.Pool(T, cat_features=cat_idx), check_additivity=False)
        else:
            raw_vals = explainer.shap_values(T, check_additivity=False)
        mat = _to_2d(raw_vals)
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)
        method = "shap_tree"
    key = "contribution_probability" if name in ("tree", "rf") else "contribution_logodds"
    out: list[list[dict]] = []
    for row_vals in mat:
        order = np.argsort(-np.asarray(row_vals, dtype=float))[:top_k]
        out.append([{"feature": names[j], key: float(row_vals[j]), "direction": "increases PD", "method": method}
                    for j in order if float(row_vals[j]) > 0])
    return out


def explain_single(model, name: str, X_row: pd.DataFrame, top_k: int = 3, explainer=None) -> list[dict]:
    """Adverse reason codes for ONE raw application row for any champion type.

    - woe_logreg: handled by scorecard.reason_codes (points lost vs the best bin), caller uses that.
    - dummy: no reasons.
    - logreg: linear contribution coef_j * transformed_x_j (baseline 0, log-odds scale).
    - tree ensembles: TreeExplainer SHAP values on the native model scale (CatBoost via Pool).
    Returns only positive contributions (they push default probability UP).
    """
    return explain_batch(model, name, X_row.iloc[[0]], top_k=top_k, explainer=explainer)[0]


def global_importance(expl: dict, top_k: int = 20) -> pd.DataFrame:
    imp = np.abs(expl["values"]).mean(axis=0)
    out = pd.DataFrame({"feature": expl["feature_names"], "mean_abs_shap": imp})
    return out.sort_values("mean_abs_shap", ascending=False).head(top_k).reset_index(drop=True)


def local_contributions(expl: dict, X: pd.DataFrame, row: int = 0, top_k: int = 6) -> pd.DataFrame:
    """SHAP waterfall rows for the `row`-th explained sample (position inside expl['rows'])."""
    pos = int(row)
    vals = expl["values"][pos]
    out = pd.DataFrame({"feature": expl["feature_names"], "shap": vals})
    out["direction"] = np.where(out["shap"] >= 0, "increases PD", "decreases PD")
    out["abs"] = out["shap"].abs()
    return out.sort_values("abs", ascending=False).head(top_k).drop(columns="abs").reset_index(drop=True)


def shap_reason_codes(expl: dict, X: pd.DataFrame, top_k: int = 3) -> pd.DataFrame:
    """Adverse reason codes per explained row: the k largest POSITIVE SHAP contributions (push PD up)."""
    records = []
    for pos, row in enumerate(expl["rows"]):
        vals = expl["values"][pos]
        order = np.argsort(-vals)[:top_k]
        records.append({"row": int(row),
                        "reasons": [{"feature": expl["feature_names"][j], "shap_value": float(vals[j])} for j in order if vals[j] > 0]})
    return pd.DataFrame(records)


def permutation_importance_table(model, X: pd.DataFrame, y, scoring: str = "roc_auc", n_repeats: int = 5,
                                 seed: int = 42, top_k: int = 20) -> pd.DataFrame:
    res = permutation_importance(model, X, np.asarray(y), scoring=scoring, n_repeats=n_repeats,
                                 random_state=seed, n_jobs=1)
    out = pd.DataFrame({"feature": list(X.columns), "importance_mean": res.importances_mean,
                        "importance_std": res.importances_std})
    return out.sort_values("importance_mean", ascending=False).head(top_k).reset_index(drop=True)


def pdp_1d(model, X: pd.DataFrame, feature: str, grid_resolution: int = 20) -> pd.DataFrame:
    """Model-agnostic partial dependence on a row sample: sweep `feature` over observed quantiles,
    average predicted PD (works for WoE scorecard, calibrated ScoringBundle and CatBoost alike)."""
    xs = X[feature].to_numpy(dtype=float)
    grid = np.unique(np.nanquantile(xs[np.isfinite(xs)], np.linspace(0, 1, grid_resolution))) if np.isfinite(xs).any() else np.array([])
    rows = []
    work = X.copy()
    for v in grid:
        work[feature] = v
        proba = np.asarray(model.predict_proba(work), dtype=float)
        p1 = proba[:, 1] if proba.ndim == 2 else proba
        rows.append({"feature_value": float(v), "avg_pd": float(np.mean(p1))})
    return pd.DataFrame(rows)
