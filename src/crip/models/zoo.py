"""Model zoo: 9 estimators sharing one fit/predict_proba interface (sklearn compatible).

Naming of hyperparameters is uniform (no pipeline prefixes): build_model(name, params) wires them
into the right step. `scale_pos_weight` for XGBoost must be derived from y by the caller
(see imbalance_scale_pos_weight) because it depends on the training fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from crip.models.woe_model import WoEScorecardModel

MODEL_NAMES = ["dummy", "logreg", "woe_logreg", "tree", "rf", "gbdt", "xgboost", "lightgbm", "catboost"]


def _preprocessor(numeric: list[str], categorical: list[str], scale: bool, as_pandas: bool = False) -> ColumnTransformer:
    num_steps = [("imp", SimpleImputer(strategy="median", keep_empty_features=True))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    cat_steps = [
        ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False)),
    ]
    ct = ColumnTransformer(
        [("num", Pipeline(num_steps), numeric), ("cat", Pipeline(cat_steps), categorical)],
        verbose_feature_names_out=False,
    )
    if as_pandas:
        ct.set_output(transform="pandas")
    return ct


def _preprocessor_trees(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """Preserve numeric NaNs for tree boosters (HistGBDT/XGBoost/LightGBM handle MNAR missingness natively)."""
    cat_steps = [
        ("imp", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True)),
        ("ohe", OneHotEncoder(handle_unknown="ignore", min_frequency=0.01, sparse_output=False)),
    ]
    return ColumnTransformer(
        [("num", "passthrough", numeric), ("cat", Pipeline(cat_steps), categorical)],
        verbose_feature_names_out=False,
    )


def _preprocessor_catboost(numeric: list[str], categorical: list[str]) -> ColumnTransformer:
    """CatBoost handles both numeric NaNs and categoricals natively: preserve numeric NaNs, impute missing cats."""
    ct = ColumnTransformer(
        [
            ("num", "passthrough", numeric),
            ("cat", SimpleImputer(strategy="constant", fill_value="__MISSING__", keep_empty_features=True), categorical),
        ],
        verbose_feature_names_out=False,
    )
    ct.set_output(transform="pandas")
    return ct


class CatBoostWrapper(BaseEstimator, ClassifierMixin):
    """Thin sklearn-compatible adapter so CatBoost uses native categorical handling."""

    def __init__(self, iterations: int = 400, learning_rate: float = 0.05, depth: int = 6,
                 l2_leaf_reg: float = 3.0, random_seed: int = 42, imbalance_balanced: bool = True,
                 cat_features: list[str] | None = None, thread_count: int = -1):
        self.iterations = iterations
        self.learning_rate = learning_rate
        self.depth = depth
        self.l2_leaf_reg = l2_leaf_reg
        self.random_seed = random_seed
        self.imbalance_balanced = imbalance_balanced
        self.cat_features = cat_features
        self.thread_count = thread_count

    def _clean(self, X: pd.DataFrame) -> pd.DataFrame:
        Xc = X.copy()
        for c in self.cat_features or []:
            Xc[c] = Xc[c].astype("string").fillna("__MISSING__").astype(str)
        return Xc

    def fit(self, X: pd.DataFrame, y):
        from catboost import CatBoostClassifier

        self.model_ = CatBoostClassifier(
            iterations=self.iterations, learning_rate=self.learning_rate, depth=self.depth,
            l2_leaf_reg=self.l2_leaf_reg, random_seed=self.random_seed,
            auto_class_weights="Balanced" if self.imbalance_balanced else None,
            cat_features=list(self.cat_features or []), thread_count=self.thread_count,
            verbose=0, allow_writing_files=False,
        )
        self.model_.fit(self._clean(X), np.asarray(y))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(self._clean(X))

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


CATBOOST_PARAMS = ["iterations", "learning_rate", "depth", "l2_leaf_reg"]

# Defaults are deliberately modest (CPU-friendly). They are starting points for Optuna, not tuned values.
DEFAULT_PARAMS: dict[str, dict] = {
    "dummy": {},
    "logreg": {"C": 1.0, "max_iter": 2000},
    "woe_logreg": {"C": 1.0, "max_bins": 8, "min_share": 0.05},
    "tree": {"max_depth": 6, "min_samples_leaf": 50, "criterion": "gini"},
    "rf": {"n_estimators": 200, "max_depth": 12, "min_samples_leaf": 20, "max_features": "sqrt"},
    "gbdt": {"max_iter": 300, "learning_rate": 0.05, "max_leaf_nodes": 31, "min_samples_leaf": 40, "l2_regularization": 1.0},
    "xgboost": {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.8,
                "colsample_bytree": 0.8, "min_child_weight": 2.0, "reg_lambda": 1.0},
    "lightgbm": {"n_estimators": 400, "learning_rate": 0.05, "num_leaves": 31, "subsample": 0.8,
                 "colsample_bytree": 0.8, "min_child_samples": 30, "reg_lambda": 1.0},
    "catboost": {"iterations": 400, "learning_rate": 0.05, "depth": 6, "l2_leaf_reg": 3.0},
}


def build_model(name: str, params: dict | None = None, *, numeric: list[str], categorical: list[str],
                seed: int = 42, imbalance_balanced: bool = True, n_jobs: int = -1,
                scale_pos_weight: float | None = None):
    """Instantiate an unfitted estimator by name. `params` overrides DEFAULT_PARAMS[name]."""
    if name not in DEFAULT_PARAMS:
        raise KeyError(f"unknown model {name!r}; choose from {MODEL_NAMES}")
    p = {**DEFAULT_PARAMS[name], **(params or {})}
    if name == "dummy":
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        return Pipeline([
            ("pre", _preprocessor(numeric, categorical, scale=True)),
            ("clf", LogisticRegression(alpha=1.0 / p["C"], max_iter=p["max_iter"], solver="lbfgs",
                                       class_weight="balanced" if imbalance_balanced else None)),
        ])
    if name == "woe_logreg":
        return WoEScorecardModel(C=p["C"], max_bins=p["max_bins"], min_share=p["min_share"], seed=seed,
                                 columns=numeric + categorical,
                                 class_weight="balanced" if imbalance_balanced else None)
    if name == "tree":
        return Pipeline([
            ("pre", _preprocessor(numeric, categorical, scale=False)),
            ("clf", DecisionTreeClassifier(max_depth=p["max_depth"], min_samples_leaf=p["min_samples_leaf"],
                                           criterion=p["criterion"], random_state=seed,
                                           class_weight="balanced" if imbalance_balanced else None)),
        ])
    if name == "rf":
        return Pipeline([
            ("pre", _preprocessor(numeric, categorical, scale=False)),
            ("clf", RandomForestClassifier(n_estimators=p["n_estimators"], max_depth=p["max_depth"],
                                           min_samples_leaf=p["min_samples_leaf"], max_features=p["max_features"],
                                           class_weight="balanced_subsample" if imbalance_balanced else None,
                                           random_state=seed, n_jobs=n_jobs)),
        ])
    if name == "gbdt":
        return Pipeline([
            ("pre", _preprocessor_trees(numeric, categorical)),
            ("clf", HistGradientBoostingClassifier(max_iter=p["max_iter"], learning_rate=p["learning_rate"],
                                                   max_leaf_nodes=p["max_leaf_nodes"], min_samples_leaf=p["min_samples_leaf"],
                                                   l2_regularization=p["l2_regularization"], random_state=seed,
                                                   class_weight="balanced" if imbalance_balanced else None)),
        ])
    if name == "xgboost":
        from xgboost import XGBClassifier

        spw = scale_pos_weight if scale_pos_weight is not None else 1.0
        return Pipeline([
            ("pre", _preprocessor_trees(numeric, categorical)),
            ("clf", XGBClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"], max_depth=p["max_depth"],
                                  subsample=p["subsample"], colsample_bytree=p["colsample_bytree"],
                                  min_child_weight=p["min_child_weight"], reg_lambda=p["reg_lambda"],
                                  scale_pos_weight=spw, tree_method="hist", eval_metric="auc",
                                  random_state=seed, n_jobs=n_jobs, verbosity=0)),
        ])
    if name == "lightgbm":
        from lightgbm import LGBMClassifier

        return Pipeline([
            ("pre", _preprocessor_trees(numeric, categorical)),
            ("clf", LGBMClassifier(n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                                   num_leaves=p["num_leaves"], subsample=p["subsample"], subsample_freq=1,
                                   colsample_bytree=p["colsample_bytree"], min_child_samples=p["min_child_samples"],
                                   reg_lambda=p["reg_lambda"], class_weight="balanced" if imbalance_balanced else None,
                                   random_state=seed, n_jobs=n_jobs, verbosity=-1)),
        ])
    if name == "catboost":
        pre = _preprocessor_catboost(numeric, categorical)
        return Pipeline([
            ("pre", pre),
            ("clf", CatBoostWrapper(iterations=int(p["iterations"]), learning_rate=p["learning_rate"], depth=int(p["depth"]),
                                    l2_leaf_reg=p["l2_leaf_reg"], random_seed=seed, imbalance_balanced=imbalance_balanced,
                                    cat_features=list(categorical), thread_count=n_jobs)),
        ])
    raise AssertionError("unreachable")


def scale_pos_weight_for(y: np.ndarray) -> float:
    y = np.asarray(y)
    return float((y == 0).sum()) / max(float((y == 1).sum()), 1.0)


def fit_model(model, X: pd.DataFrame, y: np.ndarray, name: str, imbalance_balanced: bool = True):
    """Fit with imbalance handling; XGBoost gets its fold-specific scale_pos_weight."""
    y = np.asarray(y).astype(int)
    if name == "xgboost" and imbalance_balanced:
        model = clone(model).set_params(clf__scale_pos_weight=scale_pos_weight_for(y))
    model.fit(X, y)
    return model


def extract_hyperparams(name: str, model) -> dict:
    """Read back the hyperparameters of a fitted (possibly cloned) model for the registry."""
    if name == "woe_logreg":
        return {"C": float(model.C), "max_bins": int(model.max_bins), "min_share": float(model.min_share),
                "min_iv": float(model.min_iv), "max_corr": float(model.max_corr),
                "enforce_positive_coef": bool(model.enforce_positive_coef),
                "n_selected_features": len(getattr(model, "selected_features_", []))}
    clf = model.named_steps["clf"] if isinstance(model, Pipeline) else model
    params = clf.get_params()
    out = {k: (v.item() if hasattr(v, "item") else v) for k, v in params.items()
           if (k in DEFAULT_PARAMS[name] or k in ("alpha", "scale_pos_weight", "class_weight", "random_state"))
           and v != "deprecated"}
    if name == "logreg" and isinstance(out.get("alpha"), (int, float)) and out["alpha"] > 0:
        out["C"] = round(1.0 / float(out["alpha"]), 6)
    return out
