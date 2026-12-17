"""Optuna hyperparameter search with stratified CV on the TRAINING split only."""
from __future__ import annotations

import warnings

import numpy as np
import optuna
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import roc_auc_score

from crip.config import Settings
from crip.models.zoo import build_model, fit_model

SEARCH_SPACE: dict[str, dict[str, tuple]] = {
    "dummy": {},
    "logreg": {"C": ("log_float", 1e-3, 20.0)},
    "woe_logreg": {"C": ("log_float", 1e-3, 20.0), "max_bins": ("int", 5, 10)},
    "tree": {"max_depth": ("int", 3, 10), "min_samples_leaf": ("int", 20, 200)},
    "rf": {"n_estimators": ("categorical", [200, 300]), "max_depth": ("int", 6, 16),
           "min_samples_leaf": ("int", 10, 100), "max_features": ("categorical", ["sqrt", 0.3])},
    "gbdt": {"max_iter": ("int", 150, 500), "learning_rate": ("log_float", 0.01, 0.15),
             "max_leaf_nodes": ("int", 15, 63), "min_samples_leaf": ("int", 20, 120),
             "l2_regularization": ("log_float", 1e-3, 10.0)},
    "xgboost": {"n_estimators": ("int", 200, 500), "learning_rate": ("log_float", 0.01, 0.15),
                "max_depth": ("int", 3, 8), "subsample": ("float", 0.6, 1.0),
                "colsample_bytree": ("float", 0.5, 1.0), "min_child_weight": ("log_float", 0.5, 10.0),
                "reg_lambda": ("log_float", 0.1, 10.0)},
    "lightgbm": {"n_estimators": ("int", 200, 500), "learning_rate": ("log_float", 0.01, 0.15),
                 "num_leaves": ("int", 15, 63), "subsample": ("float", 0.6, 1.0),
                 "colsample_bytree": ("float", 0.5, 1.0), "min_child_samples": ("int", 10, 80),
                 "reg_lambda": ("log_float", 0.1, 10.0)},
    "catboost": {"iterations": ("int", 200, 500), "learning_rate": ("log_float", 0.01, 0.15),
                 "depth": ("int", 4, 8), "l2_leaf_reg": ("log_float", 0.5, 10.0)},
}


def sample_params(trial: optuna.Trial, name: str) -> dict:
    params = {}
    for key, spec in SEARCH_SPACE.get(name, {}).items():
        kind = spec[0]
        if kind == "log_float":
            params[key] = trial.suggest_float(key, spec[1], spec[2], log=True)
        elif kind == "float":
            params[key] = trial.suggest_float(key, spec[1], spec[2])
        elif kind == "int":
            params[key] = trial.suggest_int(key, spec[1], spec[2])
        elif kind == "categorical":
            params[key] = trial.suggest_categorical(key, spec[1])
    return params


def tune_model(name: str, X, y, folds, *, numeric: list[str], categorical: list[str], settings: Settings,
               imbalance_balanced: bool = True, n_trials: int | None = None, timeout: int | None = None) -> tuple[dict, float, int]:
    """Returns (best_params, best_cv_auc, n_trials_done). CV folds come from the training split only."""
    y = np.asarray(y).astype(int)
    trials = settings.optuna_trials if n_trials is None else n_trials
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial: optuna.Trial) -> float:
        params = sample_params(trial, name)
        scores = []
        for tr_idx, va_idx in folds:
            model = build_model(name, params, numeric=numeric, categorical=categorical, seed=settings.seed,
                                imbalance_balanced=imbalance_balanced, n_jobs=settings.n_jobs)
            with warnings.catch_warnings():
                warnings.simplefilter("once", category=ConvergenceWarning)
                model = fit_model(model, X.iloc[tr_idx], y[tr_idx], name, imbalance_balanced)
                prob = model.predict_proba(X.iloc[va_idx])[:, 1]
            scores.append(roc_auc_score(y[va_idx], prob))
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=settings.seed))
    study.optimize(objective, n_trials=trials, timeout=timeout, show_progress_bar=False)
    return dict(study.best_params), float(study.best_value), int(len(study.trials))
