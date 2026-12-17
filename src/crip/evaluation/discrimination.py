"""Discrimination metrics: ROC-AUC, PR-AUC, Gini, KS, threshold metrics, decile/lift/gains analysis."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             matthews_corrcoef, precision_score, recall_score, roc_auc_score, roc_curve)


def roc_auc(y, p) -> float:
    return float(roc_auc_score(np.asarray(y), np.asarray(p)))


def pr_auc(y, p) -> float:
    return float(average_precision_score(np.asarray(y), np.asarray(p)))


def gini(y, p) -> float:
    return 2.0 * roc_auc(y, p) - 1.0


def ks_statistic(y, p) -> float:
    """Kolmogorov-Smirnov = max_t |F_bad(t) - F_good(t)| = max_t |TPR(t) - FPR(t)| over thresholds."""
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(np.abs(tpr - fpr)))


def threshold_metrics(y, p, threshold: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)) if len(np.unique(pred)) > 1 or len(np.unique(y)) > 1 else 0.0,
        "accuracy": float(accuracy_score(y, pred)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else float("nan"),
        "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
        "approval_rate": float(np.mean(pred == 0)),
        "bad_rate_approved": float(y[pred == 0].mean()) if (pred == 0).any() else float("nan"),
    }


def decile_analysis(y, p, n_deciles: int = 10) -> pd.DataFrame:
    """Rank by predicted PD descending (decile 1 = riskiest). Returns bad rate, lift and capture."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="mergesort")
    ranks = np.empty(len(p), dtype=int)
    ranks[order] = np.arange(len(p))
    dec = (ranks * n_deciles // len(p)) + 1
    df = pd.DataFrame({"decile": dec, "y": y, "p": p})
    out = df.groupby("decile").agg(count=("y", "size"), bad=("y", "sum"), bad_rate=("y", "mean"),
                                   mean_pd=("p", "mean"), min_pd=("p", "min"), max_pd=("p", "max")).reset_index()
    overall = y.mean()
    out["lift"] = out["bad_rate"] / overall if overall > 0 else np.nan
    out["bad_share"] = out["bad"] / max(y.sum(), 1)
    out["cum_bad_capture"] = out["bad_share"].cumsum()
    out["cum_population"] = out["count"].cumsum() / len(p)
    out["cum_lift"] = out["cum_bad_capture"] / out["cum_population"]
    return out


def gains_table(y, p, points: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5)) -> pd.DataFrame:
    """Cumulative capture of defaults when approving the safest (1 - x) share / rejecting top x% PD."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    order = np.argsort(-p, kind="mergesort")
    ys = y[order]
    total_bad = ys.sum()
    rows = []
    for frac in points:
        k = max(int(np.ceil(frac * len(p))), 1)
        capture = ys[:k].sum() / total_bad if total_bad else np.nan
        rows.append({"rejected_share": frac, "rejected_n": k, "bad_capture": float(capture),
                     "bad_rate_rejected": float(ys[:k].mean()),
                     "bad_rate_approved": float(ys[k:].mean()) if k < len(p) else np.nan,
                     "approval_rate": 1 - k / len(p)})
    return pd.DataFrame(rows)


def discrimination_report(y, p, threshold: float = 0.5) -> dict:
    return {
        "roc_auc": roc_auc(y, p), "pr_auc": pr_auc(y, p), "gini": gini(y, p), "ks": ks_statistic(y, p),
        **threshold_metrics(y, p, threshold),
    }
