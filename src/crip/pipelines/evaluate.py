"""Uniform evaluation of predictions: full metric vector + statistical model comparisons."""
from __future__ import annotations

import numpy as np
import pandas as pd

from crip.config import CostConfig
from crip.evaluation import discrimination as disc
from crip.evaluation import stability, statistical
from crip.evaluation.business import expected_profit_per_applicant
from crip.models.calibration import (brier, calibration_intercept_slope, expected_calibration_error, logloss)


def full_metrics(y, p, threshold: float = 0.5, cost: CostConfig | None = None) -> dict:
    """Complete test-set metric vector. Same function for every model = same evaluation protocol."""
    cost = cost or CostConfig()
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    out = {}
    out.update(disc.discrimination_report(y, p, threshold=threshold))
    cal = calibration_intercept_slope(y, p)
    out.update({"brier": brier(y, p), "logloss": logloss(y, p), "ece": expected_calibration_error(y, p),
                "cal_intercept": cal["intercept"], "cal_slope": cal["slope"],
                "calibration_in_the_large": cal["calibration_in_the_large"]})
    approved = p < threshold
    margin = (cost.interest_margin - cost.funding_cost) * cost.horizon_years
    exp_profit = expected_profit_per_applicant(p, approved, cost)
    realised = np.where(approved, (1 - y) * margin - y * cost.lgd, 0.0)
    out.update({
        "expected_profit_per_applicant": float(exp_profit.mean()),
        "realised_profit_per_applicant": float(realised.mean()),
        "expected_loss_per_applicant": float(np.where(approved, p * cost.lgd, 0.0).mean()),
    })
    return out


def compare_models(y, preds: dict[str, np.ndarray], champion: str, thresholds: dict[str, float] | None = None,
                   n_boot: int = 500, seed: int = 42) -> pd.DataFrame:
    """Champion vs challengers: bootstrap CI for AUC, DeLong test, McNemar test at each threshold."""
    y = np.asarray(y).astype(int)
    thresholds = thresholds or {}
    rows = []
    for name, p in preds.items():
        ci = statistical.bootstrap_ci(y, p, "roc_auc", n_boot=n_boot, seed=seed)
        row = {"model": name, "roc_auc": ci["estimate"], "ci_low": ci["ci_low"], "ci_high": ci["ci_high"]}
        if name != champion and champion in preds:
            dl = statistical.delong_roc_test(y, p, preds[champion])
            row.update({"delta_vs_champion": dl["delta"], "delong_z": dl["z"], "delong_p": dl["p_value"]})
            if name in thresholds and champion in thresholds:
                pred_a = (p >= thresholds[name]).astype(int)
                pred_c = (preds[champion] >= thresholds[champion]).astype(int)
                mc = statistical.mcnemar_test(y, pred_a, pred_c)
                row.update({"mcnemar_stat": mc["statistic"], "mcnemar_p": mc["p_value"]})
        rows.append(row)
    return pd.DataFrame(rows)


def business_table(y, p, cost: CostConfig | None = None) -> pd.DataFrame:
    from crip.evaluation.business import strategy_table

    return strategy_table(y, p, cost or CostConfig())
