"""Business evaluation: expected loss, cost-sensitive metrics, approval / bad-rate trade-off, expected profit.

All monetary numbers depend on CostConfig assumptions and are simulations, not realised P&L.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from crip.config import CostConfig


def expected_loss(pd_, lgd: float, ead) -> np.ndarray:
    return np.asarray(pd_, dtype=float) * lgd * np.asarray(ead, dtype=float)


def cost_at_threshold(y, p, threshold: float, cost_fp: float = 1.0, cost_fn: float = 5.0) -> dict:
    """Approve if p < threshold. Approval of a bad applicant = false negative (cost_fn);
    rejection of a good applicant = false positive (cost_fp)."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    approved = p < threshold
    fn = int(np.sum(approved & (y == 1)))
    fp = int(np.sum(~approved & (y == 0)))
    tp = int(np.sum(~approved & (y == 1)))
    tn = int(np.sum(approved & (y == 0)))
    total_cost = fn * cost_fn + fp * cost_fp
    return {"threshold": float(threshold), "approved": tn + fn, "rejected": tp + fp, "bad_approved": fn,
            "good_rejected": fp, "approval_rate": float(approved.mean()),
            "bad_rate_approved": float(y[approved].mean()) if approved.any() else float("nan"),
            "total_cost": float(total_cost), "cost_per_applicant": float(total_cost / len(y))}


def expected_profit_per_applicant(p, approved, cfg: CostConfig, ead=1.0) -> np.ndarray:
    """Profit if approved: good -> margin * EAD, bad -> -lgd * EAD. Expected = (1-p)*margin*EAD - p*lgd*EAD."""
    p = np.asarray(p, dtype=float)
    margin = (cfg.interest_margin - cfg.funding_cost) * cfg.horizon_years
    return np.where(approved, (1 - p) * margin * np.asarray(ead) - p * cfg.lgd * np.asarray(ead), 0.0)


def strategy_table(y, p, cfg: CostConfig, thresholds: np.ndarray | None = None, ead=1.0) -> pd.DataFrame:
    """Approve iff PD < threshold. Reports approval rate, bad rate, expected and realised profit per applicant."""
    y = np.asarray(y).astype(int)
    p = np.asarray(p, dtype=float)
    if thresholds is None:
        q = np.unique(np.round(np.quantile(p, np.linspace(0.02, 1.0, 50)), 5))
        # Ensure constant predictions (e.g. dummy prior) can evaluate both approve-all and decline-all.
        thresholds = np.unique(np.concatenate([q, [min(1.0, float(p.max()) + 1e-5)]]))
    margin = (cfg.interest_margin - cfg.funding_cost) * cfg.horizon_years
    rows = []
    for t in thresholds:
        approved = p < t
        exp_profit = expected_profit_per_applicant(p, approved, cfg, ead)
        # realised (ex-post) profit on the same rows using the observed label
        realised = np.where(approved, (1 - y) * margin * ead - y * cfg.lgd * ead, 0.0)
        rows.append({
            "threshold": float(t), "approval_rate": float(approved.mean()),
            "bad_rate_approved": float(y[approved].mean()) if approved.any() else np.nan,
            "expected_profit_per_applicant": float(exp_profit.mean()),
            "realised_profit_per_applicant": float(realised.mean()),
            "expected_loss_per_applicant": float(np.where(approved, p * cfg.lgd * ead, 0.0).mean()),
        })
    return pd.DataFrame(rows)


def optimal_threshold(y, p, cfg: CostConfig, ead=1.0) -> dict:
    """Threshold maximising expected profit per applicant (business-driven operating point)."""
    tbl = strategy_table(y, p, cfg, ead=ead)
    best = tbl.loc[tbl["expected_profit_per_applicant"].idxmax()]
    return {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in best.items()}
