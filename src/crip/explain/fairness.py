"""Fairness / disparate-impact diagnostics by protected or proxy group."""
from __future__ import annotations

import numpy as np
import pandas as pd

from crip.evaluation import discrimination as disc


def group_metrics(df: pd.DataFrame, group_col: str, y_col: str, p_col: str, threshold: float = 0.5) -> pd.DataFrame:
    rows = []
    for g, part in df.groupby(df[group_col].astype("string").fillna("MISSING")):
        y = part[y_col].to_numpy()
        p = part[p_col].to_numpy()
        approved = p < threshold
        rows.append({
            "group": str(g), "n": int(len(part)), "share": float(len(part) / len(df)),
            "approval_rate": float(approved.mean()),
            "bad_rate_approved": float(y[approved].mean()) if approved.any() else np.nan,
            "observed_default_rate": float(y.mean()),
            "mean_pd": float(p.mean()),
            "roc_auc": disc.roc_auc(y, p) if len(np.unique(y)) == 2 else np.nan,
        })
    return pd.DataFrame(rows)


def disparate_impact(tbl: pd.DataFrame, ref_group: str | None = None) -> dict:
    """Approval-rate ratio (four-fifths rule reference: < 0.80 flagged) against the most favoured group."""
    if tbl.empty:
        return {"min_approval_rate_ratio": np.nan, "flagged_groups": [], "reference_group": None}
    ref = ref_group or tbl.loc[tbl["approval_rate"].idxmax(), "group"]
    ref_rate = float(tbl.loc[tbl["group"] == ref, "approval_rate"].iloc[0])
    ratio = tbl["approval_rate"] / ref_rate if ref_rate > 0 else pd.Series(np.nan, index=tbl.index)
    out = tbl[["group", "approval_rate"]].copy()
    out["ratio_vs_reference"] = ratio
    flagged = out.loc[out["ratio_vs_reference"] < 0.8, "group"].tolist()
    return {"reference_group": ref, "min_approval_rate_ratio": float(ratio.min()),
            "flagged_groups": flagged, "table": out.to_dict(orient="records")}
