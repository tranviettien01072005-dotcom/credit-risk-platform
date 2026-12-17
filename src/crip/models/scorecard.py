"""Credit scorecard: PD -> score scaling (Base/Base Odds/PDO), grades, scorecard points table, reason codes."""
from __future__ import annotations

import numpy as np
import pandas as pd

from crip.config import ScorecardConfig

EPS = 1e-6

# PD bands -> grades (bank-style A..F; boundaries are policy choices, not estimates)
DEFAULT_PD_BANDS: list[tuple[str, float, float]] = [
    ("A", 0.00, 0.01),
    ("B", 0.01, 0.025),
    ("C", 0.025, 0.05),
    ("D", 0.05, 0.10),
    ("E", 0.10, 0.20),
    ("F", 0.20, 1.01),
]


def pd_to_score(pd_, cfg: ScorecardConfig) -> np.ndarray:
    """Score = Offset + Factor * ln((1 - PD) / PD); Factor = PDO / ln 2; Offset = Base - Factor*ln(BaseOdds)."""
    p = np.clip(np.asarray(pd_, dtype=float), EPS, 1 - EPS)
    odds_good = (1 - p) / p
    return cfg.offset + cfg.factor * np.log(odds_good)


def score_to_pd(score, cfg: ScorecardConfig) -> np.ndarray:
    odds_good = np.exp((np.asarray(score, dtype=float) - cfg.offset) / cfg.factor)
    return 1.0 / (1.0 + odds_good)  # PD = odds_bad/(1+odds_bad) = 1/(1+odds_good)


def grade_from_pd(pd_, bands: list[tuple[str, float, float]] | None = None) -> np.ndarray:
    bands = bands or DEFAULT_PD_BANDS
    p = np.asarray(pd_, dtype=float)
    out = np.full(len(p), bands[-1][0], dtype=object)
    for label, lo, hi in reversed(bands):
        out[(p >= lo) & (p < hi)] = label
    return out


def _bin_sort_key(label: str) -> tuple[int, int, str]:
    s = str(label)
    if s == "MISSING":
        return (2, 0, s)
    if s == "RARE":
        return (1, 0, s)
    if s.startswith("b") and s[1:].isdigit():
        return (0, int(s[1:]), s)
    return (0, 0, s)


def scorecard_table(model, cfg: ScorecardConfig) -> pd.DataFrame:
    """Bin-level points: points_b = base + sum_j (-Factor * beta_j * WoE_jb).
    Base points = Offset - Factor * beta_0. Sum of base + one bin per feature = exact score."""
    if not hasattr(model, "encoder_") or not hasattr(model, "coef_table_"):
        raise TypeError("scorecard_table expects a fitted WoEScorecardModel")
    coefs = dict(zip(model.coef_table_["feature"], model.coef_table_["coefficient"]))
    selected = list(getattr(model, "selected_features_", list(coefs.keys())))
    rows = []
    for feature in selected:
        tbl = model.encoder_.tables_[feature]
        binner = model.encoder_.binners_.get(feature)
        intervals = binner.bin_intervals() if hasattr(binner, "bin_intervals") else {}
        beta = coefs[feature]
        t = tbl.copy()
        t["interval"] = t["bin"].map(lambda b: intervals.get(str(b), str(b)))
        t["coefficient"] = beta
        t["points"] = -cfg.factor * beta * t["woe"]
        t["feature"] = feature
        t["_order"] = t["bin"].map(_bin_sort_key)
        t = t.sort_values("_order").drop(columns="_order")
        rows.append(t[["feature", "bin", "interval", "count", "bad", "good", "bad_rate", "woe", "iv", "coefficient", "points"]])
    table = pd.concat(rows, ignore_index=True)
    base_points = cfg.offset - cfg.factor * float(model.clf_.intercept_[0])
    table.attrs["base_points"] = base_points
    return table


def reason_codes(model, X: pd.DataFrame, top_k: int = 3, cfg: ScorecardConfig | None = None) -> pd.DataFrame:
    """Worst contributions per applicant: points lost against the best bin of each feature."""
    cfg = cfg or ScorecardConfig()
    table = scorecard_table(model, cfg)
    coefs = dict(zip(model.coef_table_["feature"], model.coef_table_["coefficient"]))
    enc = model.encoder_
    selected = list(getattr(model, "selected_features_", list(coefs.keys())))
    best_points = table.groupby("feature")["points"].max().to_dict()
    intervals_by_feature = {
        f: (enc.binners_[f].bin_intervals() if hasattr(enc.binners_[f], "bin_intervals") else {})
        for f in selected
    }
    labels_by_feature = {f: enc.binners_[f].transform(X[f]).to_numpy() for f in selected}
    records = []
    for i in range(len(X)):
        lost = []
        for feature in selected:
            label = labels_by_feature[feature][i]
            pts = -cfg.factor * coefs[feature] * enc.maps_[feature].get(label, 0.0)
            loss = best_points[feature] - pts
            if loss > 0:
                lost.append({"feature": feature, "bin": str(label),
                             "interval": intervals_by_feature[feature].get(str(label), str(label)),
                             "points": float(pts),
                             "points_lost_vs_best_bin": float(loss)})
        lost.sort(key=lambda d: -d["points_lost_vs_best_bin"])
        records.append({"reasons": lost[:top_k]})
    p = model.predict_proba(X)[:, 1]
    out = pd.DataFrame(records, index=X.index)
    out["total_score"] = pd_to_score(p, cfg)
    out["pd"] = p
    out["grade"] = grade_from_pd(p)
    return out
