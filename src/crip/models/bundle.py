"""Deployable scoring bundle: model + optional calibrator + decision threshold + scorecard config."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from crip.config import ScorecardConfig
from crip.models.calibration import Calibrator
from crip.models.scorecard import grade_from_pd, pd_to_score


@dataclass
class ScoringBundle:
    name: str
    model: Any
    features: list[str]
    scorecard: ScorecardConfig = field(default_factory=ScorecardConfig)
    calibrator: Calibrator | None = None
    threshold: float = 0.5
    metadata: dict = field(default_factory=dict)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = self.model.predict_proba(X[self.features])[:, 1]
        if self.calibrator is not None:
            p = self.calibrator.transform(p)
        return np.clip(p, 1e-6, 1 - 1e-6)

    def score(self, X: pd.DataFrame) -> np.ndarray:
        return pd_to_score(self.predict_proba(X), self.scorecard)

    def decide(self, X: pd.DataFrame) -> np.ndarray:
        return np.where(self.predict_proba(X) < self.threshold, "APPROVE", "DECLINE")

    def assess(self, X: pd.DataFrame, top_k_reasons: int = 3) -> pd.DataFrame:
        """Application-level assessment used by the API: PD, score, grade, decision."""
        p = self.predict_proba(X)
        df = pd.DataFrame({"pd": p, "score": pd_to_score(p, self.scorecard), "grade": grade_from_pd(p),
                           "decision": np.where(p < self.threshold, "APPROVE", "DECLINE")}, index=X.index)
        if self.name == "woe_logreg":
            from crip.models.scorecard import reason_codes

            rc = reason_codes(self.model, X[self.features], top_k=top_k_reasons, cfg=self.scorecard)
            df["reasons"] = rc["reasons"].to_list()
        return df
