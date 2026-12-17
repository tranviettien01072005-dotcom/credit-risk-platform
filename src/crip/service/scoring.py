"""Scoring service: loads the champion bundle and scores raw application rows."""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
import pandas as pd

from crip.config import Assumptions, Settings
from crip.features.engineering import build_feature_frame
from crip.governance.registry import ModelRegistry
from crip.models.scorecard import grade_from_pd


class ScoringService:
    def __init__(self, settings: Settings | None = None, registry: ModelRegistry | None = None, name: str | None = None):
        self.settings = settings or Settings()
        self.registry = registry or ModelRegistry(Path(self.settings.artifacts_dir) / "registry")
        if name is None:
            self.entry = self.registry.champion()
            self.bundle, _ = self.registry.load(self.entry["name"], self.entry["version"])
        else:
            match = next((e for e in reversed(self.registry.entries()) if e["name"] == name), None)
            if match is None:
                raise KeyError(f"model {name!r} not in registry")
            self.entry = match
            self.bundle, _ = self.registry.load(self.entry["name"], self.entry["version"])

    @cached_property
    def _explainer(self):
        from crip.explain.xai import build_explainer

        return build_explainer(self.bundle.model, self.entry["name"])

    @cached_property
    def history(self):
        from crip.data import schema as S
        from crip.data.aggregate import aggregate_cache_path, load_or_build_aggregates
        from crip.data.io import get_dataset

        settings = self.settings.model_copy(update={
            "pit_strict": self.bundle.metadata.get("pit_strict", self.settings.pit_strict)})
        cache = aggregate_cache_path(settings, self.entry["data_fingerprint"])
        if cache.is_file():
            try:
                agg = pd.read_parquet(cache)
                if S.ID in agg.columns:
                    agg = agg.set_index(S.ID)
                agg.index.name = S.ID
                return agg
            except (OSError, ValueError):
                pass
        tables, info = get_dataset(self.settings)
        if info.fingerprint != self.entry["data_fingerprint"]:
            raise ValueError("Dataset does not match the model fingerprint")
        return load_or_build_aggregates(tables, settings, info.fingerprint)

    def score_applications(self, app: pd.DataFrame, top_k_reasons: int = 3) -> pd.DataFrame:
        from crip.explain.xai import explain_batch

        app = app.reset_index(drop=True)
        ids = app.get("SK_ID_CURR")
        history = self.history if ids is not None and ids.notna().any() else None
        # Never accept client overrides for locally computed history.
        app = app.drop(columns=app.filter(regex=r"^(bureau|bb|prev|pos|cc|inst)_").columns)
        X = build_feature_frame(app, history).reindex(columns=self.bundle.features)
        out = self.bundle.assess(X, top_k_reasons=top_k_reasons)
        out.insert(0, "model", f"{self.entry['name']}:{self.entry['version']}")
        out["threshold"] = self.bundle.threshold
        out["synthetic"] = self.entry["synthetic"]
        out["data_source"] = self.entry["data_source"]
        out["history_available"] = ids.isin(history.index) if history is not None else False
        if "reasons" not in out:
            out["reasons"] = explain_batch(
                self.bundle.model, self.entry["name"], X, top_k=top_k_reasons, explainer=self._explainer
            )
        return out

    def score_one(self, application: dict, top_k_reasons: int = 3) -> dict:
        return self.score_applications(pd.DataFrame([application]), top_k_reasons).to_dict("records")[0]

    def model_info(self) -> dict:
        return {"calibrated": self.bundle.calibrator is not None, "name": self.entry["name"], "version": self.entry["version"], "data_source": self.entry["data_source"],
                "synthetic": self.entry["synthetic"], "data_fingerprint": self.entry["data_fingerprint"],
                "seed": self.entry["seed"], "threshold": float(self.bundle.threshold),
                "scorecard": self.bundle.scorecard.model_dump(), "n_features": len(self.bundle.features),
                "metrics": self.entry.get("metrics", {})}


def ecl_assessment(pd: float, drawn: float, undrawn: float = 0.0, contract_type: str = "Cash loans",
                   pd_origination: float | None = None, days_past_due: int = 0, default_flag: bool = False,
                   assumptions: Assumptions | None = None) -> dict:
    """Simulated ECL single-application assessment; every assumption is flagged in the response."""
    from crip.risk import engine

    a = assumptions or Assumptions()
    lgd = float(a.lgd_by_contract.get(contract_type, a.default_lgd))
    ead_ = float(engine.ead(drawn, undrawn, a.ccf))
    stage = int(engine.ifrs9_stage([pd], [pd_origination if pd_origination is not None else pd], [days_past_due],
                                   [default_flag], a)[0])
    e12 = float(engine.ecl_12m(pd, lgd, ead_, a.eir))
    life = engine.ecl_lifetime([pd], [lgd], [ead_], a.eir, a.lifetime_years)
    e_life = float(life["ecl_lifetime"][0])
    e_rec = e12 if stage == 1 else (e_life if stage == 2 else lgd * ead_)
    return {"stage": stage, "pd": pd, "lgd": lgd, "ead": ead_, "ccf": a.ccf, "eir": a.eir,
            "ecl_12m": e12, "ecl_lifetime": e_life,
            "ecl_recognised": float(e_rec),
            "assumption_based": True,
            "note": "Stage 1 uses 12m ECL, Stage 2 uses lifetime ECL, Stage 3 (defaulted) uses PD=100% (LGD*EAD). "
                    "LGD/CCF/EIR/staging thresholds are simulation assumptions, not estimated or validated on Home Credit."}
