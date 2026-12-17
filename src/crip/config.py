"""Runtime configuration. Every path is relative to the working directory or set via CRIP_* env vars."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global settings; override with CRIP_<FIELD> environment variables (e.g. CRIP_SEED=7)."""

    model_config = SettingsConfigDict(env_prefix="CRIP_", env_file=".env", extra="ignore")

    seed: int = 42
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")
    # "auto": use real Kaggle CSVs when application_train.csv or .csv.gz exists in raw_dir, else synthetic.
    data_source: Literal["auto", "real", "synthetic"] = "auto"
    synthetic_rows: int = 6000
    synthetic_test_rows: int = 1500
    max_rows: int | None = Field(None, gt=0)  # subsample real train rows for CPU-bound machines
    # Point-in-time filter: keep only MONTHS_BALANCE <= 0 in monthly tables.
    pit_strict: bool = True

    n_splits: int = 5
    val_size: float = 0.2
    test_size: float = 0.2
    n_jobs: int = -1

    woe_min_bin_share: float = 0.05
    woe_max_bins: int = 8
    woe_smoothing: float = 0.5  # zero-cell replacement smoothing; keeps IV finite on pure bins

    optuna_trials: int = 12
    optuna_timeout: int = 240

    def csv_path(self, name: str) -> Path:
        path = self.raw_dir / f"{name}.csv"
        return path if path.is_file() else path.with_suffix(".csv.gz")

    @property
    def is_real(self) -> bool:
        if self.data_source == "real":
            return True
        if self.data_source != "auto":
            return False
        from crip.data.schema import ALL_TABLES

        return all(self.csv_path(name).is_file() for name in ALL_TABLES)


class ScorecardConfig(BaseModel):
    base_score: float = 600.0
    base_odds: float = 50.0  # odds = good : bad at base score
    pdo: float = 20.0  # points to double the odds

    @property
    def factor(self) -> float:
        return self.pdo / float(np.log(2))

    @property
    def offset(self) -> float:
        return self.base_score - self.factor * float(np.log(self.base_odds))


class Assumptions(BaseModel):
    """Simulation assumptions for credit losses. NOT estimated from Home Credit data."""

    lgd_by_contract: dict[str, float] = Field(default_factory=lambda: {"Cash loans": 0.65, "Revolving loans": 0.75})
    default_lgd: float = 0.70
    ccf: float = 0.40  # credit conversion factor on undrawn committed lines
    eir: float = 0.15  # effective interest rate used for discounting
    lifetime_years: int = 3
    sicr_pd_ratio: float = 2.0  # stage 2 if PD_now / PD_origination >= ratio ...
    sicr_pd_abs_increase: float = 0.05  # ... or PD increase >= absolute threshold
    capital_ratio: float = 0.08  # 8% minimum total capital (Basel III)
    sound_ead_total: float = 50_000.0  # synthetic portfolio EAD scale for aggregate ECL
    allow_rate: float = 0.50  # approval capacity used in portfolio ECL (top PD-ranked share)


class CostConfig(BaseModel):
    """Business assumptions for threshold optimisation and expected profit."""

    interest_margin: float = 0.22  # annual net interest margin on performing balance
    lgd: float = 0.65
    funding_cost: float = 0.03
    horizon_years: float = 1.0


class RunConfig(BaseModel):
    name: str = "baseline"
    models: list[str] = Field(
        default_factory=lambda: ["dummy", "logreg", "woe_logreg", "tree", "rf", "gbdt", "xgboost", "lightgbm", "catboost"]
    )
    tune: bool = True
    tune_trials: int = 12
    imbalance: Literal["none", "balanced"] = "balanced"
    calibration: Literal["none", "sigmoid", "isotonic"] = "sigmoid"
    cv_folds: int = 5
    scorecard: ScorecardConfig = Field(default_factory=ScorecardConfig)
