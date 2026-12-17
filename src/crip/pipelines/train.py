"""Training + benchmark pipeline: tune on CV folds (train only), select on validation, confirm on test."""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.exceptions import ConvergenceWarning

from crip.config import CostConfig, RunConfig, Settings
from crip.evaluation import stability
from crip.evaluation.business import optimal_threshold, strategy_table
from crip.evaluation.discrimination import decile_analysis, gains_table
from crip.governance.registry import ModelRegistry
from crip.models.bundle import ScoringBundle
from crip.models.calibration import Calibrator
from crip.models.tuning import tune_model
from crip.models.zoo import DEFAULT_PARAMS, build_model, extract_hyperparams, fit_model
from crip.pipelines.evaluate import full_metrics
from crip.pipelines.prepare import PreparedData, local_folds, prepare
from crip.reporting import df_to_markdown


def run_benchmark(settings: Settings | None = None, cfg: RunConfig | None = None,
                  registry: ModelRegistry | None = None, data: PreparedData | None = None) -> dict:
    settings = settings or Settings()
    cfg = cfg or RunConfig()
    data = data or prepare(settings)
    registry = registry or ModelRegistry(Path(settings.artifacts_dir) / "registry")
    reports = Path(settings.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)

    split = data.split
    Xtr, ytr = data.X.iloc[split.train_idx].reset_index(drop=True), data.y[split.train_idx]
    Xva, yva = data.X.iloc[split.val_idx].reset_index(drop=True), data.y[split.val_idx]
    Xte, yte = data.X.iloc[split.test_idx].reset_index(drop=True), data.y[split.test_idx]
    folds = local_folds(split)
    calibration_rows = 0
    if cfg.calibration != "none":
        Xtr, Xcal, ytr, ycal = train_test_split(
            Xtr, ytr, test_size=0.2, random_state=settings.seed, stratify=ytr)
        Xtr = Xtr.reset_index(drop=True)
        calibration_rows = len(ycal)
        cv = StratifiedKFold(settings.n_splits, shuffle=True, random_state=settings.seed)
        folds = list(cv.split(Xtr, ytr))
    cost = CostConfig()
    balanced = cfg.imbalance == "balanced"

    rows, bundles = [], {}
    pred_val, pred_test = {}, {}
    for name in cfg.models:
        t0 = time.time()
        params = dict(DEFAULT_PARAMS[name])
        cv_auc, n_trials = np.nan, 0
        if cfg.tune and name != "dummy":
            params, cv_auc, n_trials = tune_model(
                name, Xtr, ytr, folds, numeric=data.numeric, categorical=data.categorical, settings=settings,
                imbalance_balanced=balanced, n_trials=cfg.tune_trials, timeout=settings.optuna_timeout)
        model = build_model(name, params, numeric=data.numeric, categorical=data.categorical, seed=settings.seed,
                            imbalance_balanced=balanced, n_jobs=settings.n_jobs)
        with warnings.catch_warnings():
            warnings.simplefilter("once", category=ConvergenceWarning)
            model = fit_model(model, Xtr, ytr, name, balanced)
        p_val = model.predict_proba(Xva)[:, 1]
        p_te = model.predict_proba(Xte)[:, 1]

        calibrator = None
        if cfg.calibration != "none" and name != "dummy":
            calibrator = Calibrator(cfg.calibration).fit(model.predict_proba(Xcal)[:, 1], ycal)
            p_val = calibrator.transform(p_val)
            p_te = calibrator.transform(p_te)

        # Match the probability limits used by ScoringBundle in production.
        p_val = np.clip(p_val, 1e-6, 1 - 1e-6)
        p_te = np.clip(p_te, 1e-6, 1 - 1e-6)
        th = float(optimal_threshold(yva, p_val, cost)["threshold"])
        test_metrics = full_metrics(yte, p_te, th, cost)
        val_metrics = full_metrics(yva, p_val, th, cost)

        bundle = ScoringBundle(name=name, model=model, features=list(data.X.columns), scorecard=cfg.scorecard,
                               calibrator=calibrator, threshold=th,
                               metadata={"pit_strict": settings.pit_strict, "cfg": cfg.model_dump(), "data_fingerprint": data.info.fingerprint})
        entry = registry.register(name, bundle, metrics={**test_metrics, "val_roc_auc": val_metrics["roc_auc"]}, hyperparams=extract_hyperparams(name, model),
                                  data_fingerprint=data.info.fingerprint, synthetic=data.info.synthetic,
                                  data_source=data.info.source, seed=settings.seed,
                                  notes=f"calibration={cfg.calibration}; imbalance={cfg.imbalance}")
        bundles[name] = bundle
        pred_val[name] = p_val
        pred_test[name] = p_te
        rows.append({
            "model": name, "version": entry.version, "cv_auc_mean": cv_auc, "optuna_trials": n_trials,
            "val_roc_auc": val_metrics["roc_auc"], "val_expected_profit": val_metrics["expected_profit_per_applicant"],
            "test_roc_auc": test_metrics["roc_auc"], "test_pr_auc": test_metrics["pr_auc"],
            "test_gini": test_metrics["gini"], "test_ks": test_metrics["ks"], "test_brier": test_metrics["brier"],
            "test_logloss": test_metrics["logloss"], "test_ece": test_metrics["ece"],
            "cal_intercept": test_metrics["cal_intercept"], "cal_slope": test_metrics["cal_slope"],
            "threshold": th, "test_approval_rate": test_metrics["approval_rate"],
            "test_bad_rate_approved": test_metrics["bad_rate_approved"],
            "test_expected_profit": test_metrics["expected_profit_per_applicant"],
            "fit_seconds": round(time.time() - t0, 2),
        })

    table = pd.DataFrame(rows)
    # champion = best validation AUC (test set is NOT used for selection); profit breaks ties
    ranked = table.sort_values(["val_roc_auc", "val_expected_profit"], ascending=False)
    champion = str(ranked.iloc[0]["model"])
    champ_version = str(ranked.iloc[0]["version"])
    registry.set_champion(champion, champ_version)
    table["role"] = np.where(table["model"] == champion, "champion", "challenger")

    result = {
        "settings": {"seed": settings.seed, "pit_strict": settings.pit_strict, "n_splits": settings.n_splits,
                     "test_size": settings.test_size, "val_size": settings.val_size},
        "config": cfg.model_dump(),
        "data": data.info.to_dict(),
        "split": {**split.summary(data.y), "fit_rows": len(ytr), "calibration_rows": calibration_rows},
        "champion": champion,
        "results": table.astype(object).where(table.notna(), None).to_dict(orient="records"),
    }
    _write_reports(reports, result, table, data, split, bundles, pred_val, pred_test, champion, yva, yte, cost)
    return result


def _write_reports(reports: Path, result: dict, table: pd.DataFrame, data: PreparedData, split, bundles, pred_val,
                   pred_test, champion: str, yva, yte, cost: CostConfig) -> None:
    (reports / "benchmark.json").write_text(json.dumps(result, indent=2, default=str, allow_nan=False), encoding="utf-8")
    show = ["model", "role", "cv_auc_mean", "val_roc_auc", "test_roc_auc", "test_gini", "test_ks", "test_pr_auc",
            "test_brier", "test_ece", "cal_slope", "threshold", "test_approval_rate", "test_bad_rate_approved",
            "test_expected_profit", "fit_seconds"]
    md = [
        "# Model Benchmark (uniform protocol)",
        "",
        f"- Data: **{data.info.source}** (synthetic={data.info.synthetic}), fingerprint `{data.info.fingerprint}`",
        f"- Development training partition: {len(split.train_idx)} rows, including {result['split']['calibration_rows']} reserved for calibration",
        f"- Validation: {len(split.val_idx)} rows. Test: {len(split.test_idx)} rows. Seed: {split.seed}.",
        f"- Champion selected on validation ROC-AUC: **{champion}** (test set used for confirmation only)",
        f"- Calibration: {result['config']['calibration']}; imbalance: {result['config']['imbalance']}",
        "",
        "> If synthetic=true these numbers validate the pipeline, not real credit performance.",
        "",
        df_to_markdown(table[show]),
        "",
    ]
    (reports / "benchmark.md").write_text("\n".join(md), encoding="utf-8")

    preds_test = pd.DataFrame({"SK_ID_CURR": data.ids[split.test_idx], "y": yte, **pred_test})
    preds_val = pd.DataFrame({"SK_ID_CURR": data.ids[split.val_idx], "y": yva, **pred_val})
    preds_test.to_parquet(reports / "predictions_test.parquet", index=False)
    preds_val.to_parquet(reports / "predictions_val.parquet", index=False)

    p_champ = pred_test[champion]
    th = bundles[champion].threshold
    decile_analysis(yte, p_champ).to_csv(reports / "champion_deciles.csv", index=False)
    gains_table(yte, p_champ).to_csv(reports / "champion_gains.csv", index=False)
    strategy_table(yte, p_champ, cost).to_csv(reports / "champion_strategy.csv", index=False)
    stability.stress_scenarios(yte, p_champ).to_csv(reports / "champion_stress.csv", index=False)
    (reports / "champion.txt").write_text(champion + "\n", encoding="utf-8")
