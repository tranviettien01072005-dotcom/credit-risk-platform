"""Leakage guards: target/label columns never enter X, transformers fit on train only, selection on validation only."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crip.data import schema as S
from crip.evaluation.business import optimal_threshold
from crip.config import CostConfig
from crip.features.engineering import build_feature_frame, feature_columns
from crip.features.woe import WoEEncoder
from crip.models.zoo import build_model, fit_model


def test_target_and_month_never_in_features(small_data):
    numeric, categorical = feature_columns(small_data.X)
    assert S.TARGET not in numeric + categorical
    assert "APP_MONTH" not in numeric + categorical
    assert S.ID not in numeric + categorical
    frame = build_feature_frame(small_data.tables[S.APPLICATION_TRAIN].head(50))
    assert "TARGET" not in feature_columns(frame)[0] + feature_columns(frame)[1]


def test_woe_transform_is_stateless_and_ignores_outlier_batch(small_data):
    sp = small_data.split
    Xtr = small_data.X.iloc[sp.train_idx].reset_index(drop=True)
    Xte = small_data.X.iloc[sp.test_idx].reset_index(drop=True)
    ytr = small_data.y[sp.train_idx]
    enc = WoEEncoder(columns=["EXT_SOURCE_2", "EXT_SOURCE_3"], max_bins=6).fit(Xtr, ytr)
    iv_before = enc.iv().copy()
    a = enc.transform(Xte)
    polluted = pd.concat([Xte, pd.DataFrame({"EXT_SOURCE_2": [1e9] * 500, "EXT_SOURCE_3": [1e9] * 500})], ignore_index=True)
    b = enc.transform(polluted).iloc[: len(Xte)]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    pd.testing.assert_series_equal(iv_before, enc.iv())  # transform never refits


def test_preprocessor_statistics_come_from_train_only(small_data):
    sp = small_data.split
    Xtr = small_data.X.iloc[sp.train_idx][["EXT_SOURCE_2", "AGE_YEARS"]].reset_index(drop=True)
    ytr = small_data.y[sp.train_idx]
    model = build_model("logreg", numeric=["EXT_SOURCE_2", "AGE_YEARS"], categorical=[], seed=0, imbalance_balanced=False)
    model = fit_model(model, Xtr, ytr, "logreg")
    pre = model.named_steps["pre"]
    mean_seen = pre.named_transformers_["num"].named_steps["imp"].statistics_[0]
    assert mean_seen == pytest.approx(Xtr["EXT_SOURCE_2"].dropna().median())
    huge = Xtr.copy()
    huge["EXT_SOURCE_2"] = 1e9
    transformed = pre.transform(huge)[:, 0]
    # standardisation uses the training mean/std: the outlier maps far outside the training range
    assert transformed.max() > 100
    assert pre.named_transformers_["num"].named_steps["imp"].statistics_[0] == pytest.approx(mean_seen)


def test_woe_model_encodes_with_train_bins_only(small_data):
    sp = small_data.split
    Xtr = small_data.X.iloc[sp.train_idx][["EXT_SOURCE_2", "AGE_YEARS"]].reset_index(drop=True)
    ytr = small_data.y[sp.train_idx]
    model = fit_model(build_model("woe_logreg", {"max_bins": 6}, numeric=["EXT_SOURCE_2", "AGE_YEARS"],
                                  categorical=[], seed=0), Xtr, ytr, "woe_logreg")
    edges = {c: model.encoder_.binners_[c].edges_.copy() for c in ["EXT_SOURCE_2", "AGE_YEARS"]}
    test_rows = small_data.X.iloc[sp.test_idx][["EXT_SOURCE_2", "AGE_YEARS"]].head(20)
    p1 = model.predict_proba(test_rows)[:, 1]
    _ = model.predict_proba(pd.concat([test_rows] * 50, ignore_index=True))
    for c in edges:
        assert np.array_equal(edges[c], model.encoder_.binners_[c].edges_)


def test_champion_chosen_on_validation_and_threshold_from_validation(trained):
    settings = trained["settings"]
    res = trained["result"]
    table = pd.DataFrame(res["results"])
    assert res["champion"] == table.sort_values(["val_roc_auc", "val_expected_profit"], ascending=False).iloc[0]["model"]
    val = pd.read_parquet(settings.reports_dir / "predictions_val.parquet")
    for row in res["results"]:
        th = optimal_threshold(val["y"].to_numpy(), val[row["model"]].to_numpy(), CostConfig())["threshold"]
        assert row["threshold"] == pytest.approx(th, abs=1e-9)


def test_reported_test_metrics_match_saved_predictions(trained):
    from crip.pipelines.evaluate import full_metrics

    settings = trained["settings"]
    res = trained["result"]
    te = pd.read_parquet(settings.reports_dir / "predictions_test.parquet")
    for row in res["results"]:
        m = full_metrics(te["y"].to_numpy(), te[row["model"]].to_numpy(), row["threshold"], CostConfig())
        assert row["test_roc_auc"] == pytest.approx(m["roc_auc"], abs=1e-9)
        assert row["test_brier"] == pytest.approx(m["brier"], abs=1e-9)
        assert row["test_expected_profit"] == pytest.approx(m["expected_profit_per_applicant"], abs=1e-9)


def test_registry_marks_single_champion(trained):
    from crip.governance.registry import ModelRegistry

    reg = ModelRegistry(trained["settings"].artifacts_dir / "registry")
    champs = [e for e in reg.entries() if e["role"] == "champion"]
    assert len(champs) == 1 and champs[0]["name"] == trained["result"]["champion"]
    assert champs[0]["synthetic"] is True and champs[0]["data_fingerprint"]

def test_fold_positions_partition_train(small_data):
    from crip.pipelines.prepare import local_folds
    folds = local_folds(small_data.split)
    expected = np.arange(len(small_data.split.train_idx))
    for tr, va in folds:
        np.testing.assert_array_equal(np.sort(np.r_[tr, va]), expected)
    np.testing.assert_array_equal(np.sort(np.concatenate([v for _, v in folds])), expected)


def test_tuned_calibration_uses_reserved_train_rows(small_data, small_settings, tmp_path, monkeypatch):
    from crip.config import RunConfig
    from crip.models.calibration import Calibrator
    from crip.pipelines.train import run_benchmark
    from sklearn.model_selection import train_test_split

    settings = small_settings.model_copy(update={"reports_dir": tmp_path / "reports",
                                                 "artifacts_dir": tmp_path / "artifacts"})
    y = small_data.y[small_data.split.train_idx]
    _, reserved = train_test_split(y, test_size=0.2, random_state=settings.seed, stratify=y)
    fit = Calibrator.fit

    def verify(self, p, target):
        np.testing.assert_array_equal(target, reserved)
        return fit(self, p, target)

    monkeypatch.setattr(Calibrator, "fit", verify)
    cfg = RunConfig(models=["logreg"], tune=True, tune_trials=1, calibration="sigmoid")
    result = run_benchmark(settings, cfg, data=small_data)
    assert result["results"][0]["optuna_trials"] == 1
    assert result["split"]["calibration_rows"] == len(reserved)
