"""Smoke test every model in the zoo fits and predicts valid probabilities with tiny params."""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from crip.models.zoo import MODEL_NAMES, build_model, fit_model

TINY = {"catboost": {"iterations": 25}, "rf": {"n_estimators": 25}, "gbdt": {"max_iter": 25},
        "xgboost": {"n_estimators": 25}, "lightgbm": {"n_estimators": 25}, "tree": {"max_depth": 3}}


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_model_fits_and_predicts_probabilities(small_data, name):
    sp = small_data.split
    n = 400
    Xtr = small_data.X.iloc[sp.train_idx].head(n).reset_index(drop=True)
    ytr = small_data.y[sp.train_idx][:n]
    if len(np.unique(ytr)) < 2:
        pytest.skip("subset has one class")
    Xte = small_data.X.iloc[sp.test_idx].head(40).reset_index(drop=True)
    model = build_model(name, TINY.get(name), numeric=small_data.numeric, categorical=small_data.categorical,
                        seed=0, imbalance_balanced=True, n_jobs=2)
    model = fit_model(model, Xtr, ytr, name, True)
    p = model.predict_proba(Xte)[:, 1]
    assert p.shape == (len(Xte),) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()


def test_explain_single_for_linear_and_tree_champions(small_data):
    from crip.explain.xai import explain_single

    sp = small_data.split
    Xtr = small_data.X.iloc[sp.train_idx].tail(500).reset_index(drop=True)
    ytr = small_data.y[sp.train_idx][-500:]
    Xrows = small_data.X.iloc[sp.test_idx].head(8).reset_index(drop=True)
    for name in ("logreg", "tree"):
        model = build_model(name, TINY.get(name), numeric=small_data.numeric, categorical=small_data.categorical,
                            seed=0, imbalance_balanced=True, n_jobs=2)
        model = fit_model(model, Xtr, ytr, name, True)
        seen = 0
        for i in range(len(Xrows)):
            reasons = explain_single(model, name, Xrows.iloc[[i]], top_k=3)
            assert isinstance(reasons, list) and len(reasons) <= 3
            for r in reasons:
                key = "contribution_probability" if name == "tree" else "contribution_logodds"
                assert set(r) == {"feature", key, "direction", "method"}
                assert r[key] > 0 and r["direction"] == "increases PD"
                seen += len(reasons)
        assert seen > 0
    assert explain_single(None, "dummy", Xrows.iloc[[0]]) == []
    assert explain_single(None, "woe_logreg", Xrows.iloc[[0]]) == []


def test_analysis_end_to_end(trained):
    from crip.pipelines.analyze import run_analysis

    settings = trained["settings"]
    payload = run_analysis(settings, shap_sample=80)
    reports = settings.reports_dir
    for f in ("dashboard_data.json", "feature_selection.csv", "ablation.csv", "scorecard.csv",
              "calibration_report.csv", "model_card.md", "xai_report.md", "fairness.md", "portfolio_risk.md"):
        assert (reports / f).exists(), f
    dash = payload
    assert len(dash["feature_selection"]["top25"]) == 25
    assert len(dash["feature_selection"]["ablation"]) == 14  # 7 cumulative steps x 2 models
    assert dash["risk"]["assumption_based"] is True
    assert dash["risk"]["portfolio"]["ecl_12m_base_stage1"] > 0
    assert len(dash["xai"]["global"]) > 0 and dash["xai"]["local"]["highest_risk"]["top_contributions"]
    assert len(dash["calibration"]["summary"]) >= 4
    assert dash["scorecard"]["base_points"] > 0 and len(dash["scorecard"]["bins"]) > 40
    assert "Model Card" in dash["governance"]["model_card"]
    # strict JSON: no NaN/Infinity constants (note: the word "NaN" may appear inside audit text)
    import json

    raw = (reports / "dashboard_data.json").read_text(encoding="utf-8")

    def _reject(token):
        raise AssertionError(f"non-strict JSON constant {token}")

    json.loads(raw, parse_constant=_reject)
    client = TestClient(__import__("crip.service.api", fromlist=["create_app"]).create_app(settings))
    r = client.get("/dashboard/summary")
    assert r.status_code == 200 and r.json()["meta"]["champion"] == dash["meta"]["champion"]
