"""API and scoring service integration tests (run against the session-trained registry)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from crip.pipelines.monitor import run_monitoring
from crip.service.api import EXAMPLES_APP, create_app
from crip.service.scoring import ScoringService, ecl_assessment


@pytest.fixture(scope="module")
def monitored(trained):
    report = run_monitoring(trained["settings"])
    return report


@pytest.fixture(scope="module")
def client(trained, monitored):
    return TestClient(create_app(trained["settings"]))


def test_health_and_model_info(client, trained):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    info = client.get("/model/info").json()
    assert info["name"] == trained["result"]["champion"]
    assert info["synthetic"] is True and info["n_features"] > 0
    assert set(info["scorecard"]) >= {"base_score", "base_odds", "pdo"}


def test_score_endpoint_returns_valid_assessment(client):
    r = client.post("/score", json={"application": EXAMPLES_APP})
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 <= body["pd"] <= 1
    assert body["decision"] in ("APPROVE", "DECLINE")
    assert body["grade"] in list("ABCDEF")
    assert body["threshold"] == pytest.approx(client.get("/model/info").json()["threshold"])
    assert isinstance(body["reasons"], list)
    # higher-risk-looking profile should not score lower than the safe one with certainty, but scores must be finite
    safe = dict(EXAMPLES_APP, EXT_SOURCE_2=0.95, EXT_SOURCE_3=0.95, DAYS_EMPLOYED=-6000)
    risky = dict(EXAMPLES_APP, EXT_SOURCE_2=0.02, EXT_SOURCE_3=0.02, DAYS_EMPLOYED=-100)
    p_safe = client.post("/score", json=safe).json()["pd"]
    p_risky = client.post("/score", json=risky).json()["pd"]
    assert p_safe < p_risky


def test_batch_endpoint(client):
    r = client.post("/score/batch", json={"applications": [EXAMPLES_APP, EXAMPLES_APP]})
    assert r.status_code == 200 and len(r.json()) == 2


def test_score_handles_missing_and_unseen_fields(client):
    r = client.post("/score", json={"application": {"AMT_CREDIT": 100000, "NAME_CONTRACT_TYPE": "Cash loans", "UNSEEN_FIELD": "x"}})
    assert r.status_code == 200
    assert 0 <= r.json()["pd"] <= 1


def test_ecl_endpoint_is_flagged_as_assumption_based(client):
    r = client.post("/ecl", json={"pd": 0.08, "drawn": 40000, "undrawn": 10000, "contract_type": "Cash loans"})
    assert r.status_code == 200
    b = r.json()
    assert b["assumption_based"] is True
    assert b["ead"] == pytest.approx(40000 + 0.4 * 10000)
    assert b["ecl_lifetime"] > b["ecl_12m"] > 0
    assert b["stage"] == 1
    # SICR: PD doubled vs origination -> stage 2, lifetime ECL recognised
    r2 = client.post("/ecl", json={"pd": 0.08, "pd_origination": 0.02, "drawn": 40000, "undrawn": 10000}).json()
    assert r2["stage"] in (2, 3) and r2["ecl_recognised"] == pytest.approx(r2["ecl_lifetime"])
    assert client.post("/ecl", json={"pd": 1.5, "drawn": 1}).status_code == 422


def test_policy_endpoint(client):
    ok = client.post("/policy", json={"pd": 0.02, "score": 650, "dti": 0.2, "lti": 2.0}).json()
    bad = client.post("/policy", json={"pd": 0.30, "score": 480, "dti": 0.8, "lti": 6.0}).json()
    assert ok["decision"] == "APPROVE" and bad["decision"] == "DECLINE" and "rules" in ok


def test_governance_benchmark_and_monitoring_endpoints(client, monitored):
    models = client.get("/governance/models").json()
    assert len(models) >= 4 and any(m["role"] == "champion" for m in models)
    bench = client.get("/benchmark/summary").json()
    assert bench["champion"] and len(bench["results"]) >= 4
    mon = client.get("/monitoring/summary").json()
    assert mon["score_psi"] >= 0 and mon["score_psi_band"] in ("stable", "monitor", "shift")
    assert "performance" in mon and "vintage" in mon


def test_scoring_service_single(trained):
    svc = ScoringService(trained["settings"])
    out = svc.score_one(EXAMPLES_APP)
    assert out["model"].startswith(trained["result"]["champion"])
    assert 0 <= out["pd"] <= 1


def test_ecl_assessment_high_pd_goes_to_lifetime():
    base = ecl_assessment(pd=0.002, drawn=50000, undrawn=0, pd_origination=0.002)
    high = ecl_assessment(pd=0.25, drawn=50000, undrawn=0, pd_origination=0.005)
    assert base["stage"] == 1 and high["stage"] == 2
    assert base["ecl_recognised"] == pytest.approx(base["ecl_12m"])
    assert high["ecl_recognised"] == pytest.approx(high["ecl_lifetime"])

def test_scoring_matches_offline(trained, small_data):
    import numpy as np
    from crip.data import schema
    svc = ScoringService(trained["settings"])
    idx = small_data.split.test_idx[:5]
    app = small_data.tables[schema.APPLICATION_TRAIN].iloc[idx].drop(columns="TARGET")
    online = svc.score_applications(app)
    assert online["history_available"].all()
    np.testing.assert_allclose(online["pd"], svc.bundle.predict_proba(small_data.X.iloc[idx]))
    assert svc.score_one(app.iloc[0].to_dict())["reasons"] == online.iloc[0]["reasons"]


def test_payload_and_source(client):
    for obj in [{}, {"AMT_CREDIT": -1}, {"application": EXAMPLES_APP, "top_k_reasons": -1}]:
        assert client.post("/score", json=obj).status_code == 422
    assert client.post("/score/batch", json={}).status_code == 422
    one = client.post("/score", json=EXAMPLES_APP).json()
    batch = client.post("/score/batch", json={"applications": [EXAMPLES_APP]}).json()
    assert one["synthetic"] and not one["history_available"]
    assert batch == [one]
