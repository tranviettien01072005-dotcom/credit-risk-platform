"""Regression checks for local Home Credit runs and serving."""
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from crip.cli import main
from crip.data import schema as S
from crip.data.io import get_dataset
from crip.data.synthetic import generate_dataset
from crip.service.api import create_app


def test_serve_forwards_settings(monkeypatch):
    import uvicorn
    captured = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: captured.append(app))
    main(["serve", "--data-source", "synthetic", "--seed", "0"])
    assert captured[0].state.settings.data_source == "synthetic"
    assert captured[0].state.settings.seed == 0


def test_csv_gzip_sample_streams_children(tmp_path, small_settings, monkeypatch):
    tables = generate_dataset(100, 20, 42)
    for name, frame in tables.items():
        frame.to_csv(tmp_path / f"{name}.csv.gz", index=False)
    read = pd.read_csv

    def check_chunks(path, **kwargs):
        if not path.name.startswith("application_"):
            assert kwargs.get("chunksize")
            kwargs["chunksize"] = 31
        return read(path, **kwargs)

    monkeypatch.setattr(pd, "read_csv", check_chunks)
    settings = small_settings.model_copy(update={"raw_dir": tmp_path, "data_source": "auto", "max_rows": 20})
    subset, info = get_dataset(settings)
    assert info.source == "real"
    assert len(subset[S.APPLICATION_TRAIN]) == 20
    assert len(subset[S.APPLICATION_TEST]) == 20
    keys = set(subset[S.APPLICATION_TRAIN][S.ID]) | set(subset[S.APPLICATION_TEST][S.ID])
    for name in S.ALL_TABLES[2:]:
        key = S.BUREAU_ID if name == S.BUREAU_BALANCE else S.ID
        keep = subset[S.BUREAU][S.BUREAU_ID] if key == S.BUREAU_ID else keys
        expected = tables[name][tables[name][key].isin(keep)]
        assert subset[name][key].tolist() == expected[key].tolist()


def test_dashboard_rejects_stale_results(trained, tmp_path):
    settings = trained["settings"].model_copy(update={"reports_dir": tmp_path})
    path = tmp_path / "dashboard_data.json"
    path.write_text(json.dumps({"meta":{"champion":"dummy:v0","fingerprint":"old"}}))
    client = TestClient(create_app(settings))
    assert client.get("/dashboard/summary").status_code == 409


def test_heterogeneous_batch_matches_single(trained):
    client = TestClient(create_app(trained["settings"]))
    row = {"AMT_CREDIT": 100000}
    other = dict(row, EXT_SOURCE_2=0.5, DAYS_EMPLOYED=-365)
    single = client.post("/score", json=row).json()
    batch = client.post("/score/batch", json={"applications":[row, other]}).json()
    assert batch[0] == single


def test_auto_mode_requires_all_eight_tables(tmp_path, small_settings):
    (tmp_path / "application_train.csv").write_text("SK_ID_CURR,TARGET\n1,0\n", encoding="utf-8")
    settings = small_settings.model_copy(update={"raw_dir": tmp_path, "data_source": "auto"})
    assert settings.is_real is False


def test_registry_strict_json_posix_and_logreg_hyperparams(trained):
    import json
    from crip.governance.registry import ModelRegistry

    reg = ModelRegistry(trained["settings"].artifacts_dir / "registry")
    raw = reg.index_path.read_text(encoding="utf-8")
    entries = json.loads(raw, parse_constant=lambda c: (_ for _ in ()).throw(AssertionError(c)))
    assert all("\\" not in e["path"] for e in entries)
    assert all(len(e.get("artifact_sha256", "")) == 64 for e in entries)
    logreg_entry = next(e for e in entries if e["name"] == "logreg")
    assert logreg_entry["hyperparams"].get("C") != "deprecated"
    assert isinstance(logreg_entry["hyperparams"].get("alpha"), float)


def test_monitoring_vintage_uses_only_test_split(trained, small_data):
    from crip.pipelines.monitor import run_monitoring

    report = run_monitoring(trained["settings"], data=small_data)
    assert report["vintage"]["available"] is True
    total_vintage_n = sum(r["n"] for r in report["vintage"]["monthly"])
    assert total_vintage_n == len(small_data.split.test_idx)


def test_pdp_works_with_scoring_bundle(trained, small_data):
    from crip.explain.xai import pdp_1d
    from crip.service.scoring import ScoringService

    svc = ScoringService(trained["settings"])
    df = pdp_1d(svc.bundle, small_data.X.iloc[small_data.split.test_idx[:40]], "EXT_SOURCE_2", grid_resolution=5)
    assert len(df) > 0 and (df["avg_pd"].between(0, 1)).all()


def test_ecl_endpoint_stage3_uses_full_default(trained):
    client = TestClient(create_app(trained["settings"]))
    res = client.post("/ecl", json={"pd": 0.05, "drawn": 100000, "undrawn": 0, "contract_type": "Cash loans", "default_flag": True})
    assert res.status_code == 200
    body = res.json()
    assert body["stage"] == 3
    assert body["ecl_recognised"] == pytest.approx(0.65 * 100000)
