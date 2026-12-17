from __future__ import annotations

import pytest

from crip.config import Settings


@pytest.fixture(scope="session")
def small_settings(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("crip")
    return Settings(
        seed=42, synthetic_rows=900, synthetic_test_rows=200, raw_dir=tmp / "raw", processed_dir=tmp / "processed",
        artifacts_dir=tmp / "artifacts", reports_dir=tmp / "reports", n_splits=3, optuna_trials=2, optuna_timeout=5,
    )


@pytest.fixture(scope="session")
def small_data(small_settings):
    from crip.pipelines.prepare import prepare

    return prepare(small_settings)


@pytest.fixture(scope="session")
def trained(small_settings, small_data):
    from crip.config import RunConfig
    from crip.pipelines.train import run_benchmark

    cfg = RunConfig(models=["dummy", "logreg", "woe_logreg", "tree"], tune=False, calibration="none")
    result = run_benchmark(small_settings, cfg, data=small_data)
    return {"settings": small_settings, "data": small_data, "result": result}
