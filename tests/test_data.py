"""Data layer: audit, sentinels, aggregation, point-in-time filter, splits."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crip.data import schema as S
from crip.data.aggregate import build_aggregates
from crip.data.split import make_split
from crip.data.validate import audit_to_markdown, run_audit
from crip.features.engineering import clean_application, feature_columns


def test_audit_has_no_failures_on_synthetic(small_settings, small_data):
    audit = run_audit(small_data.tables, small_settings, source=small_data.info.source)
    fails = [c for c in audit["checks"] if c["status"] == "fail"]
    assert fails == []
    assert audit["target"]["bad"] > 0 and 0 < audit["target"]["bad_rate"] < 0.5
    assert "pass" in audit_to_markdown(audit)


def test_sentinel_converted_and_flagged():
    df = pd.DataFrame({"DAYS_EMPLOYED": [-1000.0, 365243.0], "CODE_GENDER": ["F", "XNA"], "AMT_INCOME_TOTAL": [1, 2]})
    out = clean_application(df)
    assert np.isnan(out.loc[1, "DAYS_EMPLOYED"]) and out.loc[0, "DAYS_EMPLOYED"] == -1000.0
    assert out["DAYS_EMPLOYED_SPECIAL_FLAG"].tolist() == [0, 1]
    assert pd.isna(out.loc[1, "CODE_GENDER"])
    # original frame untouched
    assert df.loc[1, "DAYS_EMPLOYED"] == 365243.0


def test_aggregates_shape_and_pit(small_settings, small_data):
    agg = build_aggregates(small_data.tables, small_settings)
    assert agg.index.is_unique
    assert len(agg) == len(small_data.tables[S.APPLICATION_TRAIN]) + len(small_data.tables[S.APPLICATION_TEST])
    for col in ["bureau_count", "prev_count", "bb_late_ratio", "inst_late_rate", "pos_dpd_max", "cc_util_mean"]:
        assert col in agg.columns
    # point-in-time: monthly tables filtered to MONTHS_BALANCE <= 0
    strict = small_settings.model_copy(update={"pit_strict": True})
    loose = small_settings.model_copy(update={"pit_strict": False})
    a_strict = build_aggregates(small_data.tables, strict)
    a_loose = build_aggregates(small_data.tables, loose)
    for col in ["bb_months", "pos_months", "cc_months"]:
        assert a_loose[col].sum() > a_strict[col].sum()
    assert (a_strict["bb_months"] <= a_loose["bb_months"]).all()


def test_split_is_stratified_disjoint_and_deterministic(small_settings, small_data):
    y = small_data.y
    sp = make_split(y, small_settings)
    tr, va, te = set(sp.train_idx), set(sp.val_idx), set(sp.test_idx)
    assert not (tr & va) and not (tr & te) and not (va & te)
    assert len(tr | va | te) == len(y)
    overall = y.mean()
    for idx in (sp.train_idx, sp.val_idx, sp.test_idx):
        assert abs(y[idx].mean() - overall) < 0.03
    sp2 = make_split(y, small_settings)
    assert np.array_equal(sp.train_idx, sp2.train_idx) and np.array_equal(sp.test_idx, sp2.test_idx)
    # folds only index the training rows
    for tr_idx, va_idx in sp.folds:
        assert tr_idx.max() < len(sp.train_idx) and va_idx.max() < len(sp.train_idx)


def test_feature_columns_exclude_target_and_ids(small_data):
    numeric, categorical = feature_columns(small_data.X)
    allcols = numeric + categorical
    for forbidden in (S.ID, S.TARGET, "APP_MONTH"):
        assert forbidden not in allcols
    assert "EXT_MEAN" in numeric and "NAME_CONTRACT_TYPE" in categorical
    assert len(allcols) == small_data.X.shape[1]


def test_train_and_test_feature_frames_are_disjoint(small_data):
    tr_ids = set(small_data.ids[small_data.split.train_idx])
    te_ids = set(small_data.ids[small_data.split.test_idx])
    assert tr_ids.isdisjoint(te_ids)
    assert list(small_data.tables_test["X"].columns) == list(small_data.X.columns)


def test_payment_history_is_local_and_as_of_application(small_settings, small_data):
    a, b = small_data.ids[:2]
    inst = pd.DataFrame({
        S.ID: [a, a, a, a, b], S.PREV_ID: [1, 1, 1, 1, 2],
        "DAYS_INSTALMENT": [-20, -8, -3, 5, -50],
        "DAYS_ENTRY_PAYMENT": [-18, 0, 1, 3, -10],
        "AMT_INSTALMENT": [100] * 5, "AMT_PAYMENT": [100, 80, 1, 1, 0],
    })
    tables = {**small_data.tables, S.INSTALLMENTS_PAYMENTS: inst}
    agg = build_aggregates(tables, small_settings.model_copy(update={"pit_strict": True}))
    assert agg.loc[a, "inst_count"] == 3
    assert agg.loc[a, "inst_days_late_max"] == 8
    assert agg.loc[a, "inst_days_late_mean"] == 5
    assert agg.loc[b, "inst_days_late_mean"] == 40
    assert agg.loc[a, "inst_shortfall_sum"] == 20
    assert agg.loc[a, "inst_shortfall_rate"] == 0.5
    assert agg.loc[a, "inst_payment_ratio_mean"] == pytest.approx(0.9)
    assert inst.loc[2, "DAYS_ENTRY_PAYMENT"] == 1
    assert (small_data.tables[S.INSTALLMENTS_PAYMENTS]["DAYS_INSTALMENT"] < 0).any()


def test_real_csv_sample_retains_test_history(small_settings, tmp_path):
    from crip.data.io import get_dataset
    from crip.data.synthetic import generate_dataset

    tables = generate_dataset(100, 20, 42)
    assert "AMT_CREDIT_SUM" in tables[S.BUREAU]
    for name, table in tables.items():
        table.to_csv(tmp_path / f"{name}.csv", index=False)
    settings = small_settings.model_copy(update={"data_source": "real", "raw_dir": tmp_path, "max_rows": 20})
    sample, info = get_dataset(settings)
    assert info.source == "real"
    assert len(sample[S.APPLICATION_TRAIN]) == 20
    audit = run_audit(sample, settings)
    assert audit["summary"]["fail"] == 0
    assert all(c["status"] == "pass" for c in audit["checks"] if c["id"].startswith("fk."))
    test_ids = tables[S.APPLICATION_TEST][S.ID]
    expected = tables[S.BUREAU][S.ID].isin(test_ids).sum()
    assert build_aggregates(sample, settings).loc[test_ids, "bureau_count"].sum() == expected > 0


def test_synthetic_cache_detects_changed_values(small_settings, tmp_path, monkeypatch):
    from crip.data.io import _cache_dir, get_dataset

    settings = small_settings.model_copy(update={
        "processed_dir": tmp_path, "synthetic_rows": 100, "synthetic_test_rows": 20, "data_source": "synthetic",
    })
    tables, info = get_dataset(settings)
    app = tables[S.APPLICATION_TRAIN].copy()
    app.loc[90, "AMT_CREDIT"] += 1
    app.to_parquet(_cache_dir(settings) / "application_train.parquet", index=False)
    restored, restored_info = get_dataset(settings)
    assert restored_info.fingerprint == info.fingerprint
    pd.testing.assert_frame_equal(restored[S.APPLICATION_TRAIN], tables[S.APPLICATION_TRAIN])
    def unexpected_generation(*args):
        pytest.fail("Unchanged cache should be reused")

    monkeypatch.setattr("crip.data.io.generate_dataset", unexpected_generation)
    assert get_dataset(settings)[1].fingerprint == info.fingerprint
