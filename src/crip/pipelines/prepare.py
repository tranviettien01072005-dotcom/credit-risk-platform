"""Assemble modelling data: cleaned application features + relational aggregates + stratified split."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from crip.config import Settings
from crip.data import schema as S
from crip.data.aggregate import load_or_build_aggregates
from crip.data.io import DatasetInfo, get_dataset
from crip.data.split import Split, make_split
from crip.features.engineering import build_feature_frame, feature_columns

META_COLUMNS = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "AGE_YEARS", "AMT_INCOME_TOTAL", "AMT_CREDIT",
                "AMT_ANNUITY", "AMT_GOODS_PRICE", "EMPLOYED_YEARS", "CNT_FAM_MEMBERS", "DAYS_EMPLOYED"]


@dataclass
class PreparedData:
    X: pd.DataFrame
    y: np.ndarray
    ids: np.ndarray
    meta: pd.DataFrame
    numeric: list[str]
    categorical: list[str]
    split: Split
    info: DatasetInfo
    tables: dict[str, pd.DataFrame]
    tables_test: dict[str, pd.DataFrame] | None = None


def prepare(settings: Settings) -> PreparedData:
    tables, info = get_dataset(settings)
    app_train = tables[S.APPLICATION_TRAIN]
    app_test = tables[S.APPLICATION_TEST]
    agg = load_or_build_aggregates(tables, settings, info.fingerprint)
    train_frame = build_feature_frame(app_train, agg)
    test_frame = build_feature_frame(app_test, agg)
    numeric, categorical = feature_columns(train_frame)
    cols = numeric + categorical
    X = train_frame[cols].copy()
    y = app_train[S.TARGET].to_numpy().astype(int)
    meta = pd.DataFrame({S.ID: app_train[S.ID].to_numpy(), "TARGET": y})
    for c in META_COLUMNS + ["APP_MONTH"]:
        if c in train_frame.columns:
            meta[c] = train_frame[c].to_numpy()
        elif c in app_train.columns:
            meta[c] = app_train[c].to_numpy()
        else:
            meta[c] = np.nan
    split = make_split(y, settings)
    return PreparedData(X=X, y=y, ids=app_train[S.ID].to_numpy(), meta=meta, numeric=numeric, categorical=categorical,
                        split=split, info=info, tables=tables, tables_test={"X": test_frame[cols], "ids": app_test[S.ID].to_numpy()})


def local_folds(split: Split) -> list[tuple[np.ndarray, np.ndarray]]:
    """StratifiedKFold already returns positions relative to the training rows."""
    return split.folds


def subsample_rows(data: PreparedData, n: int | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    if n is None or n >= len(data.X):
        return data.X, data.y
    idx = np.sort(np.random.default_rng(0).choice(len(data.X), n, replace=False))
    return data.X.iloc[idx], data.y[idx]
