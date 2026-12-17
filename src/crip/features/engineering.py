"""Application-table cleaning and feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd

from crip.data import schema as S

NON_FEATURE_COLUMNS = {S.ID, S.TARGET, "APP_MONTH"}


def clean_application(app: pd.DataFrame) -> pd.DataFrame:
    """Copy and normalise sentinel values without changing row count or order."""
    df = app.copy()
    for col in ("DAYS_EMPLOYED",):
        if col in df.columns:
            sentinel = df[col] == S.SPECIAL_DAYS
            df["DAYS_EMPLOYED_SPECIAL_FLAG"] = sentinel.astype(int)
            df.loc[sentinel, col] = np.nan
    if "CODE_GENDER" in df.columns:
        df.loc[df["CODE_GENDER"] == S.SENTINEL_GENDER, "CODE_GENDER"] = np.nan
    return df


def add_application_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    def col(name):
        return out[name] if name in out.columns else None

    income, credit, annuity, goods = col("AMT_INCOME_TOTAL"), col("AMT_CREDIT"), col("AMT_ANNUITY"), col("AMT_GOODS_PRICE")

    def ratio(num, den):
        if num is None or den is None:
            return None
        return num / den.replace(0, np.nan)

    if "DAYS_BIRTH" in out:
        out["AGE_YEARS"] = -out["DAYS_BIRTH"] / 365.25
    if "DAYS_EMPLOYED" in out:
        out["EMPLOYED_YEARS"] = -out["DAYS_EMPLOYED"] / 365.25
        if "AGE_YEARS" in out:
            out["EMPLOYMENT_TO_AGE"] = out["EMPLOYED_YEARS"] / out["AGE_YEARS"]
    if col("CNT_FAM_MEMBERS") is not None:
        members = out["CNT_FAM_MEMBERS"].replace(0, np.nan)
        if income is not None:
            out["INCOME_PER_FAMILY_MEMBER"] = income / members
        if col("CNT_CHILDREN") is not None:
            out["CHILDREN_RATIO"] = out["CNT_CHILDREN"] / members
    for name, num, den in [("CREDIT_TO_INCOME", credit, income), ("ANNUITY_TO_INCOME", annuity, income),
                           ("GOODS_TO_INCOME", goods, income), ("CREDIT_TO_ANNUITY", credit, annuity),
                           ("CREDIT_TO_GOODS", credit, goods), ("ANNUITY_TO_CREDIT", annuity, credit)]:
        r = ratio(num, den)
        if r is not None:
            out[name] = r

    ext_cols = [c for c in ("EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3") if c in out]
    if ext_cols:
        ext = out[ext_cols]
        out["EXT_MEAN"] = ext.mean(axis=1)
        out["EXT_MIN"] = ext.min(axis=1)
        out["EXT_MAX"] = ext.max(axis=1)
        out["EXT_STD"] = ext.std(axis=1)
        out["EXT_AVAILABLE_COUNT"] = ext.notna().sum(axis=1)
        if {"EXT_SOURCE_2", "EXT_SOURCE_3"} <= set(ext_cols):
            out["EXT_2_X_3"] = out["EXT_SOURCE_2"] * out["EXT_SOURCE_3"]
        if {"EXT_SOURCE_1", "EXT_SOURCE_2"} <= set(ext_cols):
            out["EXT_1_X_2"] = out["EXT_SOURCE_1"] * out["EXT_SOURCE_2"]
        if {"EXT_SOURCE_1", "EXT_SOURCE_3"} <= set(ext_cols):
            out["EXT_1_X_3"] = out["EXT_SOURCE_1"] * out["EXT_SOURCE_3"]

    doc_cols = [c for c in out.columns if c.startswith("FLAG_DOCUMENT_")]
    if doc_cols:
        out["DOCS_PROVIDED_COUNT"] = out[doc_cols].sum(axis=1, min_count=1)
    req_cols = [c for c in out.columns if c.startswith("AMT_REQ_CREDIT_BUREAU_")]
    if req_cols:
        out["BUREAU_ENQUIRIES_SUM"] = out[req_cols].sum(axis=1, min_count=1)
        out["BUREAU_ENQUIRIES_MAX"] = out[req_cols].max(axis=1)
    return out


def build_feature_frame(
    app: pd.DataFrame,
    aggregates: pd.DataFrame | None = None,
    *,
    keep_ids: bool = True,
) -> pd.DataFrame:
    """Combine cleaned application features with customer aggregates (joined on SK_ID_CURR)."""
    df = add_application_features(clean_application(app))
    if aggregates is not None and not aggregates.empty:
        agg = aggregates.reset_index().rename(columns={"index": S.ID})
        if S.ID in df.columns:
            df = df.merge(agg, on=S.ID, how="left")
    if not keep_ids and S.ID in df.columns:
        df = df.drop(columns=[S.ID])
    return df


def feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return (numeric, categorical) feature columns, excluding ids, target and synthetic-only columns."""
    excluded = set(NON_FEATURE_COLUMNS) | {c for c in df.columns if c in NON_FEATURE_COLUMNS}
    cols = [c for c in df.columns if c not in excluded]
    numeric = [c for c in cols if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])]
    categorical = [c for c in cols if c not in numeric]
    return numeric, categorical
