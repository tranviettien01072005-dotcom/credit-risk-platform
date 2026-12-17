"""Multi-table relational feature engineering (per customer aggregations).

Strict mode uses histories available through application day (day/month zero).
Future payments on already-due installments are treated as unobserved.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from crip.config import Settings
from crip.data import schema as S


def _ratio(num: pd.Series, den: pd.Series, eps: float = 1e-9) -> pd.Series:
    return num / den.where(den.abs() > eps, np.nan)


def _bureau_features(bureau: pd.DataFrame) -> pd.DataFrame:
    g = bureau.groupby(S.ID, sort=False)
    out = pd.DataFrame(index=g.size().index)
    out["bureau_count"] = g.size()
    active = (bureau["CREDIT_ACTIVE"] == "Active").astype(int)
    out["bureau_active_count"] = active.groupby(bureau[S.ID], sort=False).sum()
    out["bureau_active_ratio"] = _ratio(out["bureau_active_count"], out["bureau_count"])
    out["bureau_types_nunique"] = g["CREDIT_TYPE"].nunique()
    out["bureau_cc_count"] = bureau["CREDIT_TYPE"].eq("Credit card").groupby(bureau[S.ID], sort=False).sum()
    out["bureau_credit_sum"] = g["AMT_CREDIT_SUM"].sum()
    out["bureau_credit_mean"] = g["AMT_CREDIT_SUM"].mean()
    out["bureau_debt_sum"] = g["AMT_CREDIT_SUM_DEBT"].sum()
    out["bureau_debt_mean"] = g["AMT_CREDIT_SUM_DEBT"].mean()
    out["bureau_debt_max"] = g["AMT_CREDIT_SUM_DEBT"].max()
    out["bureau_debt_to_credit"] = _ratio(out["bureau_debt_sum"], out["bureau_credit_sum"])
    out["bureau_overdue_count"] = bureau["AMT_CREDIT_SUM_OVERDUE"].gt(0).groupby(bureau[S.ID], sort=False).sum()
    out["bureau_overdue_max_days"] = g["CREDIT_DAY_OVERDUE"].max()
    out["bureau_overdue_max_amt"] = g["AMT_CREDIT_MAX_OVERDUE"].max()
    out["bureau_annuity_sum"] = g["AMT_ANNUITY"].sum()
    out["bureau_days_credit_mean"] = g["DAYS_CREDIT"].mean()
    out["bureau_days_credit_min"] = g["DAYS_CREDIT"].min()
    out["bureau_days_update_mean"] = g["DAYS_CREDIT_UPDATE"].mean()
    out["bureau_has_overdue"] = (out["bureau_overdue_max_days"] > 0).astype(int)
    out["bureau_overdue_ratio"] = _ratio(g["AMT_CREDIT_SUM_OVERDUE"].sum(), out["bureau_credit_sum"])
    return out


def _bureau_balance_features(bb: pd.DataFrame, bureau: pd.DataFrame) -> pd.DataFrame:
    linked = bb.merge(bureau[[S.BUREAU_ID, S.ID]], on=S.BUREAU_ID, how="inner")
    status_num = linked["STATUS"].astype(str).map({"0": 0, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "C": 0, "X": 0}).fillna(0)
    linked = linked.assign(_st=status_num)
    g = linked.groupby(S.ID, sort=False)
    out = pd.DataFrame(index=g.size().index)
    out["bb_months"] = g.size()
    out["bb_late_months"] = status_num.gt(0).groupby(linked[S.ID], sort=False).sum()
    out["bb_late_ratio"] = _ratio(out["bb_late_months"], out["bb_months"])
    out["bb_max_status"] = g["_st"].max()
    out["bb_max_status5_months"] = status_num.ge(4).groupby(linked[S.ID], sort=False).sum()
    out["bb_mean_status"] = g["_st"].mean()
    out["bb_credit_count"] = g[S.BUREAU_ID].nunique()
    return out


def _previous_features(prev: pd.DataFrame) -> pd.DataFrame:
    g = prev.groupby(S.ID, sort=False)
    out = pd.DataFrame(index=g.size().index)
    out["prev_count"] = g.size()
    status = prev["NAME_CONTRACT_STATUS"]
    for key, label in [("Approved", "approved"), ("Refused", "refused"), ("Canceled", "canceled"), ("Unused offer", "unused")]:
        out[f"prev_{label}_count"] = (status == key).astype(int).groupby(prev[S.ID], sort=False).sum()
    out["prev_refused_ratio"] = _ratio(out["prev_refused_count"], out["prev_count"])
    out["prev_approval_rate"] = _ratio(out["prev_approved_count"], out["prev_count"])
    out["prev_credit_sum"] = g["AMT_CREDIT"].sum(min_count=1)
    out["prev_credit_mean"] = g["AMT_CREDIT"].mean()
    out["prev_credit_max"] = g["AMT_CREDIT"].max()
    out["prev_app_mean"] = g["AMT_APPLICATION"].mean()
    out["prev_annuity_mean"] = g["AMT_ANNUITY"].mean()
    out["prev_days_decision_mean"] = g["DAYS_DECISION"].mean()
    out["prev_days_since_last"] = g["DAYS_DECISION"].max()
    out["prev_cnt_payment_mean"] = g["CNT_PAYMENT"].mean()
    out["prev_cash_count"] = (prev["NAME_CONTRACT_TYPE"] == "Cash loans").astype(int).groupby(prev[S.ID], sort=False).sum()
    out["prev_revolving_count"] = (prev["NAME_CONTRACT_TYPE"] == "Revolving loans").astype(int).groupby(prev[S.ID], sort=False).sum()
    out["prev_credit_to_app_mean"] = _ratio(prev["AMT_CREDIT"], prev["AMT_APPLICATION"]).groupby(prev[S.ID], sort=False).mean()
    out["prev_insured_ratio"] = g["NFLAG_INSURED_ON_APPROVAL"].mean()
    out["prev_repeater_ratio"] = (prev["NAME_CLIENT_TYPE"] == "Repeater").astype(int).groupby(prev[S.ID], sort=False).mean()
    return out


def _pos_features(pos: pd.DataFrame) -> pd.DataFrame:
    g = pos.groupby(S.ID, sort=False)
    out = pd.DataFrame(index=g.size().index)
    out["pos_months"] = g.size()
    out["pos_prev_count"] = g[S.PREV_ID].nunique()
    out["pos_dpd_max"] = g["SK_DPD"].max()
    out["pos_dpd_mean"] = g["SK_DPD"].mean()
    out["pos_dpd_rate"] = (pos["SK_DPD"] > 0).astype(int).groupby(pos[S.ID], sort=False).mean()
    out["pos_dpd_def_max"] = g["SK_DPD_DEF"].max()
    out["pos_future_mean"] = g["CNT_INSTALMENT_FUTURE"].mean()
    out["pos_future_ratio_mean"] = _ratio(pos["CNT_INSTALMENT_FUTURE"], pos["CNT_INSTALMENT"]).groupby(pos[S.ID], sort=False).mean()
    out["pos_completed_ratio"] = (pos["NAME_CONTRACT_STATUS"] == "Completed").astype(int).groupby(pos[S.ID], sort=False).mean()
    out["pos_active_ratio"] = (pos["NAME_CONTRACT_STATUS"] == "Active").astype(int).groupby(pos[S.ID], sort=False).mean()
    return out


def _credit_card_features(cc: pd.DataFrame) -> pd.DataFrame:
    g = cc.groupby(S.ID, sort=False)
    out = pd.DataFrame(index=g.size().index)
    util = _ratio(cc["AMT_BALANCE"], cc["AMT_CREDIT_LIMIT_ACTUAL"])
    out["cc_months"] = g.size()
    out["cc_prev_count"] = g[S.PREV_ID].nunique()
    out["cc_balance_mean"] = g["AMT_BALANCE"].mean()
    out["cc_balance_max"] = g["AMT_BALANCE"].max()
    out["cc_limit_mean"] = g["AMT_CREDIT_LIMIT_ACTUAL"].mean()
    out["cc_util_mean"] = util.groupby(cc[S.ID], sort=False).mean()
    out["cc_util_max"] = util.groupby(cc[S.ID], sort=False).max()
    out["cc_dpd_max"] = g["SK_DPD"].max()
    out["cc_dpd_rate"] = (cc["SK_DPD"] > 0).astype(int).groupby(cc[S.ID], sort=False).mean()
    out["cc_min_payment_ratio"] = _ratio(cc["AMT_INST_MIN_REGULARITY"], cc["AMT_BALANCE"]).groupby(cc[S.ID], sort=False).mean()
    out["cc_payment_ratio"] = _ratio(cc["AMT_PAYMENT_CURRENT"], cc["AMT_BALANCE"]).groupby(cc[S.ID], sort=False).mean()
    out["cc_drawings_sum"] = g["AMT_DRAWINGS_CURRENT"].sum()
    out["cc_atm_drawings_ratio"] = _ratio(cc["AMT_DRAWINGS_ATM_CURRENT"], cc["AMT_DRAWINGS_CURRENT"]).groupby(cc[S.ID], sort=False).mean()
    return out


def _installment_features(inst: pd.DataFrame) -> pd.DataFrame:
    late = inst["DAYS_ENTRY_PAYMENT"] - inst["DAYS_INSTALMENT"]
    paid_known = inst["DAYS_ENTRY_PAYMENT"].notna()
    paid = inst["AMT_PAYMENT"].where(paid_known)
    shortfall = (inst["AMT_INSTALMENT"] - paid).clip(lower=0)
    under = (shortfall > 1).astype(float)
    under = under.where(shortfall.notna())
    g = inst.groupby(S.ID, sort=False)
    out = pd.DataFrame(index=g.size().index)
    out["inst_count"] = g.size()
    out["inst_prev_count"] = g[S.PREV_ID].nunique()
    out["inst_late_rate"] = (late > 0).astype(float).where(paid_known).groupby(inst[S.ID], sort=False).mean()
    out["inst_days_late_max"] = late.groupby(inst[S.ID], sort=False).max()
    out["inst_days_late_mean"] = late.groupby(inst[S.ID], sort=False).mean()
    out["inst_shortfall_rate"] = under.groupby(inst[S.ID], sort=False).mean()
    out["inst_shortfall_sum"] = shortfall.groupby(inst[S.ID], sort=False).sum()
    out["inst_payment_ratio_mean"] = _ratio(paid, inst["AMT_INSTALMENT"]).groupby(inst[S.ID], sort=False).mean()
    out["inst_early_rate"] = (late < 0).astype(float).where(paid_known).groupby(inst[S.ID], sort=False).mean()
    return out


COUNT_LIKE = ("_count", "_months", "_sum", "has_overdue")


def build_aggregates(tables: dict[str, pd.DataFrame], settings: Settings) -> pd.DataFrame:
    """Return one row per SK_ID_CURR with all relational aggregates (customer ids as index)."""
    ids = pd.concat([tables[S.APPLICATION_TRAIN][S.ID], tables[S.APPLICATION_TEST][S.ID]], ignore_index=True)

    bureau = tables[S.BUREAU]
    bb = tables[S.BUREAU_BALANCE]
    cc = tables[S.CREDIT_CARD_BALANCE]
    pos = tables[S.POS_CASH_BALANCE]
    prev = tables[S.PREVIOUS_APPLICATION]
    inst = tables[S.INSTALLMENTS_PAYMENTS]
    if settings.pit_strict:
        bureau = bureau[(bureau["DAYS_CREDIT"] <= 0) & (bureau["DAYS_CREDIT_UPDATE"].isna() | (bureau["DAYS_CREDIT_UPDATE"] <= 0))]
        prev = prev[prev["DAYS_DECISION"] <= 0]
        inst = inst[inst["DAYS_INSTALMENT"] <= 0].copy()
        inst.loc[inst["DAYS_ENTRY_PAYMENT"] > 0, "DAYS_ENTRY_PAYMENT"] = np.nan
        bb = bb[bb[S.MONTHS_BALANCE] <= 0]
        cc = cc[cc[S.MONTHS_BALANCE] <= 0]
        pos = pos[pos[S.MONTHS_BALANCE] <= 0]

    parts = [
        _bureau_features(bureau),
        _bureau_balance_features(bb, bureau),
        _previous_features(prev),
        _pos_features(pos),
        _credit_card_features(cc),
        _installment_features(inst),
    ]
    agg = pd.concat(parts, axis=1).reindex(ids)
    count_cols = [c for c in agg.columns if c.endswith(COUNT_LIKE)]
    agg[count_cols] = agg[count_cols].fillna(0)
    agg.index.name = S.ID
    return agg


def aggregate_cache_path(settings: Settings, fingerprint: str) -> "Path":
    from pathlib import Path

    return Path(settings.processed_dir) / f"agg_{fingerprint}_pit{int(settings.pit_strict)}.parquet"


def load_or_build_aggregates(tables: dict[str, pd.DataFrame], settings: Settings, fingerprint: str) -> pd.DataFrame:
    """Return cached per-customer aggregates for (fingerprint, pit_strict), building & saving on cache miss."""
    path = aggregate_cache_path(settings, fingerprint)
    if path.is_file():
        try:
            agg = pd.read_parquet(path)
            if S.ID in agg.columns:
                agg = agg.set_index(S.ID)
            agg.index.name = S.ID
            return agg
        except (OSError, ValueError):
            pass
    agg = build_aggregates(tables, settings)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        agg.reset_index().to_parquet(tmp, index=False)
        tmp.replace(path)
    except OSError:
        pass
    return agg
