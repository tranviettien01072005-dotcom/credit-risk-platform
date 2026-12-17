"""Schema-faithful synthetic Home Credit dataset.

WHY: the Kaggle competition data needs credentials that are not available in every environment.
This generator mimics the real schema, missingness and a latent-risk factor that drives both the
target and the child tables, so every pipeline path can be executed and tested end-to-end.
It is ALWAYS reported as `synthetic` in outputs; none of its numbers are real Home Credit results.

Unlike the real data it carries APP_MONTH (months 0..19) so that out-of-time validation,
vintage backtesting and drift monitoring can be demonstrated; the feature builder drops it.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from crip.data import schema as S


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _choice(rng, values, probs, size):
    p = np.asarray(probs, dtype=float)
    return rng.choice(np.asarray(values, dtype=object), size=size, p=p / p.sum())


def _clipped_normal(rng, mu, sigma, size, lo, hi):
    return np.clip(rng.normal(mu, sigma, size), lo, hi)


def _expand(rng, n_owner: int, mean_count: float, max_count: int, prob_zero: float = 0.0) -> np.ndarray:
    counts = np.clip(rng.poisson(mean_count, size=n_owner), 0, max_count)
    if prob_zero > 0:
        counts[rng.random(n_owner) < prob_zero] = 0
    return np.repeat(np.arange(n_owner), counts)


def _applications(rng: np.random.Generator, n: int, start_id: int, months: np.ndarray):
    z = rng.normal(size=n)  # latent risk: higher = riskier (never exposed to models)
    male = rng.random(n) < 0.34
    gender = np.where(male, "M", "F")
    if n > 200:
        gender[rng.choice(n, 4, replace=False)] = S.SENTINEL_GENDER
    age_years = _clipped_normal(rng, 38.0, 11.5, n, 21, 69)
    days_birth = -(age_years * 365.25 + rng.integers(0, 365, n))

    income_type = _choice(rng, ["Working", "Commercial associate", "Pensioner", "State servant", "Unemployed"],
                          [0.55, 0.22, 0.15, 0.07, 0.01], n)
    employed = income_type != "Pensioner"
    years_employed = np.where(employed, np.clip(rng.exponential(7.0, n), 0, 45), np.nan)
    days_employed = np.where(employed, -(years_employed * 365.25), S.SPECIAL_DAYS).astype(float)

    amount_income = np.round(np.clip(rng.lognormal(np.log(150_000), 0.42, n), 25_000, 3_000_000), 0)
    revolving = rng.random(n) < 0.10
    credit = np.where(revolving,
                      amount_income * rng.uniform(0.05, 0.8, n),
                      amount_income * rng.uniform(1.2, 4.5, n))
    credit = np.round(np.clip(credit, 5_000, 4_000_000), 0)
    annuity = np.round(credit / rng.uniform(14, 36, n), 0)
    goods = np.where(revolving, np.nan, np.round(credit * rng.uniform(0.85, 1.0, n), 0))

    education = _choice(rng, ["Secondary / secondary special", "Higher education", "Incomplete higher",
                              "Lower secondary", "Academic degree"], [0.70, 0.24, 0.03, 0.02, 0.01], n)
    low_edu = np.isin(education, ["Secondary / secondary special", "Lower secondary"])

    age_years = -days_birth / 365.25
    logit = (-2.55 + 0.95 * z + 0.38 * male + 0.28 * low_edu + 0.25 * (age_years < 30)
             - 0.18 * (income_type == "Pensioner") + 0.20 * (credit / np.maximum(amount_income, 1) > 3.5))
    p_bad = _sigmoid(logit)
    target = (rng.random(n) < p_bad).astype(int)

    ext = {}
    for name, miss, slope in [("EXT_SOURCE_1", 0.56, 0.20), ("EXT_SOURCE_2", 0.002, 0.22),
                              ("EXT_SOURCE_3", 0.198, 0.20)]:
        v = np.clip(0.52 - slope * z + 0.12 * rng.normal(size=n), 0.005, 0.995)
        v[rng.random(n) < miss] = np.nan
        ext[name] = np.round(v, 6)

    df = pd.DataFrame({
        S.ID: np.arange(start_id, start_id + n),
        "TARGET": target,
        "APP_MONTH": months,
        "NAME_CONTRACT_TYPE": np.where(revolving, "Revolving loans", "Cash loans"),
        "CODE_GENDER": gender,
        "FLAG_OWN_CAR": np.where(rng.random(n) < 0.34, "Y", "N"),
        "FLAG_OWN_REALTY": np.where(rng.random(n) < 0.69, "Y", "N"),
        "CNT_CHILDREN": np.clip(rng.poisson(0.45, n), 0, 6),
        "AMT_INCOME_TOTAL": amount_income,
        "AMT_CREDIT": credit,
        "AMT_ANNUITY": annuity,
        "AMT_GOODS_PRICE": goods,
        "NAME_TYPE_SUITE": _choice(rng, ["Unaccompanied", "Family", "Spouse, partner", "Children", "Other_A",
                                         "Other_B", "Group of people"], [0.80, 0.13, 0.015, 0.005, 0.02, 0.02, 0.01], n),
        "NAME_INCOME_TYPE": income_type,
        "NAME_EDUCATION_TYPE": education,
        "NAME_FAMILY_STATUS": _choice(rng, ["Married", "Single / not married", "Civil marriage", "Separated", "Widow"],
                                      [0.64, 0.15, 0.10, 0.06, 0.05], n),
        "NAME_HOUSING_TYPE": _choice(rng, ["House / apartment", "With parents", "Rented apartment",
                                           "Municipal apartment", "Office apartment", "Co-op apartment"],
                                     [0.70, 0.12, 0.10, 0.05, 0.02, 0.01], n),
        "REGION_POPULATION_RELATIVE": np.round(rng.uniform(0.0003, 0.07, n), 6),
        "DAYS_BIRTH": days_birth.astype(int),
        "DAYS_EMPLOYED": np.round(days_employed, 0),
        "DAYS_REGISTRATION": -rng.uniform(0, 15_000, n).round(1),
        "DAYS_ID_PUBLISH": -rng.integers(0, 5_000, n),
        "OWN_CAR_AGE": np.where(rng.random(n) < 0.66, np.nan, rng.integers(1, 25, n)),
        "FLAG_MOBIL": (rng.random(n) < 0.999).astype(int),
        "FLAG_EMP_PHONE": (rng.random(n) < 0.82).astype(int),
        "FLAG_WORK_PHONE": (rng.random(n) < 0.20).astype(int),
        "FLAG_CONT_MOBILE": (rng.random(n) < 0.998).astype(int),
        "FLAG_PHONE": (rng.random(n) < 0.28).astype(int),
        "FLAG_EMAIL": (rng.random(n) < 0.06).astype(int),
        "OCCUPATION_TYPE": _choice(rng, ["Laborers", "Low-skill Laborers", "Sales staff", "Core staff",
                                         "Managers", "Drivers", "High skill tech staff", "Accountants",
                                         "Cooking staff", "Security staff", "Cleaning staff", "Medicine staff"],
                                  [0.18, 0.10, 0.12, 0.09, 0.08, 0.07, 0.07, 0.06, 0.06, 0.05, 0.06, 0.06], n),
        "CNT_FAM_MEMBERS": (1 + rng.integers(0, 4, n)),
        "REGION_RATING_CLIENT": _choice(rng, [1, 2, 3], [0.35, 0.45, 0.20], n).astype(int),
        "REGION_RATING_CLIENT_W_CITY": _choice(rng, [1, 2, 3], [0.40, 0.42, 0.18], n).astype(int),
        "WEEKDAY_APPR_PROCESS_START": _choice(rng, ["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY",
                                                    "SATURDAY", "SUNDAY"], [0.17, 0.17, 0.17, 0.17, 0.17, 0.08, 0.07], n),
        "HOUR_APPR_PROCESS_START": rng.integers(6, 24, n),
        "REG_REGION_NOT_LIVE_REGION": (rng.random(n) < 0.01).astype(int),
        "LIVE_REGION_NOT_WORK_REGION": (rng.random(n) < 0.22).astype(int),
        "ORGANIZATION_TYPE": _choice(rng, [f"ORG_{i}" for i in range(1, 26)], np.linspace(1, 0.2, 25), n),
        "EXT_SOURCE_1": ext["EXT_SOURCE_1"],
        "EXT_SOURCE_2": ext["EXT_SOURCE_2"],
        "EXT_SOURCE_3": ext["EXT_SOURCE_3"],
        "APARTMENTS_AVG": np.where(rng.random(n) < 0.50, np.nan, np.round(rng.uniform(0.0, 0.6, n), 4)),
        "YEARS_BUILD_AVG": np.where(rng.random(n) < 0.66, np.nan, np.round(rng.uniform(0.0, 1.0, n), 4)),
        "TOTALAREA_MODE": np.where(rng.random(n) < 0.47, np.nan, np.round(rng.uniform(0.0, 1.0, n), 4)),
        "ELEVATORS_AVG": np.where(rng.random(n) < 0.53, np.nan, np.round(rng.uniform(0.0, 0.4, n), 4)),
        "FLOORSMAX_AVG": np.where(rng.random(n) < 0.49, np.nan, np.round(rng.uniform(0.0, 0.5, n), 4)),
        "LIVINGAREA_AVG": np.where(rng.random(n) < 0.50, np.nan, np.round(rng.uniform(0.0, 0.5, n), 4)),
    })
    for i in (3, 6, 8, 18, 20):
        p = {3: 0.94, 6: 0.32, 8: 0.08, 18: 0.16, 20: 0.04}[i]
        df[f"FLAG_DOCUMENT_{i}"] = (rng.random(n) < p).astype(int)
    for suffix, lam in [("HOUR", 0.8), ("DAY", 0.9), ("WEEK", 1.0), ("MON", 1.1), ("QRT", 1.2), ("YEAR", 1.3)]:
        v = rng.poisson(lam, n).astype(float)
        v[rng.random(n) < 0.42] = np.nan
        df[f"AMT_REQ_CREDIT_BUREAU_{suffix}"] = v
    # natural missingness seen in the real application table
    for col, rate in [("AMT_ANNUITY", 0.001), ("AMT_GOODS_PRICE", 0.002), ("CNT_FAM_MEMBERS", 0.0001),
                      ("OCCUPATION_TYPE", 0.31), ("NAME_TYPE_SUITE", 0.002)]:
        if rate > 0.01:
            mask = rng.random(n) < rate
            df[col] = df[col].astype(object)
            df.loc[mask, col] = np.nan
        else:
            mask = rng.random(n) < rate
            df.loc[mask, col] = np.nan
    internal = {"z": z}
    return df, internal


def generate_dataset(n_train: int = 6000, n_test: int = 1500, seed: int = 42) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    months_train = np.repeat(np.arange(16), int(np.ceil(n_train / 16)))[:n_train]
    months_train = rng.permutation(months_train)
    months_test = rng.integers(16, 20, n_test)
    train, int_train = _applications(rng, n_train, 100001, months_train)
    test, int_test = _applications(rng, n_test, max(300001, 100001 + n_train), months_test)
    test = test.drop(columns=["TARGET"])
    z_all = np.concatenate([int_train["z"], int_test["z"]])
    ids_all = np.concatenate([train[S.ID].to_numpy(), test[S.ID].to_numpy()])
    n_all = len(ids_all)

    bureau, bb, prev, pos, cc, inst = _child_tables(rng, z_all, ids_all)
    train["TARGET"] = train["TARGET"].astype(int)
    return {
        S.APPLICATION_TRAIN: train,
        S.APPLICATION_TEST: test,
        S.BUREAU: bureau,
        S.BUREAU_BALANCE: bb,
        S.PREVIOUS_APPLICATION: prev,
        S.POS_CASH_BALANCE: pos,
        S.CREDIT_CARD_BALANCE: cc,
        S.INSTALLMENTS_PAYMENTS: inst,
    }


def _child_tables(rng, z_all, ids_all):
    n_all = len(ids_all)

    # ---------------- bureau + bureau_balance ----------------
    b_idx = _expand(rng, n_all, 2.0, 8, prob_zero=0.15)
    m = len(b_idx)
    z = z_all[b_idx]
    b_sum = np.round(np.clip(rng.lognormal(np.log(180_000), 0.65, m), 3_000, 5_000_000), 0)
    b_active = rng.random(m) < _sigmoid(-0.25 - 0.15 * z)
    b_type = _choice(rng, ["Consumer credit", "Credit card", "Car loan", "Mortgage", "Microloan",
                           "Cash loan (non-consumer)"], [0.55, 0.15, 0.12, 0.07, 0.05, 0.06], m)
    days_credit = -rng.integers(30, 3_000, m)
    overdue_rate = _sigmoid(-3.4 + 0.8 * z)
    overdue_days = np.where(rng.random(m) < overdue_rate, rng.integers(1, 180, m), 0)
    debt_ratio = np.clip(rng.uniform(0.1, 0.9, m) * (1 + 0.12 * z), 0.0, 1.2)
    debt = np.where(b_active, np.round(b_sum * debt_ratio, 0), np.round(b_sum * rng.uniform(0, 0.05, m), 0))
    bureau = pd.DataFrame({
        S.BUREAU_ID: np.arange(5_000_001, 5_000_001 + m),
        S.ID: ids_all[b_idx],
        "CREDIT_ACTIVE": np.where(b_active, "Active", "Closed"),
        "CREDIT_CURRENCY": "currency 1",
        "DAYS_CREDIT": days_credit,
        "CREDIT_DAY_OVERDUE": overdue_days,
        "DAYS_CREDIT_ENDDATE": np.where(rng.random(m) < 0.35, np.nan, (days_credit + rng.integers(180, 2_500, m)).astype(float)),
        "DAYS_ENDDATE_FACT": np.where(b_active, np.nan, -rng.integers(0, 1_500, m).astype(float)),
        "AMT_CREDIT_MAX_OVERDUE": np.round(overdue_days * b_sum * 0.0005, 0),
        "AMT_CREDIT_SUM": b_sum,
        "AMT_CREDIT_SUM_DEBT": debt,
        "AMT_CREDIT_SUM_LIMIT": np.where(b_type == "Credit card", np.round(b_sum * rng.uniform(0.3, 0.9, m), 0), 0.0),
        "AMT_CREDIT_SUM_OVERDUE": np.round(b_sum * rng.integers(1, 4, m) * 0.01 * (overdue_days > 0), 0),
        "CREDIT_TYPE": b_type,
        "DAYS_CREDIT_UPDATE": -rng.integers(0, 365, m),
        "AMT_ANNUITY": np.round(b_sum / rng.uniform(12, 48, m), 0),
    })
    # bureau_balance: monthly status per bureau credit. Months are relative to the current application:
    # negative = before, positive = after (removed when Settings.pit_strict).
    n_credits = m
    hist_len = rng.integers(1, 25, n_credits)
    post_len = np.where(rng.random(n_credits) < 0.25, rng.integers(1, 4, n_credits), 0)
    amounts = hist_len + post_len
    owner = np.repeat(np.arange(n_credits), amounts)
    starts = np.repeat(-hist_len, amounts)
    offsets = np.concatenate([np.arange(a) for a in amounts])
    months_bal = starts + offsets
    zz = z[owner]
    status_u = rng.random(len(owner))
    status = np.full(len(owner), "0", dtype=object)
    p_late = _sigmoid(-3.0 + 0.9 * zz)
    status[(status_u < p_late)] = "1"
    status[(status_u < p_late * 0.45)] = "2"
    status[(status_u < p_late * 0.22)] = "3"
    status[(status_u < p_late * 0.10)] = "4"
    status[(status_u < p_late * 0.04)] = "5"
    closed_mask = ~b_active[owner]
    status[closed_mask & (status_u > 0.25)] = "C"
    bureau_balance = pd.DataFrame({
        S.BUREAU_ID: bureau[S.BUREAU_ID].to_numpy()[owner],
        S.MONTHS_BALANCE: months_bal.astype(int),
        "STATUS": status,
    })

    # ---------------- previous_application ----------------
    p_idx = _expand(rng, n_all, 2.2, 9, prob_zero=0.06)
    p = len(p_idx)
    zp = z_all[p_idx]
    u = rng.random(p)
    p_refused = _sigmoid(-1.55 + 0.55 * zp) * 0.9
    status = np.full(p, "Approved", dtype=object)
    status[u < p_refused] = "Refused"
    status[(u >= p_refused) & (u < p_refused + 0.13)] = "Canceled"
    status[(u >= p_refused + 0.13) & (u < p_refused + 0.20)] = "Unused offer"
    approved = status == "Approved"
    ptype = _choice(rng, ["Cash loans", "Revolving loans", "Consumer loans"], [0.62, 0.15, 0.23], p)
    amt_app = np.round(np.clip(rng.lognormal(np.log(120_000), 0.7, p), 5_000, 3_000_000), 0)
    amt_cred = np.where(approved, np.round(amt_app * rng.uniform(0.6, 1.0, p), 0), np.nan)
    days_dec = -rng.integers(5, 1_800, p)
    cnt_pay = np.where(approved, rng.integers(3, 37, p), np.nan)
    special = np.full(p, float(S.SPECIAL_DAYS))
    real_termination = days_dec + cnt_pay * 30.0
    previous = pd.DataFrame({
        S.PREV_ID: np.arange(3_000_001, 3_000_001 + p),
        S.ID: ids_all[p_idx],
        "NAME_CONTRACT_TYPE": ptype,
        "AMT_ANNUITY": np.round(np.where(approved, amt_cred / rng.uniform(10, 36, p), np.nan), 0),
        "AMT_APPLICATION": amt_app,
        "AMT_CREDIT": amt_cred,
        "AMT_DOWN_PAYMENT": np.where((ptype != "Cash loans") & approved, np.round(amt_app * rng.uniform(0.05, 0.35, p), 0), np.nan),
        "AMT_GOODS_PRICE": np.where(ptype == "Cash loans", np.nan, np.round(amt_app * rng.uniform(0.8, 1.0, p), 0)),
        "WEEKDAY_APPR_PROCESS_START": _choice(rng, ["MONDAY", "TUESDAY", "WEDNESDAY", "THURSDAY", "FRIDAY",
                                                    "SATURDAY", "SUNDAY"], [0.17, 0.17, 0.17, 0.17, 0.17, 0.08, 0.07], p),
        "HOUR_APPR_PROCESS_START": rng.integers(6, 24, p),
        "FLAG_LAST_APPL_PER_CONTRACT": np.where(rng.random(p) < 0.98, "Y", "N"),
        "NFLAG_LAST_APPL_IN_DAY": np.where(rng.random(p) < 0.97, 1, 0),
        "RATE_DOWN_PAYMENT": np.where(rng.random(p) < 0.3, np.nan, np.round(rng.uniform(0, 0.4, p), 4)),
        "RATE_INTEREST_PRIMARY": np.where(rng.random(p) < 0.5, np.nan, 0.15),
        "RATE_INTEREST_PRIVILEGED": np.nan,
        "NAME_CASH_LOAN_PURPOSE": _choice(rng, ["Repairs", "Buying a used car", "Business development", "Education",
                                                "Medicine", "Purchase of electronic goods", "Other"], [0.25, 0.2, 0.15, 0.1, 0.08, 0.12, 0.1], p),
        "NAME_CONTRACT_STATUS": status,
        "DAYS_DECISION": days_dec,
        "NAME_PAYMENT_TYPE": _choice(rng, ["Cash through the bank", "Non-cash from your account", "Cashless from the account of the employer"],
                                     [0.52, 0.43, 0.05], p),
        "CODE_REJECT_REASON": np.where(status == "Refused",
                                        _choice(rng, ["LIMIT", "HC", "SCO", "SCOFR", "VERIF"], [0.3, 0.3, 0.2, 0.1, 0.1], p), "XAP"),
        "NAME_TYPE_SUITE": _choice(rng, ["Unaccompanied", "Family", "Spouse, partner", "Children", "Other_A"],
                                   [0.80, 0.12, 0.03, 0.02, 0.03], p),
        "NAME_CLIENT_TYPE": _choice(rng, ["Repeater", "New", "Refreshed"], [0.74, 0.20, 0.06], p),
        "NAME_GOODS_CATEGORY": _choice(rng, ["Furniture", "Auto", "Electronics", "Mobile", "Construction Materials",
                                             "Clothing", "Jewelry", "Medical"], [0.25, 0.15, 0.2, 0.1, 0.1, 0.08, 0.06, 0.06], p),
        "NAME_PORTFOLIO": _choice(rng, ["POS", "Cash", "Cards"], [0.55, 0.40, 0.05], p),
        "NAME_PRODUCT_TYPE": _choice(rng, ["x-sell", "walk-in"], [0.70, 0.30], p),
        "CHANNEL_TYPE": _choice(rng, ["Stone", "Credit and cash offices", "Country-wide", "Regional / Local", "Contact center"],
                                [0.50, 0.20, 0.18, 0.07, 0.05], p),
        "SELLERPLACE_AREA": rng.integers(-1, 3500, p),
        "NAME_SELLER_INDUSTRY": _choice(rng, ["Connectivity", "Consumer electronics", "Furniture", "Auto technology",
                                              "Construction", "Fashion"], [0.25, 0.2, 0.15, 0.15, 0.15, 0.1], p),
        "CNT_PAYMENT": cnt_pay,
        "NAME_YIELD_GROUP": _choice(rng, ["low_normal", "high", "middle", "low_action"], [0.55, 0.26, 0.10, 0.09], p),
        "PRODUCT_COMBINATION": _choice(rng, ["Cash", "POS household with interest", "POS industry with interest",
                                             "POS mobile with interest", "Card Street"], [0.4, 0.2, 0.15, 0.15, 0.1], p),
        "DAYS_FIRST_DRAWING": np.where(approved, days_dec + 30.0, special),
        "DAYS_FIRST_DUE": np.where(approved, days_dec + 45.0, special),
        "DAYS_LAST_DUE_1ST_VERSION": np.where(approved, real_termination, special),
        "DAYS_LAST_DUE": np.where(approved, real_termination + rng.integers(0, 60, p), special),
        "DAYS_TERMINATION": np.where(approved, real_termination + rng.integers(0, 60, p), special),
        "NFLAG_INSURED_ON_APPROVAL": np.where(approved & (rng.random(p) < 0.15), 1, 0),
    })

    # ---------------- POS_CASH_balance (approved cash previous loans) ----------------
    pos_prev = np.flatnonzero(approved & (ptype == "Cash loans"))
    counts = np.clip(rng.poisson(11.0, len(pos_prev)) + 1, 1, 25)
    post = np.where(rng.random(len(pos_prev)) < 0.15, rng.integers(1, 3, len(pos_prev)), 0)
    amounts = counts + post
    owner_pos = np.repeat(pos_prev, amounts)
    months_pos = np.concatenate([np.arange(-c, e) for c, e in zip(counts, post)])  # -c .. -1, 0 .. e-1
    np_ = len(owner_pos)
    zp_row = zp[owner_pos]
    total_inst = cnt_pay[owner_pos]
    future = np.clip(total_inst + months_pos, 0, None)
    p_dpd = _sigmoid(-4.1 + 0.9 * zp_row)
    dpd = np.where(rng.random(np_) < p_dpd, rng.integers(1, 120, np_), 0)
    dpd = np.where(future == 0, 0, dpd)
    pos_df = pd.DataFrame({
        S.PREV_ID: previous[S.PREV_ID].to_numpy()[owner_pos],
        S.ID: ids_all[p_idx[owner_pos]],
        S.MONTHS_BALANCE: months_pos.astype(int),
        "CNT_INSTALMENT": total_inst,
        "CNT_INSTALMENT_FUTURE": future,
        "NAME_CONTRACT_STATUS": np.where(future == 0, "Completed", "Active"),
        "SK_DPD": dpd,
        "SK_DPD_DEF": np.where(dpd > 0, np.clip(dpd - rng.integers(0, 15, np_), 0, None), 0),
    })

    # ---------------- credit_card_balance (approved revolving previous apps) ----------------
    cc_prev = np.flatnonzero(approved & (ptype == "Revolving loans"))
    if len(cc_prev) == 0:
        cc_prev = np.flatnonzero(approved & (previous["NAME_PORTFOLIO"] == "Cards").to_numpy())
    counts = np.clip(rng.poisson(9.0, len(cc_prev)) + 1, 1, 22)
    post = np.where(rng.random(len(cc_prev)) < 0.15, rng.integers(1, 3, len(cc_prev)), 0)
    amounts = counts + post
    owner_cc = np.repeat(cc_prev, amounts)
    months_cc = np.concatenate([np.arange(-c, e) for c, e in zip(counts, post)])
    nc = len(owner_cc)
    zc = zp[owner_cc]
    limit = np.round(np.clip(rng.lognormal(np.log(120_000), 0.55, nc), 10_000, 2_000_000), 0)
    util = np.clip(rng.beta(2, 2, nc) * (1 + 0.18 * zc), 0.01, 0.995)
    balance = np.round(limit * util, 0)
    p_cc_dpd = _sigmoid(-4.3 + 0.9 * zc)
    cc_dpd = np.where(rng.random(nc) < p_cc_dpd, rng.integers(1, 90, nc), 0)
    drawings = np.round(balance * rng.uniform(0.0, 0.3, nc), 0)
    cc_df = pd.DataFrame({
        S.PREV_ID: previous[S.PREV_ID].to_numpy()[owner_cc],
        S.ID: ids_all[p_idx[owner_cc]],
        S.MONTHS_BALANCE: months_cc.astype(int),
        "AMT_BALANCE": balance,
        "AMT_CREDIT_LIMIT_ACTUAL": limit,
        "AMT_DRAWINGS_ATM_CURRENT": np.round(drawings * rng.uniform(0, 0.4, nc), 0),
        "AMT_DRAWINGS_CURRENT": drawings,
        "AMT_DRAWINGS_OTHER_CURRENT": np.round(drawings * 0.05, 0),
        "AMT_DRAWINGS_POS_CURRENT": np.round(drawings * rng.uniform(0.3, 0.9, nc), 0),
        "AMT_INST_MIN_REGULARITY": np.round(balance * rng.uniform(0.02, 0.08, nc), 0),
        "AMT_PAYMENT_CURRENT": np.round(balance * rng.uniform(0.02, 0.15, nc), 0),
        "AMT_PAYMENT_TOTAL_CURRENT": np.round(balance * rng.uniform(0.02, 0.15, nc), 0),
        "AMT_RECEIVABLE_PRINCIPAL": np.round(balance * 0.9, 0),
        "AMT_RECIVABLE": np.round(balance * 0.95, 0),
        "AMT_TOTAL_RECEIVABLE": balance,
        "CNT_DRAWINGS_ATM_CURRENT": rng.poisson(0.5, nc),
        "CNT_DRAWINGS_CURRENT": rng.poisson(1.2, nc),
        "CNT_DRAWINGS_OTHER_CURRENT": rng.poisson(0.1, nc),
        "CNT_DRAWINGS_POS_CURRENT": rng.poisson(0.8, nc),
        "CNT_INSTALMENT_MATURE_CUM": rng.integers(0, 24, nc),
        "NAME_CONTRACT_STATUS": np.where(rng.random(nc) < 0.1, "Completed", "Active"),
        "SK_DPD": cc_dpd,
        "SK_DPD_DEF": np.where(cc_dpd > 0, np.clip(cc_dpd - rng.integers(0, 15, nc), 0, None), 0),
    })
    if len(cc_prev) == 0:
        cc_df = cc_df.iloc[0:0]

    # ---------------- installments_payments (approved previous applications) ----------------
    appr = np.flatnonzero(approved)
    k = np.clip(cnt_pay[appr].astype(int), 3, 24)
    owner_i = np.repeat(appr, k)
    num = np.concatenate([np.arange(1, kk + 1) for kk in k])
    ni = len(owner_i)
    zi = zp[owner_i]
    credit_i = amt_cred[owner_i]
    kk_row = cnt_pay[owner_i]
    amt_inst = np.round(credit_i / np.maximum(kk_row, 1), 0)
    days_inst = days_dec[owner_i] + 30 * num  # counted from the previous application date
    p_late = _sigmoid(-3.2 + 0.8 * zi)
    late = np.where(rng.random(ni) < p_late, rng.integers(1, 45, ni), -rng.integers(0, 4, ni))
    entry = days_inst + late
    p_short = _sigmoid(-4.0 + 0.8 * zi)
    shortfall = np.where(rng.random(ni) < p_short, rng.uniform(0.05, 0.6, ni), 0.0)
    paid = np.round(amt_inst * (1 - shortfall), 0)
    entry = entry.astype(float)
    entry[rng.random(ni) < 0.03] = np.nan  # not paid yet
    inst_df = pd.DataFrame({
        S.PREV_ID: previous[S.PREV_ID].to_numpy()[owner_i],
        S.ID: ids_all[p_idx[owner_i]],
        "NUM_INSTALMENT_VERSION": rng.integers(0, 4, ni),
        "NUM_INSTALMENT_NUMBER": num,
        "DAYS_INSTALMENT": days_inst,
        "DAYS_ENTRY_PAYMENT": entry,
        "AMT_INSTALMENT": amt_inst,
        "AMT_PAYMENT": np.where(np.isnan(entry), np.nan, paid),
    })
    return bureau, bureau_balance, previous, pos_df, cc_df, inst_df
