"""Banking risk engine: PD -> LGD -> EAD -> ECL, IFRS 9 style staging, RWA (SA and IRB retail formula), policy.

HONESTY CONTRACT
- PD is the only component estimated from data (the model).
- LGD, CCF, EIR, staging thresholds and the Basel mapping are ASSUMPTIONS / SIMULATIONS configured in
  `Assumptions`. Home Credit has no recovery, exposure-at-default or SICR history, so nothing here is
  validated as IFRS 9 compliant or approved by a regulator.
- Every function names what is assumed vs computed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from crip.config import Assumptions

EPS = 1e-9


# --------------------------------------------------------------------------------------- LGD / EAD
def workout_lgd(recoveries: dict[float, float], ead: float, eir: float) -> dict:
    """LGD = 1 - PV(recoveries)/EAD, PV = sum_t recovery_t / (1 + EIR)^t, t in years."""
    pv = sum(cf / (1 + eir) ** t for t, cf in recoveries.items())
    lgd = 1.0 - pv / max(ead, EPS)
    return {"pv_recoveries": float(pv), "ead": float(ead), "lgd": float(np.clip(lgd, 0.0, 1.0))}


def ccf_from_changes(drawn_before, drawn_default, undrawn_before) -> float:
    """Empirical CCF = (Drawn_default - Drawn_before) / Undrawn_before, clipped to [0, 1]."""
    delta = np.asarray(drawn_default, dtype=float) - np.asarray(drawn_before, dtype=float)
    undrawn = np.asarray(undrawn_before, dtype=float)
    num = np.nansum(delta)
    den = np.nansum(undrawn)
    return float(np.clip(num / den, 0.0, 1.0)) if den > EPS else float("nan")


def ead(drawn, undrawn, ccf: float):
    """EAD = Drawn + CCF * Undrawn committed but unused amount."""
    return np.asarray(drawn, dtype=float) + ccf * np.asarray(undrawn, dtype=float)


def lgd_by_contract(contract_type, assumptions: Assumptions) -> np.ndarray:
    mapping = assumptions.lgd_by_contract
    return np.array([mapping.get(c, assumptions.default_lgd) for c in np.asarray(contract_type, dtype=object)])


# ------------------------------------------------------------------------------------------ ECL
def ecl_12m(pd_12m, lgd, ead_, eir: float, timing_months: float = 6.0):
    """12-month ECL = PD_12m * LGD * EAD * (1 + EIR)^(-timing/12)  (timing is an assumption)."""
    df = (1.0 + eir) ** (-timing_months / 12.0)
    return np.asarray(pd_12m, dtype=float) * np.asarray(lgd, dtype=float) * np.asarray(ead_, dtype=float) * df


def ecl_lifetime(pd_12m, lgd, ead_, eir: float, years: int = 3) -> dict:
    """Lifetime ECL under constant hazard: sum_t PD_t(marginal) * LGD * EAD * (1+EIR)^(-t/12),
    and lifetime PD = 1 - prod_t (1 - h_month). Vectorised over applicants."""
    pd_12m = np.atleast_1d(np.clip(np.asarray(pd_12m, dtype=float), 0.0, 1.0))
    h = 1.0 - (1.0 - pd_12m) ** (1.0 / 12.0)
    t = np.arange(1, years * 12 + 1)
    disc = (1.0 + eir) ** (-t / 12.0)
    marginal = (1.0 - h[:, None]) ** (t[None, :] - 1) * h[:, None]
    survival = (1.0 - h) ** 12 * 1.0
    expected_t = (marginal * disc[None, :]).sum(axis=1)  # PD-weighted discount factor summed over months
    ecl = expected_t * np.asarray(lgd, dtype=float) * np.asarray(ead_, dtype=float)
    lifetime_pd = 1.0 - (1.0 - h) ** (years * 12)
    return {"ecl_lifetime": ecl, "lifetime_pd": lifetime_pd, "annual_survival": survival,
            "cumulative_discount_pd": expected_t}


# --------------------------------------------------------------------------------- IFRS 9 staging
def ifrs9_stage(pd_now, pd_origination, days_past_due=0, default_flag=False, assumptions: Assumptions | None = None):
    """SIMULATED staging rules: 3 = default/90+ DPD; 2 = SICR (30+ DPD or PD increase vs origination);
    1 = otherwise. SICR definition is an assumption, not an IFRS 9 certification."""
    a = assumptions or Assumptions()
    pd_now = np.asarray(pd_now, dtype=float)
    pd_orig = np.asarray(pd_origination, dtype=float)
    dpd = np.asarray(days_past_due, dtype=float)
    dflt = np.asarray(default_flag, dtype=bool)
    stage = np.ones(len(pd_now), dtype=int)
    ratio = pd_now / np.maximum(pd_orig, 1e-4)
    sicr = (pd_now - pd_orig >= a.sicr_pd_abs_increase) | (ratio >= a.sicr_pd_ratio) | (dpd > 30)
    stage[sicr] = 2
    stage[(dpd > 90) | dflt] = 3
    return stage


def portfolio_ecl(df: pd.DataFrame, assumptions: Assumptions, pd_col: str = "pd", ead_col: str = "ead",
                  stage_col: str = "stage", lgd_col: str | None = None) -> pd.DataFrame:
    """Recognised ECL: Stage 1 -> 12-month, Stage 2 -> lifetime, Stage 3 (defaulted, PD=1) -> LGD * EAD.
    Adds per-row columns and totals in .attrs."""
    out = df.copy()
    lgd = out[lgd_col].to_numpy(float) if lgd_col else np.full(len(out), assumptions.default_lgd)
    ead_vals = out[ead_col].to_numpy(float)
    stages = out[stage_col].to_numpy()
    out["lgd"] = lgd
    out["ecl_12m"] = ecl_12m(out[pd_col], lgd, ead_vals, assumptions.eir)
    life = ecl_lifetime(out[pd_col], lgd, ead_vals, assumptions.eir, assumptions.lifetime_years)
    out["ecl_lifetime"] = life["ecl_lifetime"]
    out["lifetime_pd"] = life["lifetime_pd"]
    out["ecl_stage3"] = lgd * ead_vals  # defaulted exposure: PD = 1.0, LGD already reflects discounted recoveries
    out["ecl_recognised"] = np.where(stages == 1, out["ecl_12m"], np.where(stages == 2, out["ecl_lifetime"], out["ecl_stage3"]))
    summary = out.groupby(stage_col).agg(exposure=(ead_col, "sum"), n=(pd_col, "size"), avg_pd=(pd_col, "mean"),
                                         ecl=("ecl_recognised", "sum")).reset_index()
    out.attrs["summary"] = summary
    out.attrs["total_ecl"] = float(out["ecl_recognised"].sum())
    out.attrs["coverage_ratio"] = float(out["ecl_recognised"].sum() / max(float(ead_vals.sum()), EPS))
    return out


# ------------------------------------------------------------------------------------------- RWA
# Illustrative Standardised Approach risk weights by grade (assumptions, NOT the Basel text).
SA_RISK_WEIGHT_BY_GRADE: dict[str, float] = {"A": 0.50, "B": 0.75, "C": 1.00, "D": 1.00, "E": 1.50, "F": 1.50}


def rwa_standardized(ead_, grade, weights: dict[str, float] | None = None) -> np.ndarray:
    w = weights or SA_RISK_WEIGHT_BY_GRADE
    rw = np.array([w.get(str(g), 1.0) for g in np.asarray(grade, dtype=object)])
    return np.asarray(ead_, dtype=float) * rw


def irb_retail_other_capital(pd_, lgd, pd_floor: float = 0.0003) -> dict:
    """'Other retail' IRB formula (Basel II/III, no maturity adjustment for retail):
    R = 0.03*(1-e^-35PD)/(1-e^-35) + 0.16*(1-(1-e^-35PD)/(1-e^-35))
    K = LGD*N( G(PD)/sqrt(1-R) + sqrt(R/(1-R))*G(0.999) ) - PD*LGD
    RWA = K * 12.5 * EAD (RWA = 12.5*K*EAD). Formula implementation under assumptions."""
    pd_ = np.clip(np.asarray(pd_, dtype=float), pd_floor, 1 - 1e-9)
    lgd = np.asarray(lgd, dtype=float)
    k = (1 - np.exp(-35 * pd_)) / (1 - np.exp(-35))
    r = 0.03 * k + 0.16 * (1 - k)
    z = norm.ppf(pd_) / np.sqrt(1 - r) + np.sqrt(r / (1 - r)) * norm.ppf(0.999)
    capital = lgd * norm.cdf(z) - pd_ * lgd
    capital = np.clip(capital, 0.0, None)
    return {"correlation": r, "capital_requirement_rate": capital, "rwa_per_ead": capital * 12.5}


# ----------------------------------------------------------------------------------- policy engine
DEFAULT_POLICY = {
    "min_score": 560.0,
    "refer_score": 600.0,
    "max_pd": 0.10,
    "max_dti": 0.50,
    "max_lti": 4.0,
}


def credit_policy(pd_, score, dti, lti, rules: dict | None = None) -> pd.DataFrame:
    """Rule-based decision support: APPROVE / REFER / DECLINE with human-readable reasons.
    Rules are illustrative policy choices; a real policy needs governance sign-off."""
    r = {**DEFAULT_POLICY, **(rules or {})}
    pd_ = np.asarray(pd_, dtype=float)
    score = np.asarray(score, dtype=float)
    dti = np.asarray(dti, dtype=float)
    lti = np.asarray(lti, dtype=float)
    decisions, reasons = [], []
    for i in range(len(pd_)):
        hard = []
        soft = []
        if score[i] < r["min_score"]:
            hard.append(f"score {score[i]:.0f} < min {r['min_score']:.0f}")
        if pd_[i] > r["max_pd"]:
            hard.append(f"PD {pd_[i]:.1%} > max {r['max_pd']:.1%}")
        if np.isfinite(dti[i]) and dti[i] > r["max_dti"]:
            hard.append(f"DTI {dti[i]:.2f} > max {r['max_dti']:.2f}")
        if np.isfinite(lti[i]) and lti[i] > r["max_lti"]:
            hard.append(f"LTI {lti[i]:.2f} > max {r['max_lti']:.2f}")
        if score[i] < r["refer_score"]:
            soft.append(f"score in referral band (< {r['refer_score']:.0f})")
        if hard:
            decisions.append("DECLINE")
            reasons.append("; ".join(hard))
        elif soft:
            decisions.append("REFER")
            reasons.append("; ".join(soft))
        else:
            decisions.append("APPROVE")
            reasons.append("meets policy thresholds")
    return pd.DataFrame({"decision": decisions, "reason": reasons})


def assumptions_dict(a: Assumptions | None = None) -> dict:
    return (a or Assumptions()).model_dump()
