"""Risk-engine portfolio report: estimated PD from the champion + explicitly assumed LGD/EAD/staging.

Everything except PD is an assumption (labelled `assumption_based`); this is an assumption-based simulation,
not an IFRS 9 or Basel regulatory calculation.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from crip.config import Assumptions, ScorecardConfig, Settings
from crip.models.scorecard import grade_from_pd, pd_to_score
from crip.reporting import df_to_markdown
from crip.risk import engine


def _portfolio_frame(p, meta: pd.DataFrame, assumptions: Assumptions) -> pd.DataFrame:
    contract = meta.get("NAME_CONTRACT_TYPE", pd.Series(["Cash loans"] * len(meta))).astype("string").fillna("Cash loans")
    ead_ = pd.to_numeric(meta.get("AMT_CREDIT"), errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(float)
    lgd = engine.lgd_by_contract(contract.to_numpy(), assumptions)
    return pd.DataFrame({"pd": np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6), "ead": ead_, "lgd": lgd,
                         "contract_type": contract.astype(str).to_numpy()})


def risk_report(settings: Settings, data, bundle, entry: dict) -> dict:
    sp = data.split
    Xte = data.X.iloc[sp.test_idx].reset_index(drop=True)
    yte = data.y[sp.test_idx]
    meta = data.meta.iloc[sp.test_idx].reset_index(drop=True)
    a = Assumptions()
    cfg = getattr(bundle, "scorecard", None) or ScorecardConfig()

    p = bundle.predict_proba(Xte)
    score = pd_to_score(p, cfg)
    grade = grade_from_pd(p)
    base_df = _portfolio_frame(p, meta, a)
    base_df["stage"] = 1
    base = engine.portfolio_ecl(base_df, a, lgd_col="lgd")
    base_ecl = float(base["ecl_recognised"].sum())
    base_ead = float(base["ead"].sum())
    el = float((base["pd"] * base["lgd"] * base["ead"]).sum())

    # illustrative staging scenarios (no SICR/default history in the data):
    # Stage 2 scenario moves top 20% PD to Stage 2; Stage 3 scenario further defaults top 2% (PD=1.0 -> LGD*EAD).
    n = len(base_df)
    order = np.argsort(-base_df["pd"].to_numpy())
    staged = base_df.copy()
    staged.loc[staged.index[order[: max(int(0.20 * n), 1)]], "stage"] = 2
    staged_ecl = float(engine.portfolio_ecl(staged, a, lgd_col="lgd")["ecl_recognised"].sum())
    defaulted = staged.copy()
    defaulted.loc[defaulted.index[order[: max(int(0.02 * n), 1)]], "stage"] = 3
    defaulted_ecl = float(engine.portfolio_ecl(defaulted, a, lgd_col="lgd")["ecl_recognised"].sum())

    # stress: PD odds multipliers and LGD +10pp on a consistent staging basis (top 20% in Stage 2)
    stress_rows = []
    for m in (1.0, 1.25, 1.5, 2.0):
        pm = np.clip(m * p / (1 - p + m * p), 1e-6, 1 - 1e-6)
        dfm = base_df.copy()
        dfm["pd"] = pm
        dfm["stage"] = 1
        order_m = np.argsort(-pm)
        dfm.loc[dfm.index[order_m[: max(int(0.20 * n), 1)]], "stage"] = 2
        out = engine.portfolio_ecl(dfm, a, lgd_col="lgd")
        stress_rows.append({"scenario": f"PD odds x{m:.2f}", "mean_pd": float(pm.mean()), "total_ead": float(dfm["ead"].sum()),
                            "ecl_12m": float(out["ecl_12m"].sum()), "ecl_recognised": float(out["ecl_recognised"].sum()),
                            "el_pd_lgd_ead": float((pm * dfm["lgd"] * dfm["ead"]).sum())})
    lgd_stress = staged.copy()
    lgd_stress["lgd"] = np.clip(lgd_stress["lgd"] + 0.10, 0, 1)
    lgd_out = engine.portfolio_ecl(lgd_stress, a, lgd_col="lgd")
    stress_rows.append({"scenario": "LGD +10pp", "mean_pd": float(p.mean()), "total_ead": float(lgd_stress["ead"].sum()),
                        "ecl_12m": float(lgd_out["ecl_12m"].sum()), "ecl_recognised": float(lgd_out["ecl_recognised"].sum()),
                        "el_pd_lgd_ead": float((lgd_stress["pd"] * lgd_stress["lgd"] * lgd_stress["ead"]).sum())})
    stress = pd.DataFrame(stress_rows)

    # RWA illustrations
    sa = engine.rwa_standardized(base_df["ead"].to_numpy(), grade)
    irb = engine.irb_retail_other_capital(p, base_df["lgd"].to_numpy())
    rwa_irb = float((irb["rwa_per_ead"] * base_df["ead"].to_numpy()).sum())
    capital_irb = float((irb["capital_requirement_rate"] * base_df["ead"].to_numpy()).sum())

    # policy engine with proxy ratios (DTI = annuity/income, LTI = credit/income)
    income = pd.to_numeric(meta.get("AMT_INCOME_TOTAL"), errors="coerce").replace(0, np.nan).to_numpy(float)
    annuity = pd.to_numeric(meta.get("AMT_ANNUITY"), errors="coerce").to_numpy(float)
    credit = pd.to_numeric(meta.get("AMT_CREDIT"), errors="coerce").to_numpy(float)
    dti = annuity / income
    lti = credit / income
    pol = engine.credit_policy(p, score, dti, lti)
    policy_counts = pol["decision"].value_counts().to_dict()

    # worked example: applicant closest to median PD
    ex = int(np.argmin(np.abs(p - np.median(p))))
    ex_row = base_df.iloc[ex]
    ex_12m = float(engine.ecl_12m([ex_row["pd"]], [ex_row["lgd"]], [ex_row["ead"]], a.eir)[0])
    ex_life = float(engine.ecl_lifetime([ex_row["pd"]], [ex_row["lgd"]], [ex_row["ead"]], a.eir, a.lifetime_years)["ecl_lifetime"][0])
    worked_example = {
        "applicant_position": ex, "pd": float(ex_row["pd"]), "score": float(score[ex]), "grade": str(grade[ex]),
        "ead_assumed": float(ex_row["ead"]), "lgd": float(ex_row["lgd"]), "ccf": a.ccf, "eir": a.eir,
        "ecl_12m": ex_12m, "ecl_lifetime": ex_life,
        "formula": "ECL_12m = PD * LGD * EAD * (1+EIR)^(-0.5); lifetime ECL = sum_t PD_t * LGD * EAD * (1+EIR)^(-t/12)",
        "note": "EAD = AMT_CREDIT (assumed fully drawn); LGD/CCF/EIR/timing are assumptions.",
    }

    report = {
        "model": f"{entry['name']}:{entry['version']}", "data_source": data.info.source, "synthetic": data.info.synthetic,
        "assumption_based": True,
        "disclaimer": "Only PD is estimated from data. LGD, CCF, EAD, EIR, staging and risk weights are simulation "
                      "assumptions. Not IFRS 9 compliant and not a regulatory capital calculation.",
        "assumptions": engine.assumptions_dict(a),
        "portfolio": {
            "n": int(n), "total_ead": base_ead, "mean_pd": float(p.mean()), "observed_default_rate_test": float(yte.mean()),
            "expected_loss_pd_lgd_ead": el, "ecl_12m_base_stage1": base_ecl,
            "ecl_coverage_ratio": float(base_ecl / max(base_ead, 1e-9)),
            "ecl_stage2_top20pct": staged_ecl, "ecl_stage3_top2pct_defaulted": defaulted_ecl,
            "mean_score": float(score.mean()), "median_score": float(np.median(score)),
            "grade_counts": pd.Series(grade).value_counts().sort_index().to_dict(),
            "grade_exposure": base.assign(grade=grade).groupby("grade")["ead"].sum().to_dict(),
            "grade_pd_mean": base.assign(grade=grade).groupby("grade")["pd"].mean().to_dict(),
            "grade_ecl": base.assign(grade=grade).groupby("grade")["ecl_recognised"].sum().to_dict(),
        },
        "stage_summary_base": base.attrs["summary"].to_dict(orient="records"),
        "stress": stress.to_dict(orient="records"),
        "rwa": {
            "standardised_approach_rwa": float(sa.sum()), "standardised_risk_weights_by_grade": engine.SA_RISK_WEIGHT_BY_GRADE,
            "irb_retail_other_rwa": rwa_irb, "irb_capital_requirement": capital_irb,
            "irb_mean_risk_weight": float(rwa_irb / max(base_ead, 1e-9)),
            "note": "IRB retail-other formula uses the Basel correlation/variance function on assumed PD & LGD; "
                    "illustrative, with no supervisory approval or real LGD estimate.",
        },
        "policy": {
            **{f"count_{k.lower()}": int(v) for k, v in policy_counts.items()},
            "approval_rate": float((pol["decision"] == "APPROVE").mean()),
            "refer_rate": float((pol["decision"] == "REFER").mean()),
            "decline_rate": float((pol["decision"] == "DECLINE").mean()),
            "rules": engine.DEFAULT_POLICY,
            "dti_proxy": "AMT_ANNUITY / AMT_INCOME_TOTAL",
            "lti_proxy": "AMT_CREDIT / AMT_INCOME_TOTAL",
            "note": "Policy thresholds are illustrative; DTI/LTI are proxies because true income/obligations are not available.",
        },
        "worked_example": worked_example,
    }

    reports = Path(settings.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "portfolio_risk.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    grade_tbl = pd.DataFrame({"grade": sorted(report["portfolio"]["grade_counts"]),
                              "accounts": [report["portfolio"]["grade_counts"][g] for g in sorted(report["portfolio"]["grade_counts"])],
                              "exposure": [report["portfolio"]["grade_exposure"].get(g, 0.0) for g in sorted(report["portfolio"]["grade_counts"])],
                              "mean_pd": [report["portfolio"]["grade_pd_mean"].get(g, np.nan) for g in sorted(report["portfolio"]["grade_counts"])],
                              "ecl_recognised": [report["portfolio"]["grade_ecl"].get(g, 0.0) for g in sorted(report["portfolio"]["grade_counts"])]})
    md = [
        "# Portfolio Risk Engine (simulation on assumptions)",
        "", "> **Assumption-based:** only PD is estimated by the champion model. LGD, EAD, CCF, EIR, staging, "
        "policy thresholds and risk weights are illustrative assumptions. **Not** IFRS 9 compliant or a regulatory capital calculation.",
        "", f"- Model: `{entry['name']}:{entry['version']}` | data: **{data.info.source}** (synthetic={data.info.synthetic})",
        f"- Test-split accounts: {n} | total assumed EAD (AMT_CREDIT): {base_ead:,.0f}",
        f"- Mean PD: {p.mean():.4%} | observed bad rate: {yte.mean():.4%}",
        "", "## Base portfolio (all Stage 1)",
        "", f"- IFRS-9-style 12m ECL: **{base_ecl:,.0f}** | expected loss (PD*LGD*EAD): {el:,.0f} | coverage: {base_ecl / max(base_ead, 1e-9):.3%}",
        f"- Illustrative Stage 2 scenario (top 20% PD moved to Stage 2): ECL {staged_ecl:,.0f}",
        f"- Illustrative Stage 2+3 scenario (top 2% PD defaulted with PD=100%, next 18% Stage 2): ECL {defaulted_ecl:,.0f}",
        "", "## By grade (PD bands are policy choices)", "", df_to_markdown(grade_tbl, floatfmt=".4f"),
        "", "## Stress scenarios", "", df_to_markdown(stress, floatfmt=".4f"),
        "", "## RWA illustrations (Basel formulas on assumed inputs)",
        f"- Standardised approach RWA: {sa.sum():,.0f}", f"- IRB 'other retail' RWA: {rwa_irb:,.0f} (capital {capital_irb:,.0f})",
        "", "## Policy engine (illustrative rules, proxy DTI/LTI)",
        f"- APPROVE {policy_counts.get('APPROVE', 0)} | REFER {policy_counts.get('REFER', 0)} | DECLINE {policy_counts.get('DECLINE', 0)}",
        f"- Rules: `{engine.DEFAULT_POLICY}`", r"- Proxies $\mathrm{DTI}=\frac{\text{annuity}}{\text{income}}$ and $\mathrm{LTI}=\frac{\text{credit}}{\text{income}}$.",
        "", "## Worked example (applicant closest to median PD)",
        f"- PD={worked_example['pd']:.4%}, score={worked_example['score']:.1f} (grade {worked_example['grade']}), "
        f"assumed EAD={worked_example['ead_assumed']:,.0f}, LGD={worked_example['lgd']:.2f}, EIR={a.eir:.0%}",
        f"- ECL_12m = {worked_example['ecl_12m']:,.2f}; ECL_lifetime ({a.lifetime_years}y, constant hazard) = {worked_example['ecl_lifetime']:,.2f}",
        "", r"$$\mathrm{ECL}_{12}=\frac{\mathrm{PD}\cdot\mathrm{LGD}\cdot\mathrm{EAD}}{\sqrt{1+\mathrm{EIR}}}$$",
        "", "With marginal monthly default probabilities $q_t$ and a horizon of $T$ months,",
        "", r"$$\mathrm{ECL}_{\mathrm{life}}=\sum_{t=1}^{T}\frac{q_t\cdot\mathrm{LGD}\cdot\mathrm{EAD}}{(1+\mathrm{EIR})^{t/12}}$$",
        "", "## Assumptions used", "", f"`{engine.assumptions_dict(a)}`", "",
    ]
    (reports / "portfolio_risk.md").write_text("\n".join(md), encoding="utf-8")
    return report
