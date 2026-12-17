"""Analysis pipeline after training: feature selection, ablation, SHAP/PDP, fairness, calibration,
scorecard table, model card and the consolidated dashboard payload.

Reports written here are derived from the registered champion and splits; nothing is hand-written.
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import shap  # noqa: F401  (imported early to fail fast if missing)

from crip.config import CostConfig, RunConfig, ScorecardConfig, Settings
from crip.data.validate import audit_to_markdown, run_audit
from crip.evaluation import discrimination as disc
from crip.evaluation import statistical
from crip.evaluation.business import optimal_threshold
from crip.explain import fairness, xai
from crip.features import selection, stats_tests
from crip.features.engineering import feature_columns
from crip.governance.cards import model_card
from crip.governance.registry import ModelRegistry
from crip.models.calibration import calibration_curve_data
from crip.models.scorecard import grade_from_pd, pd_to_score, reason_codes, scorecard_table
from crip.models.zoo import DEFAULT_PARAMS, build_model, fit_model
from crip.pipelines.evaluate import full_metrics
from crip.pipelines.prepare import PreparedData, prepare
from crip.pipelines.risk_report import risk_report
from crip.reporting import df_to_markdown

AGG_PREFIXES: dict[str, str] = {
    "bureau": "bureau_", "bureau_balance": "bb_", "previous": "prev_",
    "POS_CASH": "pos_", "credit_card": "cc_", "installments": "inst_",
}


def clean_json(obj):
    """Recursively convert numpy/pandas scalars and replace NaN/inf by None (strict JSON)."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [clean_json(v) for v in obj.tolist()]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (pd.Timestamp, datetime)):
        return obj.isoformat()
    if obj is pd.NA or obj is pd.NaT:
        return None
    return obj


def _write_json(path: Path, payload) -> None:
    path.write_text(json.dumps(clean_json(payload), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _group_ablation_columns(columns: list[str]) -> dict[str, list[str]]:
    groups = {"application": []}
    for g in AGG_PREFIXES:
        groups[g] = []
    for c in columns:
        hit = next((g for g, p in AGG_PREFIXES.items() if c.startswith(p)), None)
        groups[hit or "application"].append(c)
    return groups


def ablation_study(data: PreparedData, settings: Settings, reports: Path, *, balanced: bool = True) -> pd.DataFrame:
    sp = data.split
    Xtr, ytr = data.X.iloc[sp.train_idx].reset_index(drop=True), data.y[sp.train_idx]
    Xva, yva = data.X.iloc[sp.val_idx].reset_index(drop=True), data.y[sp.val_idx]
    groups = _group_ablation_columns(list(data.X.columns))
    steps = [("application", []), ("bureau", ["bureau"]), ("bureau_balance", ["bureau_balance"]),
             ("previous", ["previous"]), ("pos_cash", ["POS_CASH"]), ("credit_card", ["credit_card"]),
             ("installments", ["installments"])]
    cum: list[str] = []
    rows = []
    for i, (label, added) in enumerate(steps):
        for key in added:
            cum.extend(groups[key])
        cum = [c for c in data.X.columns if c in set(groups["application"]) | set(cum)]
        num, cat = feature_columns(Xtr[cum])
        for model_name in ("logreg", "lightgbm"):
            t0 = time.time()
            params = dict(DEFAULT_PARAMS[model_name])
            if model_name == "lightgbm":
                params.update({"n_estimators": 200})
            model = build_model(model_name, params, numeric=num, categorical=cat, seed=settings.seed,
                                imbalance_balanced=balanced, n_jobs=settings.n_jobs)
            model = fit_model(model, Xtr[cum], ytr, model_name, balanced)
            p = model.predict_proba(Xva[cum])[:, 1]
            m = full_metrics(yva, p, 0.5)
            rows.append({"step": i, "group_added": label, "n_features": len(cum), "model": model_name,
                         "val_roc_auc": m["roc_auc"], "val_ks": m["ks"], "val_brier": m["brier"],
                         "val_gini": m["gini"], "fit_seconds": round(time.time() - t0, 2)})
    tbl = pd.DataFrame(rows)
    tbl.to_csv(reports / "ablation.csv", index=False)
    pivot = tbl.pivot_table(index=["step", "group_added", "n_features"], columns="model", values=["val_roc_auc", "val_ks"])
    pivot.columns = [f"{a}_{b}" for a, b in pivot.columns]
    pivot = pivot.reset_index()
    md = [
        "# Feature-Group Ablation (validation split only)", "",
        "Cumulative feature groups added in order. Models: logistic regression (linear) and LightGBM (nonlinear), "
        "balanced class weights, fixed defaults (no tuning). Evaluated on the validation split; the test split is not used here.",
        "", df_to_markdown(pivot, floatfmt=".4f"), "",
        "> The delta shows how much *additional* predictive signal each relational table contributes on this dataset.",
    ]
    (reports / "ablation.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return tbl


def eda_summary(data: PreparedData, bundle, entry: dict, reports: Path) -> dict:
    sp = data.split
    Xtr = data.X.iloc[sp.train_idx].reset_index(drop=True)
    ytr = data.y[sp.train_idx]
    Xte = data.X.iloc[sp.test_idx].reset_index(drop=True)
    yte = data.y[sp.test_idx]
    pte = bundle.predict_proba(Xte)
    score_te = pd_to_score(pte, getattr(bundle, "scorecard", None) or ScorecardConfig())

    key_num = [c for c in ("EXT_SOURCE_2", "EXT_MEAN", "AMT_CREDIT", "AGE_YEARS", "inst_late_rate", "CREDIT_TO_INCOME")
               if c in data.numeric]
    hists = {}
    for c in key_num:
        x = Xtr[c].to_numpy(float)
        y = ytr
        ok = np.isfinite(x)
        x, yy = x[ok], y[ok]
        if len(x) < 10:
            continue
        edges = np.unique(np.quantile(x, np.linspace(0, 1, 21)))
        if len(edges) < 2:
            continue
        idx = np.clip(np.searchsorted(edges[1:-1], x, side="right"), 0, len(edges) - 2)
        good = np.bincount(idx[yy == 0], minlength=len(edges) - 1)
        bad = np.bincount(idx[yy == 1], minlength=len(edges) - 1)
        hists[c] = [{"bin_left": float(edges[j]), "bin_right": float(edges[j + 1]), "good": int(good[j]), "bad": int(bad[j])}
                    for j in range(len(edges) - 1)]
    cat_cols = [c for c in ("NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE",
                            "NAME_FAMILY_STATUS", "NAME_HOUSING_TYPE") if c in Xtr.columns]
    cat_rates = {}
    for c in cat_cols:
        s = Xtr[c].astype("string").fillna("MISSING")
        tbl = pd.DataFrame({"cat": s, "y": ytr}).groupby("cat").agg(n=("y", "size"), bad=("y", "sum"), bad_rate=("y", "mean")).reset_index()
        tbl = tbl.sort_values("n", ascending=False).head(12)
        cat_rates[c] = tbl.to_dict(orient="records")
    # score distribution by outcome on test
    edges = np.unique(np.quantile(score_te, np.linspace(0, 1, 21)))
    idx = np.clip(np.searchsorted(edges[1:-1], score_te, side="right"), 0, len(edges) - 2)
    good = np.bincount(idx[yte == 0], minlength=len(edges) - 1)
    bad = np.bincount(idx[yte == 1], minlength=len(edges) - 1)
    score_hist = [{"bin_left": float(edges[j]), "bin_right": float(edges[j + 1]), "good": int(good[j]), "bad": int(bad[j])}
                  for j in range(len(edges) - 1)]
    missing_top = data.X.iloc[sp.train_idx].isna().mean().sort_values(ascending=False).head(15)
    payload = {
        "numeric_key_features": key_num, "histograms": hists,
        "categorical_default_rates": cat_rates,
        "missing_top": [{"feature": k, "missing_rate": float(v)} for k, v in missing_top.items()],
        "score_histogram_test": score_hist,
        "target_by_split": {name: {"n": int(len(idx_)), "bad_rate": float(data.y[idx_].mean())}
                            for name, idx_ in (("train", sp.train_idx), ("val", sp.val_idx), ("test", sp.test_idx))},
        "correlation_target_note": "Pearson correlation of numeric features with the binary target; non-linear relations need MWU/KS/IV.",
    }
    _write_json(reports / "eda_summary.json", payload)
    return payload


def fairness_summary(data: PreparedData, bundle, p_test: np.ndarray, reports: Path) -> dict:
    sp = data.split
    yte = data.y[sp.test_idx]
    meta = data.meta.iloc[sp.test_idx].reset_index(drop=True)
    frame = pd.DataFrame({"y": yte, "p": p_test,
                          "CODE_GENDER": meta["CODE_GENDER"].astype("string").fillna("MISSING").to_numpy(),
                          "AGE_YEARS": pd.to_numeric(meta["AGE_YEARS"], errors="coerce").to_numpy(float)})
    frame["AGE_BAND"] = pd.cut(frame["AGE_YEARS"], bins=[-np.inf, 30, 40, 50, np.inf], labels=["<30", "30-39", "40-49", "50+"])
    frame["AGE_BAND"] = frame["AGE_BAND"].astype("string").fillna("MISSING")
    out = {}
    for col in ("CODE_GENDER", "AGE_BAND"):
        tbl = fairness.group_metrics(frame, col, "y", "p", bundle.threshold)
        di = fairness.disparate_impact(tbl)
        out[col] = {"table": tbl.to_dict(orient="records"), "disparate_impact": di}
        tbl.to_csv(reports / f"fairness_{col.lower()}.csv", index=False)
    md = [
        "# Fairness diagnostics (test split)", "",
        "> Only `CODE_GENDER` and age are available in Home Credit; many other attributes act as proxies. "
        "These diagnostics do not prove fairness. Approval = predicted PD below the validation-chosen threshold.",
        "",
    ]
    for col, info in out.items():
        md += [f"## {col}", "", df_to_markdown(pd.DataFrame(info["table"]), floatfmt=".4f"), "",
               f"- Reference group (highest approval rate): `{info['disparate_impact']['reference_group']}`",
               f"- Minimum approval-rate ratio: {info['disparate_impact']['min_approval_rate_ratio']:.3f}",
               f"- Groups below 0.80 (four-fifths rule of thumb): {info['disparate_impact']['flagged_groups']}", ""]
    (reports / "fairness.md").write_text("\n".join(md), encoding="utf-8")
    return out


def scorecard_payload(registry: ModelRegistry, data: PreparedData, settings: Settings, cfg: RunConfig, reports: Path) -> dict:
    woe_bundle, woe_entry = None, None
    for e in reversed(registry.entries()):
        if e["name"] == "woe_logreg" and e["data_fingerprint"] == data.info.fingerprint:
            woe_entry = e
            break
    if woe_entry is not None:
        woe_bundle, _ = registry.load(woe_entry["name"], woe_entry["version"])
    else:
        sp = data.split
        Xtr, ytr = data.X.iloc[sp.train_idx].reset_index(drop=True), data.y[sp.train_idx]
        model = build_model("woe_logreg", None, numeric=data.numeric, categorical=data.categorical, seed=settings.seed,
                            imbalance_balanced=cfg.imbalance == "balanced", n_jobs=settings.n_jobs)
        model = fit_model(model, Xtr, ytr, "woe_logreg", cfg.imbalance == "balanced")
        from crip.models.bundle import ScoringBundle
        woe_bundle = ScoringBundle(name="woe_logreg", model=model, features=list(data.X.columns), scorecard=cfg.scorecard,
                                   metadata={"note": "fitted during analysis, not registered"})
    model = woe_bundle.model
    tbl = scorecard_table(model, cfg.scorecard)
    base_points = float(tbl.attrs["base_points"])
    tbl.to_csv(reports / "scorecard.csv", index=False)
    iv = model.encoder_.iv().reset_index()
    iv.columns = ["feature", "iv"]
    md = [
        "# WoE Scorecard Table", "",
        f"- Scaling: Base score {cfg.scorecard.base_score}, Base odds {cfg.scorecard.base_odds}:1 good:bad, PDO {cfg.scorecard.pdo}",
        f"- Factor {cfg.scorecard.factor:.4f}, offset {cfg.scorecard.offset:.4f}, base points {base_points:.2f}",
        "", r"$$F=\frac{\mathrm{PDO}}{\ln 2},\quad S=S_0-F\sum_j\beta_j w_{j,b(j)}$$",
        "", "Let $b_i$ and $g_i$ be the smoothed class shares in bin $i$.",
        "", r"$$w_i=\ln\frac{b_i}{g_i},\qquad \mathrm{IV}=\sum_i(b_i-g_i)w_i$$",
        "", "## Feature IV ranking", "", df_to_markdown(iv, floatfmt=".4f"), "",
        "## Top features by IV (raw bin table: reports/scorecard.csv)", "",
        df_to_markdown(tbl[tbl["feature"].isin(model.coef_table_["feature"].head(8))][["feature", "bin", "interval", "count", "bad", "good", "bad_rate", "woe", "iv", "coefficient", "points"]], floatfmt=".4f"),
        "", "> Bin edges are learned on the training split only. Grades and PDO are policy choices, not estimated parameters.",
    ]
    (reports / "scorecard.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    payload = {"source_model": f"{woe_entry['name']}:{woe_entry['version']}" if woe_entry else "fitted_in_analysis",
               "base_points": base_points, "factor": cfg.scorecard.factor, "offset": cfg.scorecard.offset,
               "scorecard": cfg.scorecard.model_dump(), "iv": iv.to_dict(orient="records"),
               "bins": tbl.to_dict(orient="records")}
    _write_json(reports / "scorecard.json", payload)
    return payload


def calibration_methods_study(reports: Path, entry: dict, raw_predictions=None) -> list[dict]:
    """Compare no calibration vs Platt (sigmoid) vs isotonic on the champion.

    Calibrators are fitted on the VALIDATION split predictions and evaluated on the TEST split.
    """
    from crip.models.calibration import Calibrator

    te_path, va_path = reports / "predictions_test.parquet", reports / "predictions_val.parquet"
    name = entry["name"]
    if not (te_path.exists() and va_path.exists()):
        return []
    te, va = pd.read_parquet(te_path), pd.read_parquet(va_path)
    if name not in te.columns or name not in va.columns:
        return []
    yv, pv = va["y"].to_numpy(), va[name].to_numpy(float)
    yt, pt = te["y"].to_numpy(), te[name].to_numpy(float)
    if raw_predictions is not None:
        pv, pt = raw_predictions
    rows = []
    for method in ("none", "sigmoid", "isotonic"):
        if method == "none":
            pt_c = pt
        else:
            calibrator = Calibrator(method).fit(pv, yv)
            pt_c = calibrator.transform(pt)
        m = full_metrics(yt, pt_c, 0.5)
        rows.append({"method": method, "fit_on": "validation split (no fit for 'none')", "eval_on": "test split",
                     "brier": m["brier"], "ece": m["ece"], "logloss": m["logloss"],
                     "cal_intercept": m["cal_intercept"], "cal_slope": m["cal_slope"]})
    pd.DataFrame(rows).to_csv(reports / "calibration_methods.csv", index=False)
    return rows


def calibration_report(reports: Path, entry: dict, budget_metrics: dict | None = None, raw_predictions=None) -> dict:
    test_path = reports / "predictions_test.parquet"
    val_path = reports / "predictions_val.parquet"
    if not test_path.exists():
        return {"available": False, "reason": "predictions_test.parquet missing; run train first"}
    te = pd.read_parquet(test_path)
    va = pd.read_parquet(val_path) if val_path.exists() else None
    y = te["y"].to_numpy()
    rows = []
    curves = {}
    for col in [c for c in te.columns if c not in ("SK_ID_CURR", "y")]:
        p = te[col].to_numpy(float)
        curve = calibration_curve_data(y, p, n_bins=10)
        curve["model"] = col
        rows.append(curve)
        curves[col] = curve.to_dict(orient="records")
    long = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    long.to_csv(reports / "calibration_report.csv", index=False)
    bench_path = reports / "benchmark.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else {}
    res = {r["model"]: r for r in bench.get("results", [])}
    summary = []
    for model_name, r in res.items():
        summary.append({"model": model_name, "role": r.get("role"), "brier": r.get("test_brier"),
                        "ece": r.get("test_ece"), "cal_intercept": r.get("cal_intercept"),
                        "cal_slope": r.get("cal_slope"), "logloss": r.get("test_logloss"),
                        "roc_auc": r.get("test_roc_auc")})
    champ = entry["name"]
    methods = calibration_methods_study(reports, entry, raw_predictions)
    md = [
        "# Calibration Report (test split)", "",
        r"- Calibration regression $\operatorname{logit}\Pr(Y=1\mid p)=a+b\operatorname{logit}(p)$ with ideal $(a,b)=(0,1)$.",
        r"- For up to ten quantile bins, $\mathrm{ECE}=\sum_i \frac{n_i}{N}\lvert \bar y_i-\bar p_i\rvert$.",
        "", "## Summary", "", df_to_markdown(pd.DataFrame(summary), floatfmt=".4f"), "",
    ]
    if methods:
        md += [f"## Calibration methods on champion `{champ}` (fit on validation, evaluate on test)", "",
               df_to_markdown(pd.DataFrame(methods), floatfmt=".4f"), "",
               "Platt scaling fits a logistic map on logit(p); isotonic fits a non-decreasing step function. "
               "Both are fitted on validation predictions only; the test split is never used for fitting.", ""]
    md += [f"## Champion reliability curve: {champ}", ""]
    if champ in curves:
        md += [df_to_markdown(pd.DataFrame(curves[champ]), floatfmt=".4f"), ""]
    (reports / "calibration.md").write_text("\n".join(md), encoding="utf-8")
    return {"available": True, "summary": summary, "curves": curves, "methods": methods}


def _top_contributions(expl: dict, pos: int, k: int = 6) -> list[dict]:
    vals = expl["values"][pos]
    order = np.argsort(-np.abs(vals))[:k]
    return [{"feature": expl["feature_names"][j], "shap_value": float(vals[j]),
             "direction": "increases PD" if vals[j] >= 0 else "decreases PD"} for j in order]


def build_xai(bundle, Xte: pd.DataFrame, yte: np.ndarray, entry: dict, data: PreparedData, settings: Settings,
              reports: Path, sample: int = 500) -> dict:
    name = entry["name"]
    pte = bundle.predict_proba(Xte)
    score = pd_to_score(pte, bundle.scorecard)
    grade = grade_from_pd(pte)
    t0 = time.time()
    scale = "probability" if name in ("tree", "rf", "dummy") else "log-odds"
    expl = xai.shap_explain(bundle.model, Xte, name, sample=min(sample, len(Xte)), seed=settings.seed)
    glob = xai.global_importance(expl, top_k=25)
    glob.to_csv(reports / "xai_global.csv", index=False)
    perm = xai.permutation_importance_table(bundle.model, Xte.head(min(600, len(Xte))), yte[: min(600, len(yte))],
                                            n_repeats=3, seed=settings.seed, top_k=25)
    perm.to_csv(reports / "permutation_importance.csv", index=False)

    rows = expl["rows"]
    p_rows = pte[rows]
    picks = {"highest_risk": int(rows[int(np.argmax(p_rows))]),
             "median_risk": int(rows[int(np.argsort(p_rows)[len(p_rows) // 2])]),
             "lowest_risk": int(rows[int(np.argmin(p_rows))])}
    locals_ = {}
    for label, rid in picks.items():
        pos = int(np.where(rows == rid)[0][0])
        contrib = _top_contributions(expl, pos, 8)
        item = {"row": rid, "pd": float(pte[rid]), "score": float(score[rid]), "grade": str(grade[rid]),
                "decision": "APPROVE" if pte[rid] < bundle.threshold else "DECLINE",
                "base_value": expl["base_value"],
                "raw_output": float(expl["base_value"] + expl["values"][pos].sum()),
                "top_contributions": contrib,
                "adverse_reason_codes_shap": [c["feature"] for c in contrib if c["shap_value"] > 0][:3]}
        if name == "woe_logreg":
            rc = reason_codes(bundle.model, Xte.iloc[[rid]], top_k=3, cfg=bundle.scorecard).iloc[0]
            item["adverse_reason_codes_scorecard"] = rc["reasons"]
        locals_[label] = item

    top_num = next((f for f in glob["feature"] if f in data.numeric), None)
    pdp = None
    if top_num is not None:
        pdp_df = xai.pdp_1d(bundle, Xte.head(250), top_num, grid_resolution=20)
        pdp_df.to_csv(reports / "xai_pdp.csv", index=False)
        pdp = {"feature": top_num, "curve": pdp_df.to_dict(orient="records")}

    md = [
        "# Explainability Report", "",
        f"- Champion: `{name}` | explained {len(rows)} test applicants out of {len(Xte)} | SHAP {scale} scale for class 1 (default)",
        f"- SHAP base value (expected raw output): {expl['base_value']:.4f} | explanation time: {time.time() - t0:.1f}s",
        "", "## Global importance (mean |SHAP|, top 15)", "", df_to_markdown(glob.head(15), floatfmt=".4f"),
        "", "## Permutation importance (ROC-AUC drop, top 15, validation-style subset of test)", "",
        df_to_markdown(perm.head(15), floatfmt=".4f"),
        "", "## Local explanations (top contributions on the raw output scale; positive = pushes PD up)", "",
    ]
    for label, item in locals_.items():
        md += [f"### {label} (row {item['row']}): PD={item['pd']:.2%}, score={item['score']:.0f}, grade {item['grade']}",
               "", df_to_markdown(pd.DataFrame(item["top_contributions"]), floatfmt=".4f"), ""]
    if pdp is not None:
        md += [f"## Partial dependence: {pdp['feature']}", "", df_to_markdown(pd.DataFrame(pdp["curve"]), floatfmt=".4f"), ""]
    md += ["> SHAP explains the raw model output (before any calibration wrapper). Correlated features share credit; "
           "SHAP values are not causal effects."]
    (reports / "xai_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    _write_json(reports / "xai_local.json", {"sample_size": len(rows), "base_value": expl["base_value"],
                                              "examples": locals_, "pdp": pdp})
    return {"scale": scale, "global": glob.to_dict(orient="records"), "permutation": perm.to_dict(orient="records"),
            "local": locals_, "pdp": pdp, "base_value": float(expl["base_value"]), "sample_size": int(len(rows))}


def run_analysis(settings: Settings | None = None, cfg: RunConfig | None = None, data: PreparedData | None = None,
                 registry: ModelRegistry | None = None, shap_sample: int = 500) -> dict:
    settings = settings or Settings()
    cfg = cfg or RunConfig()
    data = data or prepare(settings)
    registry = registry or ModelRegistry(Path(settings.artifacts_dir) / "registry")
    reports = Path(settings.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)

    # keep monitoring consistent with the current champion/reports every time analysis runs (reuse prepared data)
    from crip.pipelines.monitor import run_monitoring
    run_monitoring(settings, data=data)

    entry = registry.champion()
    if entry["data_fingerprint"] != data.info.fingerprint:
        raise ValueError("Dataset differs from champion training data. Check settings or retrain.")
    bundle, _ = registry.load(entry["name"], entry["version"])
    sp = data.split
    Xtr, ytr = data.X.iloc[sp.train_idx].reset_index(drop=True), data.y[sp.train_idx]
    Xva, yva = data.X.iloc[sp.val_idx].reset_index(drop=True), data.y[sp.val_idx]
    Xte, yte = data.X.iloc[sp.test_idx].reset_index(drop=True), data.y[sp.test_idx]

    # 1. data audit + EDA
    audit = run_audit(data.tables, settings, source=data.info.source)
    _write_json(reports / "data_audit.json", audit)
    (reports / "data_audit.md").write_text(audit_to_markdown(audit), encoding="utf-8")
    _write_json(reports / "dataset_info.json", data.info.to_dict())
    eda = eda_summary(data, bundle, entry, reports)

    # 2. feature selection artifacts (train split only)
    screen = stats_tests.univariate_screen(Xtr, ytr)
    screen["mutual_information"] = screen["feature"].map(selection.mutual_information(Xtr, ytr, seed=settings.seed))
    screen["l1_abs_coef"] = screen["feature"].map(selection.l1_selection(Xtr, ytr, alpha=0.02, seed=settings.seed))
    vif = stats_tests.vif_table(Xtr[data.numeric])
    screen["vif"] = screen["feature"].map(vif.set_index("feature")["vif"])
    screen.to_csv(reports / "feature_selection.csv", index=False)
    dropped_corr = selection.correlation_filter(Xtr, threshold=0.9)
    sel_md = [
        "# Feature Screening & Selection (training split only)", "",
        f"- Features screened: {len(screen)} ({int((screen['kind'] == 'numeric').sum())} numeric, {int((screen['kind'] == 'categorical').sum())} categorical)",
        f"- BH-FDR significant at 5%: {int(screen['significant_5pct'].sum())}",
        f"- Pairs dropped by |Pearson r| > 0.90 (for reference; models use all features): {len(dropped_corr)}",
        "", "## Top 25 by BH q-value", "",
        df_to_markdown(screen.head(25)[["feature", "kind", "test", "p_value", "q_value_bh", "effect_size", "ks_stat",
                                         "corr_with_target", "mutual_information", "l1_abs_coef", "vif", "missing_rate"]], floatfmt=".4f"),
        "", "## Notes on the tests", "",
        "- Numeric: Mann-Whitney U (bad vs good, rank-biserial effect size), KS two-sample, Pearson correlation, mutual information, L1 logistic.",
        "- Categorical: chi-square independence with Cramér's V (missing is its own category).",
        "- BH-FDR `q_value_bh` controls the false discovery rate across all features; ranking is by q-value because effect sizes differ by test.",
        "- VIF uses an intercept (statsmodels) and median imputation; `inf` means a constant or perfectly collinear column.",
        "- Selection here is diagnostic only: model pipelines refit all preprocessing inside the training split.",
    ]
    (reports / "feature_selection.md").write_text("\n".join(sel_md) + "\n", encoding="utf-8")

    # 3. ablation, XAI, fairness
    ablation = ablation_study(data, settings, reports, balanced=cfg.imbalance == "balanced")
    xai_res = build_xai(bundle, Xte, yte, entry, data, settings, reports, sample=shap_sample)
    p_test = bundle.predict_proba(Xte)
    score_test = pd_to_score(p_test, bundle.scorecard)
    fair = fairness_summary(data, bundle, p_test, reports)

    # 4. calibration + scorecard
    raw = (bundle.model.predict_proba(Xva)[:, 1], bundle.model.predict_proba(Xte)[:, 1])
    calib = calibration_report(reports, entry, raw_predictions=raw)
    sc = scorecard_payload(registry, data, settings, cfg, reports)

    # 5. risk engine report
    risk = risk_report(settings, data, bundle, entry)

    # 6. model card
    limitations = [
        "Only PD is estimated from data; LGD, CCF, EAD, EIR, staging thresholds, policy rules and risk weights are assumptions.",
        "Not IFRS 9 compliant, not a regulatory capital model, not a validated credit scoring system; no regulatory approval implied.",
        "Home Credit provides no application dates, so out-of-time validation is unavailable on real data (synthetic APP_MONTH only).",
        "Fairness can only be checked on CODE_GENDER and age; other protected characteristics and many proxies are unobserved.",
        "Correlation is not causation; SHAP and feature importance do not establish causal effects.",
        "If `synthetic=True`, every number validates the code pipeline, not real-world credit performance.",
    ]
    if data.info.synthetic:
        limitations.insert(0, "All numbers in this report come from a synthetic, schema-faithful dataset, not from real Home Credit applicants.")
    fairness_di = {k: v["disparate_impact"] for k, v in fair.items()}
    ratios = [float(v["min_approval_rate_ratio"]) for v in fairness_di.values()
              if v.get("min_approval_rate_ratio") is not None and np.isfinite(v["min_approval_rate_ratio"])]
    fair_overall = {"reference_group": {k: v.get("reference_group") for k, v in fairness_di.items()},
                    "min_approval_rate_ratio": min(ratios) if ratios else float("nan"),
                    "flagged_groups": sorted({g for v in fairness_di.values() for g in (v.get("flagged_groups") or [])})}
    card = model_card(entry, intended_use="Retail credit risk analytics, model benchmarking, scorecard evaluation and "
                      "assumption-based ECL simulation on Home Credit style data. Not for production lending decisions "
                      "without independent validation and governance approval.",
                      limitations=limitations, fairness=fair_overall,
                      calibration={k: entry.get("metrics", {}).get(k) for k in ("brier", "ece", "cal_intercept", "cal_slope")})
    (reports / "model_card.md").write_text(card, encoding="utf-8")
    docs = Path("docs")
    if docs.exists() and reports.resolve() == Path("reports").resolve():
        (docs / "MODEL_CARD.md").write_text(card, encoding="utf-8")

    # 7. dashboard payload
    bench = json.loads((reports / "benchmark.json").read_text(encoding="utf-8")) if (reports / "benchmark.json").exists() else {}
    mon = json.loads((reports / "monitoring.json").read_text(encoding="utf-8")) if (reports / "monitoring.json").exists() else None
    if mon and mon.get("model") != f"{entry['name']}:{entry['version']}":
        mon = None
    payload = {
        "meta": {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "data_source": data.info.source, "synthetic": data.info.synthetic,
                 "fingerprint": data.info.fingerprint, "champion": f"{entry['name']}:{entry['version']}",
                 "shap_sample": int(xai_res["sample_size"])},
        "benchmark": {"champion": bench.get("champion", entry["name"]), "split": bench.get("split"),
                      "results": bench.get("results", []), "config": bench.get("config")},
        "data_quality": {"summary": audit["summary"], "target": audit["target"], "checks": audit["checks"],
                         "missing": audit["missing"], "rows": audit["rows"]},
        "eda": eda,
        "feature_selection": {
            "top25": screen.head(25).to_dict(orient="records"),
            "n_features": int(len(screen)), "n_significant": int(screen["significant_5pct"].sum()),
            "n_corr_dropped": len(dropped_corr),
            "ablation": ablation.to_dict(orient="records"),
        },
        "scorecard": sc,
        "calibration": calib,
        "xai": xai_res,
        "fairness": fair,
        "risk": risk,
        "monitoring": mon,
        "governance": {"registry": registry.table().to_dict(orient="records"),
                       "model_card": card, "audit_log_tail": registry.audit_log()[-20:]},
    }
    _write_json(reports / "dashboard_data.json", payload)
    summary = {"generated_at": payload["meta"]["generated_at"], "champion": payload["meta"]["champion"],
               "data_source": data.info.source, "synthetic": data.info.synthetic,
               "files": sorted(p.name for p in reports.iterdir() if p.is_file())}
    _write_json(reports / "analysis_summary.json", summary)
    return payload
