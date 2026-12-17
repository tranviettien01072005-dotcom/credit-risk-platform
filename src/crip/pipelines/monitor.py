"""Monitoring pipeline: score PSI, feature CSI, performance drift, backtesting by period."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from crip.config import Settings
from crip.evaluation import stability
from crip.governance.registry import ModelRegistry
from crip.pipelines.evaluate import full_metrics
from crip.pipelines.prepare import prepare
from crip.reporting import df_to_markdown


def run_monitoring(settings: Settings | None = None, data=None) -> dict:
    settings = settings or Settings()
    data = data or prepare(settings)
    registry = ModelRegistry(Path(settings.artifacts_dir) / "registry")
    entry = registry.champion()
    if entry["data_fingerprint"] != data.info.fingerprint:
        raise ValueError("Dataset differs from champion training data. Check settings or retrain.")
    bundle, _ = registry.load(entry["name"], entry["version"])
    sp = data.split
    ref_X, ref_y = data.X.iloc[sp.train_idx].reset_index(drop=True), data.y[sp.train_idx]
    act_X, act_y = data.X.iloc[sp.test_idx].reset_index(drop=True), data.y[sp.test_idx]

    p_ref = bundle.predict_proba(ref_X)
    p_act = bundle.predict_proba(act_X)
    perf_ref = full_metrics(ref_y, p_ref, bundle.threshold)
    perf_act = full_metrics(act_y, p_act, bundle.threshold)

    score_psi = stability.psi(p_ref, p_act, n_bins=10)
    csi_tbl = stability.csi(ref_X, act_X, data.numeric, data.categorical, n_bins=10)
    report = {
        "model": f"{entry['name']}:{entry['version']}",
        "data_source": data.info.source, "synthetic": data.info.synthetic,
        "reference": "train split", "actual": "test split",
        "score_psi": score_psi, "score_psi_band": stability.psi_band(score_psi),
        "psi_bands": [{"feature": r.feature, "kind": r.kind, "csi": r.csi, "band": stability.psi_band(r.csi)}
                      for r in csi_tbl.head(15).itertuples()],
        "n_features_csi_gt_0_1": int((csi_tbl["csi"] > 0.10).sum()),
        "n_features_csi_gt_0_25": int((csi_tbl["csi"] > 0.25).sum()),
        "performance": {
            "roc_auc_reference": perf_ref["roc_auc"], "roc_auc_actual": perf_act["roc_auc"],
            "delta_auc": perf_act["roc_auc"] - perf_ref["roc_auc"], "ks_reference": perf_ref["ks"],
            "ks_actual": perf_act["ks"], "brier_reference": perf_ref["brier"], "brier_actual": perf_act["brier"],
            "mean_pd_reference": float(np.mean(p_ref)), "mean_pd_actual": float(np.mean(p_act)),
            "bad_rate_reference": float(np.mean(ref_y)), "bad_rate_actual": float(np.mean(act_y)),
        },
    }

    # Vintage backtest on HOLD-OUT TEST SPLIT ONLY when a period column exists (synthetic APP_MONTH only).
    # Never score training rows here to avoid inflating period AUC with in-sample performance.
    months_te = data.meta.iloc[sp.test_idx]["APP_MONTH"].to_numpy(dtype=float)
    if np.isfinite(months_te).all() and len(np.unique(months_te)) > 1:
        frame = pd.DataFrame({"month": months_te.astype(int), "y": act_y, "p": p_act})
        monthly = stability.backtest_table(frame, "month", "y", "p", bundle.threshold)
        cut = int(np.quantile(months_te, 0.75))
        early = months_te < cut
        late = ~early
        oot_metrics = {
            "available": True, "column": "APP_MONTH (synthetic-only, test split)",
            "scope": "hold-out test split (out-of-sample)", "split_month": cut,
            "early_roc_auc": float(full_metrics(act_y[early], p_act[early], bundle.threshold)["roc_auc"]) if len(np.unique(act_y[early])) == 2 else float("nan"),
            "late_roc_auc": float(full_metrics(act_y[late], p_act[late], bundle.threshold)["roc_auc"]) if len(np.unique(act_y[late])) == 2 else float("nan"),
            "early_mean_pd": float(p_act[early].mean()), "late_mean_pd": float(p_act[late].mean()),
            "late_bad_rate": float(act_y[late].mean()),
        }
        report["vintage"] = {"available": True, "monthly": monthly.to_dict(orient="records"), "oot": oot_metrics}
    else:
        report["vintage"] = {"available": False,
                             "reason": "Home Credit data has no application date -> out-of-time validation is not possible."}

    reports = Path(settings.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    from crip.pipelines.analyze import clean_json

    (reports / "monitoring.json").write_text(
        json.dumps(clean_json(report), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    md = [
        "# Monitoring Report", "",
        f"- Model: {report['model']} | data: {report['data_source']} (synthetic={report['synthetic']})",
        f"- Score PSI (train vs test): **{score_psi:.4f}** ({report['score_psi_band']})",
        f"- Features with CSI > 0.10: {report['n_features_csi_gt_0_1']}; > 0.25: {report['n_features_csi_gt_0_25']} (of {len(data.numeric) + len(data.categorical)})",
        f"- ROC-AUC reference {perf_ref['roc_auc']:.4f} -> actual {perf_act['roc_auc']:.4f} (delta {report['performance']['delta_auc']:+.4f})",
        "", "## Top shifted features", "",
        df_to_markdown(csi_tbl.head(15).assign(band=lambda d: d["csi"].map(stability.psi_band)), floatfmt=".4f"),
        "",
        "> Threshold bands are industry rules of thumb, not regulation.",
    ]
    if report["vintage"]["available"]:
        md += ["", "## Vintage / out-of-time (synthetic APP_MONTH)", "",
               df_to_markdown(pd.DataFrame(report["vintage"]["monthly"]), floatfmt=".4f")]
    (reports / "monitoring.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return report
