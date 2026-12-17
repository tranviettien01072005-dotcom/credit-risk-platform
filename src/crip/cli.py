"""Command line interface: python -m crip <command>."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from crip.config import RunConfig, Settings


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--data-source", dest="data_source", choices=["auto", "real", "synthetic"], default=None)
    p.add_argument("--synthetic-rows", dest="synthetic_rows", type=int, default=None)
    p.add_argument("--max-rows", dest="max_rows", type=int, default=None)


def _settings(args: argparse.Namespace) -> Settings:
    overrides = {k: getattr(args, k) for k in ("seed", "data_source", "synthetic_rows", "max_rows")
                 if getattr(args, k, None) is not None}
    return Settings(**overrides)


def cmd_make_data(args) -> int:
    from crip.data.io import make_synthetic

    settings = _settings(args)
    info = make_synthetic(settings)
    print(json.dumps({"source": info.source, "fingerprint": info.fingerprint,
                      "tables": {k: v["rows"] for k, v in info.tables.items()}}, indent=2))
    return 0


def cmd_audit(args) -> int:
    from crip.data.io import get_dataset, save_info
    from crip.data.validate import audit_to_markdown, run_audit
    from crip.governance.cards import data_card

    settings = _settings(args)
    tables, info = get_dataset(settings)
    audit = run_audit(tables, settings, source=info.source)
    reports = Path(settings.reports_dir)
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "data_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    (reports / "data_audit.md").write_text(audit_to_markdown(audit), encoding="utf-8")
    (reports / "data_card.md").write_text(data_card(info.to_dict(), audit), encoding="utf-8")
    save_info(info, reports / "dataset_info.json")
    print(f"audit written to {reports / 'data_audit.md'}: {audit['summary']}")
    return 0


def cmd_train(args) -> int:
    from crip.pipelines.train import run_benchmark

    settings = _settings(args)
    if args.trials is not None:
        settings = settings.model_copy(update={"optuna_trials": args.trials})
    if args.timeout is not None:
        settings = settings.model_copy(update={"optuna_timeout": args.timeout})
    cfg = RunConfig(
        name=args.name,
        models=args.models.split(",") if args.models else RunConfig().models,
        tune=args.tune, tune_trials=settings.optuna_trials, imbalance=args.imbalance, calibration=args.calibration,
    )
    result = run_benchmark(settings, cfg)
    show = pd.DataFrame(result["results"])[["model", "role", "val_roc_auc", "test_roc_auc", "test_gini", "test_ks",
                                            "test_brier", "test_ece", "threshold", "test_approval_rate",
                                            "test_expected_profit", "fit_seconds"]]
    print(f"data={result['data']['source']} synthetic={result['data']['synthetic']} champion={result['champion']}")
    print(show.to_string(index=False))
    print(f"reports -> {settings.reports_dir}")
    return 0


def cmd_analyze(args) -> int:
    from crip.pipelines.analyze import run_analysis

    settings = _settings(args)
    cfg = RunConfig(calibration=args.calibration, imbalance=args.imbalance)
    payload = run_analysis(settings, cfg, shap_sample=args.shap_sample)
    reports = Path(settings.reports_dir)
    print(f"analysis complete for champion {payload['meta']['champion']} (data={payload['meta']['data_source']}, "
          f"synthetic={payload['meta']['synthetic']}) -> {reports}")
    print(f"feature screening: {payload['feature_selection']['n_features']} features, "
          f"{payload['feature_selection']['n_significant']} BH-significant")
    print(f"SHAP explained rows: {payload['meta']['shap_sample']}; risk-engine ECL (base) = "
          f"{payload['risk']['portfolio']['ecl_12m_base_stage1']:,.0f}")
    return 0


def cmd_monitor(args) -> int:
    from crip.pipelines.monitor import run_monitoring

    settings = _settings(args)
    report = run_monitoring(settings)
    print(json.dumps({k: report[k] for k in ("model", "data_source", "synthetic", "score_psi", "score_psi_band",
                                             "n_features_csi_gt_0_25", "performance")}, indent=2))
    return 0


def cmd_batch_predict(args) -> int:
    from crip.service.scoring import ScoringService

    settings = _settings(args)
    svc = ScoringService(settings, name=args.model)
    app = pd.read_csv(args.input, low_memory=False)
    out = svc.score_applications(app, top_k_reasons=args.top_k)
    out.to_csv(args.output, index=False)
    print(f"scored {len(out)} applications with {svc.entry['name']}:{svc.entry['version']} -> {args.output}")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    from crip.service.api import create_app

    uvicorn.run(create_app(_settings(args)), host=args.host, port=args.port, log_level="info")
    return 0


def cmd_status(args) -> int:
    from crip.governance.registry import ModelRegistry

    settings = _settings(args)
    info_path = Path(settings.reports_dir) / "dataset_info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text(encoding="utf-8"))
        print(f"dataset: {info['source']} synthetic={info['synthetic']} fingerprint={info['fingerprint']}")
    else:
        print("dataset: not prepared yet (run audit/train)")
    reg = ModelRegistry(Path(settings.artifacts_dir) / "registry")
    table = reg.table()
    if len(table):
        print(table.to_string(index=False))
    else:
        print("registry: empty")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="crip", description="Credit Risk Intelligence Platform CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("make-data", help="generate/cache the schema-faithful synthetic dataset")
    _add_common(p)
    p.set_defaults(func=cmd_make_data)

    p = sub.add_parser("audit", help="run data quality audit and write data card")
    _add_common(p)
    p.set_defaults(func=cmd_audit)

    p = sub.add_parser("train", help="run the benchmark: tune, fit, evaluate, register")
    _add_common(p)
    p.add_argument("--name", default="baseline")
    p.add_argument("--models", default=None, help="comma separated subset of: dummy,logreg,woe_logreg,tree,rf,gbdt,xgboost,lightgbm,catboost")
    p.add_argument("--tune", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--trials", type=int, default=None)
    p.add_argument("--timeout", type=int, default=None, help="Optuna timeout per model in seconds")
    p.add_argument("--calibration", choices=["none", "sigmoid", "isotonic"], default="sigmoid")
    p.add_argument("--imbalance", choices=["none", "balanced"], default="balanced")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("analyze", help="feature screening, ablation, SHAP/PDP, fairness, calibration, scorecard, risk report")
    _add_common(p)
    p.add_argument("--calibration", choices=["none", "sigmoid", "isotonic"], default="sigmoid")
    p.add_argument("--imbalance", choices=["none", "balanced"], default="balanced")
    p.add_argument("--shap-sample", dest="shap_sample", type=int, default=500)
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("monitor", help="PSI/CSI, drift and backtest report for the champion")
    _add_common(p)
    p.set_defaults(func=cmd_monitor)

    p = sub.add_parser("batch-predict", help="score a CSV of application rows")
    _add_common(p)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--model", default=None, help="registered model name (default: champion)")
    p.add_argument("--top-k", dest="top_k", type=int, default=3)
    p.set_defaults(func=cmd_batch_predict)

    p = sub.add_parser("serve", help="start the REST API (and dashboard if built)")
    _add_common(p)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("status", help="dataset and registry status")
    _add_common(p)
    p.set_defaults(func=cmd_status)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)
