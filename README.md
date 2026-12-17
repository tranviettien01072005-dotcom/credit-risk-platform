# Credit Risk Intelligence Platform (CRIP)

An end-to-end retail credit risk modelling and decisioning platform built on the 8-table Home Credit Default Risk schema. CRIP unifies point-in-time multi-table feature engineering, optimal monotonic WoE scorecards, a 9-model calibrated benchmark, statistical validation, IFRS 9 / Basel IRB loss simulation, SHAP explainability, model governance, a FastAPI scoring service, and a 14-page React/TypeScript analytics dashboard.

> **Scope & modelling boundary:** Probability of Default (PD) is estimated from data. Loss severity (LGD), exposure conversion (CCF), discounting (EIR), IFRS 9 staging rules, Basel risk weights, and credit policy thresholds are configurable simulation assumptions (`crip.config.Assumptions`). Not intended for live lending or regulatory reporting without independent validation and governance approval.

[Quickstart](#quickstart) · [Dataset Setup](#home-credit-dataset-setup) · [CLI & API](#cli-python--m-crip-command) · [Mathematics](#model-and-risk-equations) · [Architecture](docs/ARCHITECTURE.md)

---

## Key Capabilities

- **Multi-table Point-in-Time (PIT) Data Pipeline (`crip.data`):** Automated schema/integrity/sentinel audit across 8 relational tables (`application`, `bureau`, `bureau_balance`, `previous_application`, `POS_CASH_balance`, `credit_card_balance`, `installments_payments`), strict PIT filtering (`MONTHS_BALANCE <= 0`, future installment payment masking), and cached per-customer Parquet feature store (`agg_<fingerprint>_pit*.parquet`).
- **Monotonic Optimal Binning & WoE Scorecard (`crip.features`, `crip.models.woe_model`):** Dynamic-programming IV-maximising binner with tie-safe midpoint boundaries, Spearman-guided monotonic enforcement, greedy WoE correlation pruning, sign-consistent positive-coefficient enforcement ($\beta_j \ge 0$), human-readable cutpoint intervals, and PDO points-to-score scaling with adverse reason codes.
- **9-Model Calibrated Benchmark (`crip.models.zoo`, `crip.pipelines.train`):** Uniform stratified train/calibration/validation/test protocol across `dummy`, `logreg`, `woe_logreg`, `tree`, `rf`, `gbdt`, `xgboost`, `lightgbm`, and `catboost` — preserving native `NaN` handling for gradient-boosted trees, Optuna TPE hyperparameter tuning on train CV only, and post-hoc Platt (`sigmoid`) / `isotonic` calibration.
- **Statistical Validation, Monitoring & Fairness (`crip.evaluation`, `crip.explain`):** Fast DeLong ROC comparison, paired bootstrap CIs, McNemar test, Wilson intervals, Benjamini–Hochberg FDR screening, VIF collinearity filtering, PSI/CSI drift tracking, hold-out vintage backtesting, four-fifths disparate-impact diagnostics, and cached batch SHAP + calibrated PDP.
- **IFRS 9 ECL, Basel RWA & Policy Engine (`crip.risk.engine`):** Stage 1 (12-month ECL), Stage 2 (SICR lifetime ECL via monthly constant hazard), Stage 3 (defaulted, $\mathrm{PD}=100\% \Rightarrow \mathrm{LGD}\cdot\mathrm{EAD}$), PD/LGD portfolio stress testing, Standardised & Basel IRB retail-other RWA, and rule-based `APPROVE / REFER / DECLINE` policy engine.
- **Production-style Governance, Serving & UI (`crip.governance`, `crip.service`, `dashboard/`):** Local atomic model registry with SHA-256 artifact checksums, append-only `audit_log.jsonl`, optional MLflow mirroring, auto-reloading FastAPI service with `409 Conflict` staleness guards, 14-page React 19 + TypeScript + Plotly + KaTeX dashboard, multi-stage `Dockerfile`, GitHub Actions CI, and 87 automated `pytest` tests.

---

## Quickstart

CRIP runs out of the box with a deterministic schema-faithful synthetic generator (zero external credentials required) and switches seamlessly to real Home Credit data when present.

```powershell
git clone https://github.com/tranviettien01072005-dotcom/credit-risk-platform.git
cd credit-risk-platform
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"          # add ",mlops" for optional MLflow/Evidently extras

$env:CRIP_DATA_SOURCE = "synthetic"
python -m crip audit                         # data quality audit + data card
python -m crip train --no-tune               # 9-model benchmark (default: sigmoid calibration)
python -m crip analyze --shap-sample 300     # screening, ablation, XAI, fairness, scorecard, ECL, model card
python -m crip monitor                       # PSI/CSI + hold-out vintage backtest
python -m crip status                        # dataset + model registry summary
```

Build and launch the web dashboard + REST API:

```powershell
cd dashboard
npm ci
npm run build          # tsc --noEmit && vite build -> dashboard/dist
cd ..
python -m crip serve   # serves API at :8000 and dashboard at http://127.0.0.1:8000/app/
```

Open `http://127.0.0.1:8000/docs` for OpenAPI/Swagger documentation. Copy `.env.example` to `.env` to override defaults via `CRIP_*` environment variables.

---

## Home Credit Dataset Setup

Raw Kaggle CSVs are excluded from Git (`.gitignore`) due to size (>700 MB compressed) and Kaggle dataset terms. Use the included automated downloader to fetch, extract, and verify all 8 tables against [data/raw/source.json](data/raw/source.json) in one command:

```powershell
pip install kaggle
# Place your Kaggle API token at ~/.kaggle/kaggle.json (https://www.kaggle.com/settings)
python scripts/download_homecredit.py
```

If you already downloaded the Kaggle archive locally:

```powershell
python scripts/download_homecredit.py --zip path/to/home-credit.zip
python scripts/download_homecredit.py --verify-only   # check CRC32 integrity
```

Run the pipeline on real Home Credit data (or create a fast 8,000-row reproducible local subset via `scripts/prepare_homecredit.py`):

```powershell
python -m crip audit --data-source real
python -m crip train --data-source real --max-rows 50000
python -m crip analyze --data-source real --max-rows 50000
```

- `--data-source auto` (default): selects real CSV/CSV.gz when **all eight** tables exist in `data/raw/`; otherwise falls back to synthetic and tags every artifact/response accordingly.
- `--data-source real`: requires all eight tables; raises a clear error if any file is missing.
- `--data-source synthetic`: uses the deterministic local generator (`--synthetic-rows`, default `6000`).
- `--max-rows` / `CRIP_MAX_ROWS`: seeded customer subsample of `application_train` while streaming and retaining only matching child-table histories.

> The real Home Credit dataset contains no application date column, so out-of-time splitting and vintage backtesting are unavailable on real data; the synthetic generator provides `APP_MONTH` solely to exercise those code paths.

---

## CLI (`python -m crip <command>`)

Common flags on every command: `--seed`, `--data-source auto|real|synthetic`, `--synthetic-rows`, `--max-rows`.

| Command | Purpose | Key options |
|---|---|---|
| `make-data` | Generate/cache the synthetic dataset | common flags |
| `audit` | Data-quality & PIT audit; writes `data_audit.*`, `data_card.md`, `dataset_info.json` | common flags |
| `train` | Tune, fit, calibrate, evaluate, register models and select champion | `--name`, `--models`, `--tune/--no-tune`, `--trials`, `--timeout`, `--calibration none\|sigmoid\|isotonic` (default `sigmoid`), `--imbalance none\|balanced` |
| `analyze` | Screening, ablation, SHAP/PDP, fairness, calibration, scorecard, ECL/RWA risk report, model card, dashboard payload | `--calibration`, `--imbalance`, `--shap-sample` (default `500`) |
| `monitor` | Score PSI, feature CSI, drift and hold-out vintage backtest | common flags |
| `batch-predict` | Score a CSV of application rows | `--input`, `--output`, `--model`, `--top-k` (default `3`) |
| `serve` | Start FastAPI service (and built React dashboard at `/app/`) | `--host` (default `127.0.0.1`), `--port` (default `8000`) |
| `status` | Print dataset fingerprint and model registry table | common flags |

---

## REST API

If no champion is registered, scoring endpoints return `503`; missing report endpoints return `404`; stale reports or dataset fingerprint mismatches return `409`.

| Method & path | Description |
|---|---|
| `GET /health` | Service liveness, active champion, and data source status |
| `GET /model/info` | Champion metadata, feature count, scorecard config, calibrated flag |
| `POST /score` | Score one application (`{"application": {...}, "top_k_reasons": 3}` or raw dict); returns PD, score, grade, decision, threshold, and reason codes |
| `POST /score/batch` | Vectorized batch scoring (`{"applications": [...]}` — 1 to 500 rows) with cached SHAP reason codes |
| `POST /ecl` | Assumption-based ECL / IFRS 9 staging for one exposure (`pd`, `drawn`, `undrawn`, `contract_type`, `pd_origination`, `days_past_due`, `default_flag`) |
| `POST /policy` | Apply configurable credit policy rules (`pd`, `score`, `dti`, `lti`) |
| `GET /governance/models` | Registered model versions, metrics, and champion/challenger roles |
| `GET /benchmark/summary` | Model benchmark comparison payload |
| `GET /monitoring/summary` | PSI/CSI drift and vintage monitoring payload |
| `GET /dashboard/summary` | Consolidated payload powering all 14 dashboard pages |

### Example Request

```powershell
$body = @{
    application = @{
        AMT_INCOME_TOTAL = 180000
        AMT_CREDIT = 450000
        AMT_ANNUITY = 25000
        DAYS_BIRTH = -13000
        NAME_CONTRACT_TYPE = "Cash loans"
    }
    top_k_reasons = 3
} | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/score -Method Post -ContentType application/json -Body $body
```

Include `SK_ID_CURR` to look up cached relational aggregates (`agg_<fingerprint>_pit*.parquet`); client-supplied aggregate prefixes (`bureau_*`, `inst_*`, etc.) are stripped to prevent feature spoofing.

---

## Model and Risk Equations

### Weight of Evidence & Score Scaling

For bin $b$, let $B_b$ and $G_b$ count events and non-events (zero counts replaced by $0.5$ before normalising totals $B$ and $G$). Positive WoE indicates elevated risk; unseen bins contribute $0$:

$$
w_b=\ln\frac{B_b/B}{G_b/G},
\qquad \mathrm{IV}=\sum_b\left(\frac{B_b}{B}-\frac{G_b}{G}\right)w_b
$$

With default scaling $S_0 = 600$ at $o_0 = 50:1$ good-to-bad odds and $\mathrm{PDO} = 20$:

$$
F=\frac{20}{\ln 2},\qquad O=600-F\ln 50,\qquad S=O+F\ln\frac{1-p}{p}
$$

For an uncalibrated WoE logistic scorecard, base points are $O-F\beta_0$ and each feature contributes $-F\beta_j w_{jb}$.

### Exposure, IFRS 9 ECL & Approval Threshold

Let $D$ be drawn exposure, $U$ undrawn commitment, $r$ annual effective interest rate, and default timing $\tau = 6$ months:

$$
\mathrm{EAD}=D+\mathrm{CCF}\,U,\qquad
\mathrm{EL}=p\,\mathrm{LGD}\,\mathrm{EAD},\qquad
\mathrm{ECL}_{12}=\frac{\mathrm{EL}}{(1+r)^{\tau/12}}
$$

For remaining term $T$ years with constant monthly hazard $h = 1 - (1 - p)^{1/12}$:

$$
\mathrm{ECL}_{\mathrm{life}}=\mathrm{LGD}\,\mathrm{EAD}
\sum_{t=1}^{12T}\frac{(1-h)^{t-1}h}{(1+r)^{t/12}}
$$

- **Stage 1:** $\mathrm{ECL}_{12}$ · **Stage 2 (SICR):** $\mathrm{ECL}_{\mathrm{life}}$ · **Stage 3 (Defaulted, $\mathrm{PD}=1$):** $\mathrm{LGD}\cdot\mathrm{EAD}$.
- **Approval threshold:** $\pi(p,t)=\mathbf{1}\{p<t\}\,\mathrm{EAD}\left[(1-p)m-p\,\mathrm{LGD}\right]$ with default net margin $m = 0.22 - 0.03 = 0.19$.

---

## Validation Protocol & Leakage Controls

1. **Split before fitting:** Stratified hold-out test (20%), then stratified validation (20% of remainder → 64/16/20); Optuna CV (`StratifiedKFold`) runs strictly inside train.
2. **Leakage & PIT guards:** `TARGET`, `SK_ID_CURR`, `APP_MONTH` never enter `X`; strict PIT filtering drops `MONTHS_BALANCE > 0`, `DAYS_CREDIT > 0`, `DAYS_DECISION > 0`, `DAYS_INSTALMENT > 0` and masks `DAYS_ENTRY_PAYMENT > 0` to `NaN`; all binners/WoE encoders/imputers/scalers fit on train only; calibration reserves a stratified 20% subset of train; monitoring vintage backtesting evaluates strictly on hold-out test rows.
3. **Model selection:** Champion is chosen by validation ROC-AUC (tie-break: validation expected profit); hold-out test metrics are reported for unbiased confirmation only.
4. **Automated test suite:** `pytest -q` executes 87 unit and integration tests covering data audit, PIT masking, tie-safe optimal binning, WoE positive-coefficient enforcement, VIF exact-collinearity handling, DeLong/McNemar/BH-FDR/Wilson statistics, IFRS 9 Stage 1/2/3 & Basel IRB formulas, leakage guards, all 9 models, registry integrity, and FastAPI endpoints.

---

## Analysis Notebooks & Documentation

Reproducible analysis notebooks in [notebooks/](notebooks/) walk through each stage (`01_data_quality_eda.ipynb` through `06_xai_risk_governance.ipynb`). Regenerate and execute all six via:

```powershell
python scripts/build_notebooks.py --execute
```

### Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — module map, data flow, mathematical specifications, risk engine, XAI, and MLOps details.
- [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) — 8-table schema, keys, sentinels, engineered ratios, aggregates, and PIT rules.
- [`docs/GLOSSARY_VI.md`](docs/GLOSSARY_VI.md) — Vietnamese credit-risk and modelling glossary with formulas.
- [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) — auto-generated champion model card template from a sample run.

## License

MIT — see [LICENSE](LICENSE).
