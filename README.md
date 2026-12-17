# Credit Risk Intelligence Platform (CRIP)

Train and compare nine retail credit models, inspect a scorecard and explore how a change in default probability affects expected loss. The CLI, FastAPI service and React dashboard share a local model registry.

> **For education and research only.** Synthetic results demonstrate the software. They provide no evidence of performance on real borrowers. The risk engine uses illustrative assumptions for loss severity, exposure, staging and capital. Do not use these estimates for lending or regulatory reporting.

[Setup](#quickstart-windows-powershell) · [API](#rest-api) · [Mathematics](#model-and-risk-equations) · [Vietnamese guides](#documentation-index)

## Home Credit Default Risk

If you download the [Kaggle mirror](https://www.kaggle.com/datasets/megancrenshaw/home-credit-default-risk) of the [competition dataset](https://www.kaggle.com/competitions/home-credit-default-risk/data) into `data/raw/`, see [source manifest](data/raw/source.json) for row counts and checksums. The loader accepts CSV and gzip-compressed CSV (uncompressed files take precedence). When **all eight** tables are present in `data/raw/`, `--data-source auto` selects real data; otherwise it falls back to the local synthetic generator. Run `python -m crip audit --data-source real` to require the real dataset. The full tables require substantial RAM; use `--max-rows` or `scripts/prepare_homecredit.py` for a smaller local sample.

## Quickstart (Windows PowerShell)

Run these commands from the repository root. The explicit data source keeps this example synthetic even when local CSVs are present.

```powershell
cd C:\credit-risk-platform
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"          # add ",mlops" for optional MLflow/Evidently extras
# If dependencies are already installed in .venv: pip install -e . --no-deps

$env:CRIP_DATA_SOURCE = "synthetic"
python -m crip audit                         # data audit + data card
python -m crip train                         # benchmark (synthetic by default)
python -m crip analyze --shap-sample 500     # XAI, fairness, scorecard, risk, model card
python -m crip monitor                       # PSI/CSI + drift/backtest
python -m crip status                        # dataset + registry summary

```

Build the dashboard once with Node.js and npm. For API access alone, skip the build and run the final command.

```powershell
cd dashboard
npm ci
npm run build          # runs tsc --noEmit && vite build -> dashboard/dist
cd ..
python -m crip serve   # API serves dashboard/dist at http://127.0.0.1:8000/app/
```

Open `http://127.0.0.1:8000/docs` for the interactive API docs. Copy `.env.example` to `.env` if you want to change defaults via `CRIP_*` environment variables.

## Real CSV usage

Real CSVs are ignored by git and not bundled in source distributions. Download the Home Credit Default Risk CSVs from Kaggle into `data/raw/` yourself (accept Kaggle's terms). Place all eight files directly in `data/raw/`:

`application_train.csv`, `application_test.csv`, `bureau.csv`, `bureau_balance.csv`, `previous_application.csv`, `POS_CASH_balance.csv`, `credit_card_balance.csv`, `installments_payments.csv`

Then run, for example:

```powershell
python -m crip audit --data-source real
python -m crip train --data-source real --max-rows 50000
python -m crip analyze --data-source real --max-rows 50000
```

- `--data-source auto` (default): uses real CSVs if **all eight** are present; otherwise falls back to synthetic and records the source and `synthetic` flag.
- `--data-source real`: requires all eight CSVs; missing files raise a clear error naming the expected path.
- `--data-source synthetic`: always uses the local generator.
- `--synthetic-rows` / `CRIP_SYNTHETIC_ROWS` (default 6000) and `CRIP_SYNTHETIC_TEST_ROWS` (default 1500) control synthetic size.
- `--max-rows` / `CRIP_MAX_ROWS` subsamples `application_train` (seeded) and keeps only related child rows for the sampled customers.

Use the same source, seed and row limits when serving a model that looks up local history.

The real Home Credit data has no application date, so out-of-time splitting/vintage backtesting is unavailable there; only the synthetic generator provides `APP_MONTH` for demonstrating those paths.

## CLI (`python -m crip <command>`)

Common flags on every command: `--seed`, `--data-source auto|real|synthetic`, `--synthetic-rows`, `--max-rows`.

| Command | Purpose | Key options |
|---|---|---|
| `make-data` | Generate/cache the synthetic dataset | common flags |
| `audit` | Data-quality audit; writes `data_audit.*`, `data_card.md`, `dataset_info.json` | common flags |
| `train` | Tune, fit, evaluate, register models and pick champion | `--name`, `--models` comma list, `--tune/--no-tune`, `--trials`, `--timeout`, `--calibration none\|sigmoid\|isotonic`, `--imbalance none\|balanced` |
| `analyze` | Selection/ablation, SHAP/PDP, fairness, calibration, scorecard, risk report, model card | `--calibration`, `--imbalance`, `--shap-sample` (default 500) |
| `monitor` | PSI/CSI, drift and backtest report for champion | common flags |
| `batch-predict` | Score a CSV of application rows | `--input`, `--output`, `--model`, `--top-k` (default 3) |
| `serve` | Start FastAPI API (and built dashboard) | `--host` (default 127.0.0.1), `--port` (default 8000) |
| `status` | Print dataset info and registry table | common flags |

## REST API

If no champion is registered, scoring endpoints return `503`; report endpoints return `404` with a hint to run `python -m crip train` / `monitor` / `analyze` first.

| Method & path | Description |
|---|---|
| `GET /health` | Service liveness, dataset/model availability summary |
| `GET /model/info` | Champion metadata, feature count, scorecard settings, calibrated flag |
| `POST /score` | Score one application (`{"application": {...}, "top_k_reasons": 3}` or a raw application dict); returns PD, score, grade, decision, threshold and reason codes (use `POST /ecl` for ECL simulation) |
| `POST /score/batch` | Score `{"applications": [...]}` |
| `POST /ecl` | Assumption-based ECL/IFRS 9 staging for one exposure (`pd`, drawn, optional undrawn, contract type, etc.) |
| `POST /policy` | Apply illustrative credit policy (`pd`, `score`, optional `dti`, `lti`) |
| `GET /governance/models` | Registry entries and champion/challenger roles |
| `GET /benchmark/summary` | Benchmark results (from reports) |
| `GET /monitoring/summary` | Monitoring report (from reports) |
| `GET /dashboard/summary` | Aggregated dashboard payload (from reports/dashboard data) |

### Scoring example

Supply a positive `AMT_CREDIT`. For batch requests, send 1–500 applications. The optional `top_k_reasons` accepts integers from 0 to 20. Invalid requests return HTTP 422.

With the server running, send an application from a second PowerShell session.

~~~powershell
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
~~~

This partial application illustrates missing history. Include `SK_ID_CURR` to look up relational features in the matching local dataset. Check the `history_available` flag before comparing a score with batch results. The identifier is excluded from model inputs.

## Model and risk equations

### Evidence and score scaling

For bin $b$, let $B_b$ and $G_b$ count events and non-events. Replace zero counts with $0.5$ before computing class totals $B$ and $G$. Positive weight of evidence indicates elevated risk. An unseen bin contributes zero evidence.

$$
w_b=\ln\frac{B_b/B}{G_b/G},
\qquad \mathrm{IV}=\sum_b\left(\frac{B_b}{B}-\frac{G_b}{G}\right)w_b
$$

Let $p$ denote predicted event probability. The default score is 600 at good-to-bad odds of 50 to 1. Doubling the odds adds 20 points.

$$
F=\frac{20}{\ln 2},\qquad O=600-F\ln 50,\qquad S=O+F\ln\frac{1-p}{p}
$$

For an uncalibrated WoE logistic model, the base points are $O-F\beta_0$ and each feature contributes $-F\beta_j w_{jb}$. A separate calibration step can change the final probability and its corresponding score.

### Exposure and loss

The simulator treats $p$ as a one-year default probability. Home Credit's payment-difficulty target does not establish this horizon. Let $D$ be drawn exposure, $U$ undrawn exposure, and $r$ the annual effective interest rate.

$$
\mathrm{EAD}=D+\mathrm{CCF}\,U,\qquad
\mathrm{EL}=p\,\mathrm{LGD}\,\mathrm{EAD},\qquad
\mathrm{ECL}_{12}=\frac{\mathrm{EL}}{(1+r)^{\tau/12}}
$$

The default loss timing is $\tau=6$ months. For a remaining term of $T$ years with constant monthly hazard, severity and exposure, lifetime loss is

$$
h=1-(1-p)^{1/12},\qquad
\mathrm{ECL}_{\mathrm{life}}=\mathrm{LGD}\,\mathrm{EAD}
\sum_{t=1}^{12T}\frac{(1-h)^{t-1}h}{(1+r)^{t/12}}.
$$

Stage 1 uses 12-month loss. Stage 2 uses lifetime loss. Stage 3 (credit-impaired / defaulted) uses $\mathrm{PD}=1$ ($\mathrm{LGD}\cdot\mathrm{EAD}$). See the [risk engine](src/crip/risk/engine.py) for the illustrative staging, risk weights and policy rules.

### Approval threshold

For a candidate threshold $t$ and net margin $m$, the expected contribution per application is

$$
\pi(p,t)=\mathbf{1}\{p<t\}\,\mathrm{EAD}\left[(1-p)m-p\,\mathrm{LGD}\right].
$$

The default margin is $0.22-0.03=0.19$. This benchmark threshold and the simulator's score and affordability rules serve different purposes.

## Validation protocol

1. **Split before fitting**: `train_test_split` stratified hold-out test (20%), then stratified validation (20% of the remainder); all tuning CV (`StratifiedKFold`, 5 folds) runs inside train only. Test is touched only for final evaluation.
2. **Leakage guards**: `TARGET`, `SK_ID_CURR`, `APP_MONTH` never enter `X`; monthly snapshot aggregates are filtered to `MONTHS_BALANCE <= 0` and dated histories (`DAYS_CREDIT`, `DAYS_DECISION`, `DAYS_INSTALMENT`, `DAYS_ENTRY_PAYMENT`) are point-in-time filtered when `CRIP_PIT_STRICT=true` (default); binning/WoE/imputation/scaling are fit on train only and applied statelessly; selection uses training and validation data; validation selects the threshold; vintage backtest in `monitor` evaluates on the hold-out test split only. Calibration defaults to `sigmoid` (reserving a stratified 20% of the training partition before tuning). The dummy baseline remains uncalibrated.
3. **Model selection**: champion is the registered model with the highest validation ROC-AUC (tie-break: validation expected profit). The hold-out test metrics are reported alongside but do not drive selection.
4. **Statistical comparison**: bootstrap 95% CIs, paired bootstrap for AUC differences, DeLong test, McNemar at operating thresholds, Wilson intervals; screening p-values use Benjamini-Hochberg FDR.
5. **Calibration**: Brier, log-loss, ECE (10 quantile bins), calibration intercept/slope, calibration-in-the-large; optional sigmoid/isotonic calibration fit on the reserved training subset.
6. **Stability & fairness**: PSI/CSI on train vs test scores/features, KS drift, stress scenario odds multipliers; fairness diagnostics by `CODE_GENDER` and age band, four-fifths disparate-impact screen.
7. **Tests**: pytest suite covers data/audit, sentinels, aggregation, PIT filtering, binning/WoE hand checks, statistical tests, evaluation/risk formulas, leakage guards, all 9 models, and API/service integration.

## Results

**No result numbers are hard-coded in these docs.** After running the CLI, read the auto-generated outputs in `reports/` (generated locally). Key files:

- Data: `data_audit.md`, `data_card.md`, `dataset_info.json`
- Benchmark & selection: `benchmark.md`, `benchmark.json`, `ablation.md`, `feature_selection.md`, `champion_deciles.csv`, `champion_gains.csv`, `champion_strategy.csv`, `champion_stress.csv`
- Calibration & monitoring: `calibration.md`, `monitoring.md`
- Explainability & fairness: `xai_report.md`, `xai_global.csv`, `xai_pdp.csv`, `xai_local.json`, `fairness.md`, `fairness_*.csv`
- Scorecard & risk: `scorecard.md`, `scorecard.csv`, `portfolio_risk.md`
- Governance: `model_card.md` (also copied to `docs/MODEL_CARD.md`), `dashboard_data.json`, `analysis_summary.json`

`docs/MODEL_CARD.md` in this checkout is a sample auto-generated card from a synthetic run — treat it as an example format, not a validated result.

## Limitations and ethics (summary)

- The quickstart uses synthetic data; synthetic data has generator artefacts and is not evidence of real-world performance.
- No app date / OOT validation on real Home Credit data; no real macro forward-looking scenarios.
- IFRS 9 staging, LGD/CCF/EIR assumptions, RWA formulas and credit policy thresholds are **illustrative and assumption-based**, not compliant IFRS 9 or Basel implementations.
- Fairness diagnostics cover only gender and age bands and are screening signals, not proof of fairness; SHAP/permutation explanations are not causal.
- Upstream repository had no license; this is a clean-room implementation with no copied upstream code or numbers.
- Not for real lending, pricing, provisioning or regulatory reporting without independent validation, governance approval and legal review.

See the [Vietnamese glossary](docs/GLOSSARY_VI.md) for definitions and the [architecture guide](docs/ARCHITECTURE.md) for implementation details.

## Reproducibility

- Default seed `42`; synthetic generator, splits, CV shuffling, Optuna sampler, bootstrap and SHAP sampling are seeded.
- Dataset cache key: `data/processed/dataset_{rows}_{test_rows}_{seed}/` with a `COMPLETE` marker.
- Data fingerprint (`sha256[:16]`) is recorded in `dataset_info.json` and model registry entries.
- `.env.example` documents all `CRIP_*` settings (`CRIP_SEED`, `CRIP_DATA_SOURCE`, `CRIP_PIT_STRICT`, `CRIP_N_SPLITS`, `CRIP_OPTUNA_TRIALS`, `CRIP_OPTUNA_TIMEOUT`, etc.).
- `Dockerfile` (multi-stage Node build + Python 3.12 slim runtime, non-root user) and `.github/workflows/ci.yml` (pytest + small synthetic smoke pipeline + dashboard build) exist in the repository.
- Optional MLflow logging is available when `mlflow` is installed (`.[mlops]`); no MLflow server is required.

## Documentation index

- [`docs/DATA_DICTIONARY.md`](docs/DATA_DICTIONARY.md) — 8 tables, keys, sentinels, engineered features, aggregates, PIT notes.
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — modules, data flow, math, validation, risk engine, XAI, MLOps, tests.
- [`docs/INTERVIEW_QUESTIONS.md`](docs/INTERVIEW_QUESTIONS.md) — ~40 interview Q&A by project stage, including audit-based traps.
- [`docs/GLOSSARY_VI.md`](docs/GLOSSARY_VI.md) — Vietnamese glossary of credit-risk and modeling terms with formulas.
- `docs/MODEL_CARD.md` — auto-generated champion model card (example run).
- [Banking and risk concepts](docs/research/knowledge_banking_vi.md) and [modeling notes](docs/research/knowledge_modeling_vi.md) · Vietnamese study guides with source references.

## Jupyter labs

Open the numbered notebooks in [notebooks](notebooks/) in order. Each includes its own synthetic setup, interpretation and checks. The last two cover validation and risk scenarios.

After installing development dependencies, run `python scripts/build_notebooks.py --execute` from the repository root to regenerate all six with outputs. Edit the generator to keep changes across rebuilds. The labs store temporary data in `notebooks/.nb_work/`.
