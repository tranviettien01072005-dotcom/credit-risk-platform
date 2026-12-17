# Model Card — rf v1

- Generated: 2026-12-17T01:24:28+00:00
- Role in registry: **champion**
- Data source: **synthetic** (synthetic=True), fingerprint `5953b87349ea097f`
- Seed: 42

## Intended use
Retail credit risk analytics, model benchmarking, scorecard evaluation and assumption-based ECL simulation on Home Credit style data. Not for production lending decisions without independent validation and governance approval.

## Model details
- Type: rf
- Hyperparameters: `{'class_weight': 'balanced_subsample', 'max_depth': 12, 'max_features': 'sqrt', 'min_samples_leaf': 20, 'n_estimators': 200, 'random_state': 42}`

## Performance (hold-out test set, never used for fitting or tuning)

| metric | value |
|---|---|
| roc_auc | 0.7236 |
| pr_auc | 0.3164 |
| gini | 0.4472 |
| ks | 0.3626 |
| threshold | 0.2229 |
| precision | 0.3175 |
| recall | 0.3964 |
| f1 | 0.3526 |
| mcc | 0.2346 |
| accuracy | 0.7950 |
| specificity | 0.8603 |
| tp | 67 |
| fp | 144 |
| tn | 887 |
| fn | 102 |
| approval_rate | 0.8242 |
| bad_rate_approved | 0.1031 |
| brier | 0.1106 |
| logloss | 0.3673 |
| ece | 0.0255 |
| cal_intercept | 0.2040 |
| cal_slope | 1.0754 |
| calibration_in_the_large | 0.0777 |
| expected_profit_per_applicant | 0.0887 |
| realised_profit_per_applicant | 0.0852 |
| expected_loss_per_applicant | 0.0525 |

## Calibration

| metric | value |
|---|---|
| brier | 0.1106 |
| ece | 0.0255 |
| cal_intercept | 0.2040 |
| cal_slope | 1.0754 |

## Fairness diagnostics

- Reference group: {'CODE_GENDER': 'F', 'AGE_BAND': '40-49'}
- Minimum approval-rate ratio: 0.9078409513192123
- Groups flagged (< 0.80): []

## Limitations

- All numbers in this report come from a synthetic, schema-faithful dataset, not from real Home Credit applicants.
- Only PD is estimated from data; LGD, CCF, EAD, EIR, staging thresholds, policy rules and risk weights are assumptions.
- Not IFRS 9 compliant, not a regulatory capital model, not a validated credit scoring system; no regulatory approval implied.
- Home Credit provides no application dates, so out-of-time validation is unavailable on real data (synthetic APP_MONTH only).
- Fairness can only be checked on CODE_GENDER and age; other protected characteristics and many proxies are unobserved.
- Correlation is not causation; SHAP and feature importance do not establish causal effects.
- If `synthetic=True`, every number validates the code pipeline, not real-world credit performance.

> This card is auto-generated from registry metadata. It is not a regulatory validation report.
