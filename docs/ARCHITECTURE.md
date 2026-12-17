# Kiến trúc hệ thống (Architecture)

> **Ký hiệu.** $p$ là xác suất xảy ra biến cố. $B_b$ và $G_b$ là số hồ sơ xấu và tốt trong nhóm $b$, với tổng tương ứng $B$ và $G$. Thang điểm dùng hệ số $F$, độ lệch $O$, điểm gốc $S_0$ và tỷ lệ tốt trên xấu ban đầu $o_0$. Thời hạn $T$ tính bằng năm, thời điểm tổn thất $\tau$ tính bằng tháng.

Tài liệu mô tả cách Credit Risk Intelligence Platform (CRIP) tổ chức mã nguồn, luồng dữ liệu, kiểm soát leakage/PIT, toán học và vận hành. Mọi mô tả phản ánh code trong `src/crip/`; số liệu kết quả chỉ nằm trong `reports/` do pipeline sinh ra, không hard-code trong tài liệu.

## 1. Bản đồ module

| Module | Vai trò chính | File tiêu biểu |
|---|---|---|
| `crip.config` | `Settings` (đọc env `CRIP_*` / `.env`), `ScorecardConfig`, `Assumptions`, `CostConfig`, `RunConfig` | `config.py` |
| `crip.data` | Schema 8 bảng, sinh dữ liệu synthetic, nạp CSV thật/cache, fingerprint, audit chất lượng, aggregate quan hệ PIT, split phân tầng | `schema.py`, `synthetic.py`, `io.py`, `validate.py`, `aggregate.py`, `split.py` |
| `crip.features` | Làm sạch + feature application, binning (equal-width/frequency/decision-tree/optimal/categorical), WoE/IV encoder, kiểm định thống kê, screening, correlation/VIF/L1, rank stability | `engineering.py`, `binning.py`, `woe.py`, `stats_tests.py`, `selection.py` |
| `crip.models` | Model zoo 9 mô hình, bundle, wrapper CatBoost/WoE scorecard, Optuna tuning, calibration, scorecard scaling/grades/reason codes | `zoo.py`, `bundle.py`, `woe_model.py`, `tuning.py`, `calibration.py`, `scorecard.py` |
| `crip.evaluation` | Discrimination, calibration metrics, bootstrap/DeLong/McNemar/Wilson, PSI/CSI/KS drift, backtest, business cost/profit | `discrimination.py`, `statistical.py`, `stability.py`, `business.py` |
| `crip.risk` | Công thức LGD/CCF/EAD/ECL/staging/RWA/policy | `engine.py` |
| `crip.explain` | SHAP toàn cục/cục bộ, reason codes, permutation importance, PDP, fairness diagnostics | `xai.py`, `fairness.py` |
| `crip.governance` | Registry phiên bản, audit log, promote champion, model card/data card | `registry.py`, `cards.py` |
| `crip.pipelines` | Chuẩn bị dữ liệu, benchmark, đánh giá, phân tích, báo cáo rủi ro danh mục, monitoring | `prepare.py`, `train.py`, `evaluate.py`, `analyze.py`, `risk_report.py`, `monitor.py` |
| `crip.service` | `ScoringService` (nạp champion, score, reason codes, ECL/policy), FastAPI app | `scoring.py`, `api.py` |
| `crip.cli` | CLI `python -m crip <command>` | `cli.py` |
| `crip.reporting` | Tiện ích ghi báo cáo Markdown/JSON/CSV | `reporting.py` |

## 2. Luồng dữ liệu end-to-end

1. **Nạp dữ liệu** (`data/io.py`): chọn nguồn `auto|real|synthetic`, sinh synthetic nếu cần, cache vào `data/processed/dataset_{rows}_{test_rows}_{seed}/` (có marker `COMPLETE`), tính fingerprint `sha256[:16]`, ghi `DatasetInfo`.
2. **Audit** (`data/validate.py`, lệnh `audit`): kiểm tra cột bắt buộc, PK trùng, FK mồ côi, target nhị phân/mất cân bằng, trùng ID train-test, dòng trùng, cột hằng, cột thiếu ≥ 80%, sentinel ngày, $\mathrm{DAYS\_BIRTH} > 0$, thu nhập ≤ 0, giới tính `XNA`, dòng $\mathrm{MONTHS\_BALANCE} > 0$; ghi `data_audit.*`, `data_card.md`, `dataset_info.json`.
3. **Chuẩn bị feature** (`pipelines/prepare.py`): `build_feature_frame` = application sạch + aggregate quan hệ; loại `SK_ID_CURR`, `TARGET`, `APP_MONTH`; tách numeric/categorical; tạo split.
4. **Train/benchmark** (`pipelines/train.py`): với từng mô hình (tùy chọn tune Optuna) fit trên train, hiệu chuẩn trên tập con tách riêng từ train, đánh giá validation, đánh giá test, đăng ký challenger vào registry, chọn champion.
5. **Phân tích** (`pipelines/analyze.py`): chạy monitoring trước, rồi screening/selection, ablation, SHAP/permutation/PDP, fairness, calibration report, scorecard, báo cáo rủi ro danh mục, model card, `dashboard_data.json`.
6. **Monitor** (`pipelines/monitor.py`): PSI/CSI score & feature, KS drift, backtest/vintage nếu có `APP_MONTH` (chỉ synthetic), ghi `monitoring.*`.
7. **Phục vụ** (`service/`): load champion từ registry; FastAPI cung cấp health/model/score/batch/ecl/policy/governance/benchmark/monitoring/dashboard; serve dashboard tĩnh tại `/app` nếu `dashboard/dist` tồn tại.

## 3. Kiểm soát leakage và point-in-time

| Kiểm soát | Cơ chế trong code |
|---|---|
| Nhãn không vào feature | `NON_FEATURE_COLUMNS = {SK_ID_CURR, TARGET, APP_MONTH}`; `feature_columns` loại các cột này; test `test_target_and_month_never_in_features` |
| Chia dữ liệu trước khi fit | Split stratified test (20%) → validation (20% của phần còn lại) → CV 5 fold chỉ trong train; mọi transformer fit trên train (tách riêng phần hiệu chuẩn trong train và chọn ngưỡng trên validation) |
| WoE/binning stateless | `WoEEncoder.fit` chỉ nhận train; `transform` áp bảng WoE đã học, bin lạ → WoE 0.0; test `test_woe_transform_is_stateless_and_ignores_outlier_batch` |
| Selection không dùng test | L1/correlation/VIF/rank stability thực hiện trên train/validation theo pipeline; test chỉ để báo cáo cuối |
| PIT filter | Khi `pit_strict=True`: `bureau_balance`, `POS_CASH_balance`, `credit_card_balance` lọc $\mathrm{MONTHS\_BALANCE} \le  0$ trước khi aggregate |
| Threshold/calibrator | `optimal_threshold` chọn trên validation, calibrator học từ tập con tách riêng trong train, không dùng test |
| Champion selection | Xếp theo `val_roc_auc`, tie-break `val_expected_profit`; test metrics chỉ báo cáo |
| Cột synthetic-only | `APP_MONTH` chỉ dùng cho minh họa vintage/OOT, không làm feature |
| Audit dữ liệu | Kiểm tra trùng ID train-test, target, sentinel, $\mathrm{MONTHS\_BALANCE} > 0$ |
| Kiểm soát đặc trưng bureau | Aggregate chỉ sử dụng lịch sử hành vi bureau có sẵn (dư nợ, quá hạn, trạng thái tháng); tuyệt đối không tạo biến từ nhãn `TARGET` |

## 4. Chia dữ liệu (split)

- `train_test_split(test_size=0.2, stratify=y, random_state=seed)` → hold-out test.
- Phần còn lại tiếp tục `train_test_split(test_size=0.2, stratify=y, random_state=seed)` → validation.
- Tỷ lệ tương đối: train 64%, validation 16%, test 20% trên tổng (làm tròn theo lớp).
- Tuning/CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)` chỉ trên train.
- Không có split out-of-time trên dữ liệu thật vì thiếu ngày nộp hồ sơ; synthetic có thể minh họa qua `APP_MONTH`.

## 5. Binning, WoE/IV và scorecard

### 5.1 Binning
- `EqualWidthBinner`: chia khoảng đều theo min–max.
- `EqualFrequencyBinner`: chia theo phân vị, gộp/điều chỉnh biên.
- `DecisionTreeBinner`: cây quyết định trên feature (giới hạn `max_bins`, `min_leaf_fraction=0.05`).
- `OptimalBinner`: tối ưu IV bằng quy hoạch động trên lưới tối đa 64 pre-bin phân vị, `max_bins` mặc định 8, `min_bin_share=0.05`, smoothing 0.5; ràng buộc đơn điệu `auto|increasing|decreasing` bằng gộp cặp vi phạm kề nhau có tổng kích thước nhỏ nhất; hướng xác định bằng so sánh bad rate bin cuối và bin đầu.
- `CategoricalBinner`: gom nhóm hiếm (`min_share=0.01`) thành `RARE`, missing thành `MISSING`.
- Factory `fit_binner` với `equal_width|equal_frequency|decision_tree|optimal`.

### 5.2 WoE/IV (quy ước dấu hướng rủi ro)
- $\mathrm{WoE}_b=\ln\frac{B_b/B}{G_b/G}$
- Ô đếm bằng 0 được thay bằng smoothing `0.5` (không dùng epsilon nhỏ gây WoE cực đoan).
- $\mathrm{IV}_b=(B_b/B-G_b/G)\,\mathrm{WoE}_b$; $\mathrm{IV} = \sum_b \mathrm{IV}_b$.
- WoE dương nghĩa là bin có tỷ trọng bad cao hơn tỷ trọng good (rủi ro cao hơn).
- `WoEEncoder` mặc định binner `optimal`, `max_bins=8`, `min_share=0.05`, `smoothing=0.5`; unseen bin → `0.0`.
- Lưu ý: quy ước này là **risk-positive** (WoE dương = rủi ro cao hơn trung bình), khác với một số tài liệu dùng quy ước đảo dấu ($\ln(G_b/B_b)$).

### 5.3 Scorecard
- $F=\mathrm{PDO}/\ln 2$; $O=S_0-F\ln o_0$; mặc định Base 600, BaseOdds 50, PDO 20.
- $S=O+F\ln\frac{1-p}{p}$ (kẹp PD trong $[1e-6, 1-1e-6]$).
- $p=\frac{1}{1+\exp((S-O)/F)}$.
- `WoEScorecardModel`: `WoEEncoder` + `LogisticRegression` (alpha = 1/C). Điểm từng bin: $P_{jb}=-F\beta_j\mathrm{WoE}_{jb}$; điểm cơ sở $\mathrm{Offset} - \mathrm{Factor} \cdot \beta _0$; tổng điểm cơ sở + một bin mỗi feature = score chính xác.
- Grade theo PD: A `[0, 0.01)`, B `[0.01, 0.025)`, C `[0.025, 0.05)`, D `[0.05, 0.10)`, E `[0.10, 0.20)`, F `[0.20, 1.0]`.
- Reason codes scorecard: top `k` feature có $\Delta P_{jb}=\max_k P_{jk}-P_{jb}$ lớn nhất.

## 6. Model zoo và mất cân bằng

Mặc định `RunConfig.models`: `dummy, logreg, woe_logreg, tree, rf, gbdt, xgboost, lightgbm, catboost`.

| Model | Cấu hình mặc định (rút gọn) | Xử lý imbalance (`balanced`) |
|---|---|---|
| `dummy` | `DummyClassifier(strategy="prior")` | Không |
| `logreg` | Median impute + StandardScaler + OneHotEncoder (`handle_unknown=ignore`, `min_frequency=0.01`) + LogisticRegression ($\mathrm{alpha}=1/C$, C mặc định 1.0) | `class_weight="balanced"` |
| `woe_logreg` | `WoEEncoder` (optimal bins) + LogisticRegression ($\mathrm{alpha}=1/C$, `max_iter=5000`) | `class_weight="balanced"` |
| `tree` | DecisionTreeClassifier (`max_depth=6`, `min_samples_leaf=50`, `criterion="gini"`) | `class_weight="balanced"` |
| `rf` | RandomForestClassifier (`n_estimators=200`, `max_depth=12`, `min_samples_leaf=20`, `max_features="sqrt"`) | `class_weight="balanced_subsample"` |
| `gbdt` | HistGradientBoostingClassifier (`max_iter=300`, `lr=0.05`, `max_leaf_nodes=31`, `min_samples_leaf=40`, `l2=1.0`) | `class_weight="balanced"` |
| `xgboost` | 400 cây, `lr=0.05`, `max_depth=5`, `subsample=0.8`, `colsample=0.8`, `min_child_weight=2`, `reg_lambda=1`, `tree_method=hist`, `eval_metric=auc` | `scale_pos_weight = n_neg / max(n_pos, 1)` tính lại trong từng fold fit |
| `lightgbm` | 400 cây, `lr=0.05`, `num_leaves=31`, `subsample=0.8` (`freq=1`), `colsample=0.8`, `min_child_samples=30`, `reg_lambda=1` | `class_weight="balanced"` |
| `catboost` | `CatBoostWrapper`: `iterations=400`, `lr=0.05`, `depth=6`, `l2_leaf_reg=3`, `cat_features` native, `verbose=0` | `auto_class_weights="Balanced"` |

Với `--imbalance none`, các trọng số lớp/`scale_pos_weight` bị tắt. Dummy cho xác suất prior; logreg/woe_logreg dùng $\mathrm{alpha}=1/C$ theo API scikit-learn ≥ 1.10.

## 7. Tuning (Optuna)

- Sampler: `TPESampler(seed=settings.seed)`.
- Mục tiêu: **maximize mean ROC-AUC qua stratified CV trên train** (không dùng validation/test trong fold).
- Mặc định `n_trials = 12`, `timeout = 240` giây **cho mỗi mô hình** (`CRIP_OPTUNA_TRIALS`, `CRIP_OPTUNA_TIMEOUT`); có thể tắt bằng `--no-tune`.
- Không gian tìm kiếm (`tuning.py`):
  - `logreg`: C log-uniform `[1e-3, 20]`.
  - `woe_logreg`: C log `[1e-3, 20]`, `max_bins` int `[5, 10]`.
  - `tree`: `max_depth` `[3, 10]`, `min_samples_leaf` `[20, 200]`.
  - `rf`: `n_estimators` ∈ {200, 300}, `max_depth` `[6, 16]`, `min_samples_leaf` `[10, 100]`, `max_features` ∈ {sqrt, 0.3}.
  - `gbdt`: `max_iter` `[150, 500]`, `lr` log `[0.01, 0.15]`, `max_leaf_nodes` `[15, 63]`, `min_samples_leaf` `[20, 120]`, `l2` log `[1e-3, 10]`.
  - `xgboost`: `n_estimators` `[200, 500]`, `lr` log `[0.01, 0.15]`, `max_depth` `[3, 8]`, `subsample` `[0.6, 1]`, `colsample_bytree` `[0.5, 1]`, `min_child_weight` log `[0.5, 10]`, `reg_lambda` log `[0.1, 10]`.
  - `lightgbm`: `n_estimators` `[200, 500]`, `lr` log `[0.01, 0.15]`, `num_leaves` `[15, 63]`, `subsample` `[0.6, 1]`, `colsample_bytree` `[0.5, 1]`, `min_child_samples` `[10, 80]`, `reg_lambda` `[0.1, 10]`.
  - `catboost`: `iterations` `[200, 500]`, `lr` log `[0.01, 0.15]`, `depth` `[4, 8]`, `l2_leaf_reg` `[0.5, 10]`.
- `dummy` không tune.

## 8. Calibration

- Khi bật hiệu chuẩn, tách riêng một phần train để học ánh xạ xác suất. Validation dùng để chọn ngưỡng và so sánh mô hình.
- `none`: giữ xác suất gốc.
- `sigmoid` (Platt): logistic regression trên `logit(p)` với `alpha=1e-6`.
- `isotonic`: `IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip")`.
- Đánh giá: Brier, log-loss (clip $[1e-6, 1-1e-6]$), ECE trên 10 bin phân vị $\sum_b\frac{n_b}{N}\lvert\bar y_b-\bar p_b\rvert$, calibration intercept/slope (MLE logistic $\operatorname{logit}P(Y=1\mid p)=a + b \mathrm{logit}(p)$), calibration-in-the-large $\mathrm{logit}(\mathrm{mean} y) - \mathrm{logit}(\mathrm{mean} p)$, calibration curve.

## 9. Metrics và validation thống kê

- **Discrimination:** ROC-AUC, PR-AUC (`average_precision`), Gini $= 2 \mathrm{AUC} - 1$, KS $=\max_t\lvert\mathrm{TPR}(t)-\mathrm{FPR}(t)\rvert$, precision/recall/F1/MCC/accuracy/specificity, confusion matrix tại threshold, approval rate, bad rate approved.
- **Bảng xếp hạng:** decile (decile 1 rủi ro nhất), lift, bad share, cumulative capture, cumulative lift; gains tại 5/10/20/30/50% bị từ chối.
- **So sánh mô hình:** bootstrap percentile CI (mặc định 1000 lần, seed 42, bỏ resample một lớp), paired bootstrap khác biệt AUC (p hai phía $2 \min(P(\mathrm{diff}\le 0), P(\mathrm{diff}\ge 0))$), DeLong (midrank Sun & Xu 2014, z hai phía), McNemar (mặc định hiệu chỉnh liên tục $\frac{(\lvert b-c\rvert-1)^2}{b+c}$), Wilson score 95%.
- **Stability:** PSI (bin từ phân vị expected, biên ±∞, eps `1e-6`), PSI categorical, CSI từng feature, KS drift, performance_by_period/backtest_table, stress scenario odds multiplier `m ∈ {1.0, 1.25, 1.5, 2.0}` với $p'=\frac{mp}{1-p+mp}$; báo mean PD, AUC, KS, Brier, bad rate top decile.
- **Business:** $\mathrm{expected\_loss} = \mathrm{PD} \mathrm{LGD} \mathrm{EAD}$; cost tại threshold (duyệt nếu $p < t$; bỏ sót bad `cost_fn=5`, từ chối good `cost_fp=1`); lợi nhuận kỳ vọng mỗi hồ sơ $= (1-p) \mathrm{margin} \mathrm{EAD} - p \mathrm{LGD} \mathrm{EAD}$ nếu duyệt, ngược lại 0; $\mathrm{margin} = (\mathrm{interest\_margin} - \mathrm{funding\_cost}) \mathrm{horizon\_years} = (0.22 - 0.03) 1 = 0.19$; strategy table 50 điểm threshold; `optimal_threshold` tối đa lợi nhuận kỳ vọng trên validation.

## 10. Risk engine: công thức và ranh giới giả định

### 10.1 Công thức
- **LGD workout:** $\mathrm{LGD} = 1 - \mathrm{PV}(\mathrm{recoveries})/\mathrm{EAD}$, kẹp `[0, 1]`.
- **CCF từ thay đổi hạn mức:** $\mathrm{CCF} = (\mathrm{Drawn\_default} - \mathrm{Drawn\_before}) / \mathrm{Undrawn\_before}$, kẹp `[0, 1]`.
- **EAD:** $\mathrm{EAD} = \mathrm{drawn} + \mathrm{CCF} \cdot \mathrm{undrawn}$.
- **LGD theo loại hợp đồng (giả định):** Cash loans `0.65`, Revolving loans `0.75`, mặc định `0.70`.
- **ECL 12 tháng:** $p\,\mathrm{LGD}\,\mathrm{EAD}\,(1+\mathrm{EIR})^{-\tau/12}$ với `timing_months` mặc định 6.0; `EIR` mặc định 0.15.
- **ECL lifetime:** hazard tháng $h=1-(1-p_{12})^{1/12}$; với $t=1,\ldots,12T$: xác suất vỡ nợ biên $(1-h)^{t-1}h$, chiết khấu $(1+\mathrm{EIR})^{-t/12}$; $p_{\mathrm{life}}=1-(1-h)^{12T}$, $(1-h)^{12}$; `lifetime_years` mặc định 3.
- **IFRS 9 staging (minh họa):** Stage 3 nếu $\mathrm{dpd} > 90$ hoặc `default_flag`; Stage 2 nếu $(\mathrm{pd\_now} - \mathrm{pd\_orig} \ge  0.05)$ hoặc $(\mathrm{pd\_now} / \max(\mathrm{pd\_orig}, 10^{-4}) \ge  2.0)$ hoặc $\mathrm{dpd} > 30$; còn lại Stage 1. Dự phòng ghi nhận: 12 tháng cho Stage 1, lifetime cho Stage 2, và $\mathrm{PD}=100\%$ ($\mathrm{LGD}\cdot\mathrm{EAD}$) cho Stage 3.
- **RWA standardised (rút gọn):** hệ số rủi ro theo grade A 0.50, B 0.75, C 1.00, D 1.00, E 1.50, F 1.50.
- **IRB retail-other (rút gọn):** PD floor `0.0003`; $k=\frac{1-e^{-35p}}{1-e^{-35}}$; $R = 0.03 k + 0.16 (1 - k)$; $z=\frac{\Phi^{-1}(p)+\sqrt R\,\Phi^{-1}(0.999)}{\sqrt{1-R}}$; $K = \max(\mathrm{LGD} \Phi (z) - \mathrm{PD} \mathrm{LGD}, 0)$; $\mathrm{RWA}/\mathrm{EAD} = 12.5 K$.
- **Credit policy minh họa:** hard decline nếu $\mathrm{score} < 560$ hoặc $\mathrm{pd} > 0.10$ hoặc $\mathrm{dti} > 0.50$ hoặc $\mathrm{lti} > 4.0$; soft `REFER` nếu $\mathrm{score} < 600$; còn lại `APPROVE`.
- **Báo cáo danh mục (`portfolio_risk`):** dùng test split, $\mathrm{EAD} = \max(\mathrm{AMT\_CREDIT}, 0)$, LGD theo loại hợp đồng, mặc định tất cả Stage 1; minh họa Stage 2 = top 20% PD, Stage 2+3 = top 2% PD vỡ nợ (Stage 3, $\mathrm{PD}=100\%$) + 18% tiếp theo Stage 2; stress odds `m ∈ {1.0, 1.25, 1.5, 2.0}` và LGD +10 điểm phần trăm đều chạy trên cùng nền staging (top 20% Stage 2); policy dùng proxy $\mathrm{DTI} = \mathrm{AMT\_ANNUITY}/\mathrm{AMT\_INCOME\_TOTAL}$, $\mathrm{LTI} = \mathrm{AMT\_CREDIT}/\mathrm{AMT\_INCOME\_TOTAL}$; ví dụ tính tay cho hồ sơ gần median PD.

### 10.2 Ranh giới giả định
- Đây là **mô phỏng giáo dục dựa trên giả định**, không phải triển khai IFRS 9 hay Basel hoàn chỉnh: không có forward-looking macro scenarios, không có PD through-the-cycle / downturn, không có EIR thực, không có recovery cash-flow schedule, không có collateral haircut phức tạp, không có correlation/portfolio model hay capital buffer.
- `staging`, `lgd_by_contract`, `ccf`, `eir`, `lifetime_years`, `sicr_*`, `capital_ratio`, `sound_ead_total`, `allow_rate` nằm trong `config.Assumptions` và có thể thay đổi; mọi output ECL có cờ `assumption_based` / ghi chú.
- Không dùng cho quyết định tín dụng thật, định giá, trích lập hay báo cáo cơ quan quản lý.

## 11. XAI, fairness và governance

- **SHAP:** cây (gồm CatBoost qua `catboost.Pool` với chỉ số categorical) dùng `TreeExplainer`; logreg/woe_logreg dùng `LinearExplainer` với background mẫu tối đa 200 dòng; dummy trả SHAP 0. SHAP tính trên **log-odds của lớp dương**; lấy mẫu mặc định 500 dòng, seed 42.
- **Giải thích:** global importance = mean `|SHAP|` top-k; local contributions; reason codes = top đóng góp SHAP dương; permutation importance (scoring ROC-AUC, mặc định 5 lần lặp; `analyze` dùng 3 lần trên 600 dòng test đầu); PDP 1 chiều với lưới 20 phân vị (thay giá trị feature, lấy mean predicted PD); `explain_single` cho API.
- **Lưu ý reason codes:** bundle `woe_logreg` dùng reason codes scorecard (điểm mất so với bin tốt nhất); các mô hình khác dùng SHAP dương qua `explain_single`; dummy không có lý do.
- **Fairness:** `group_metrics` trên test split theo `CODE_GENDER` và `AGE_BAND` (bin `[-inf, 30, 40, 50, inf]` → `<30`, `30-39`, `40-49`, `50+`, missing → `MISSING`); approval = $p < \mathrm{threshold}$; disparate impact so với nhóm có approval rate cao nhất, cờ khi tỷ lệ $< 0.8$ (four-fifths rule of thumb). Đây là chẩn đoán sàng lọc, không phải bằng chứng công bằng.
- **Registry:** `ModelRegistry(root=artifacts/registry)` gồm `index.json`, bundle `models/<name>/<version>.joblib`, `audit_log.jsonl`; mỗi entry có role `champion|challenger`, metrics, hyperparameters, data fingerprint, synthetic, data_source, seed. `set_champion` hạ champion cũ; `promote(name, version, min_auc_gain=0.0)` so `metrics.roc_auc` với champion → `promoted` hoặc `kept_champion`; audit events `register_model`, `load_model`, `set_champion`, `promote_champion`, `promotion_rejected`.
- **Cards:** `model_card.md` (name, version, role, data source/fingerprint, seed, intended use, hyperparams, test metrics, calibration, fairness, limitations, disclaimer auto-generated) và `data_card.md` (source, synthetic, fingerprint, target, audit summary, tables, notes về ngày/PIT/giả định/thuộc tính nhạy cảm).

## 12. MLOps: CLI, API, dashboard và báo cáo

- **CLI:** `make-data`, `audit`, `train`, `analyze`, `monitor`, `batch-predict`, `serve`, `status` (xem bảng trong README). Cờ chung `--seed`, `--data-source`, `--synthetic-rows`, `--max-rows`.
- **API (FastAPI):**
  - `GET /health`, `/model/info`, `/governance/models`, `/benchmark/summary`, `/monitoring/summary`, `/dashboard/summary`.
  - Truyền `SK_ID_CURR` để tra cứu lịch sử từ dữ liệu cục bộ tương ứng. Kiểm tra `history_available` để biết có tìm thấy dữ liệu hay không.
  - `POST /score` (nhận `{"application": {...}, "top_k_reasons": k}` hoặc dict application thô) → PD, score, grade, decision, threshold, reason codes; `POST /score/batch` (`{"applications": [...]}`) → danh sách kết quả (dùng `POST /ecl` cho mô phỏng ECL).
  - `POST /ecl`: `pd`, `drawn`, `undrawn` (mặc định 0), `contract_type` (mặc định Cash loans), `pd_origination`, `days_past_due`, `default_flag` → stage, pd, lgd, ead, ccf, eir, ecl_12m, ecl_lifetime, ecl_recognised, `assumption_based`, note.
  - `POST /policy`: `pd`, `score`, `dti=0`, `lti=0` → decision, reason, rules.
  - Thiếu champion → `503`; thiếu báo cáo → `404` kèm hướng dẫn chạy lệnh tương ứng; lệch fingerprint/model → `409`.
  - `ScoringService` đọc bảng aggregate đã cache (`agg_<fingerprint>_pit*.parquet`) khi có `SK_ID_CURR` (nếu thiếu `SK_ID_CURR`, `history_available=false` và các cột lịch sử để `NaN`), đồng thời cache `shap.TreeExplainer` và tính SHAP theo batch.
- **Dashboard:** React 19 + Vite 7 + TypeScript + Plotly (`dashboard/`), base `/app/`, build ra `dashboard/dist`; `vite.config.ts` proxy các path API về `http://127.0.0.1:8000`; phục vụ tại `/app` nếu đã build, nếu chưa `/` chuyển `/docs`. Các trang khái niệm: overview, data quality, EDA, feature selection & ablation, scorecard simulator, loan assessment, benchmarking, calibration, XAI, fairness, portfolio risk, ECL simulator, monitoring, governance.
- **Báo cáo:** `train` ghi `benchmark.*`, `predictions_*.parquet`, `champion_deciles/gains/strategy/stress.csv`, `champion.txt`; `analyze` ghi `dashboard_data.json`, `eda_summary.json`, `feature_selection.csv/md`, `ablation.csv/md`, `xai_global.csv`, `permutation_importance.csv`, `xai_pdp.csv`, `xai_report.md`, `xai_local.json`, `fairness_*.csv/md`, `calibration_report.csv/md`, `calibration_methods.csv`, `scorecard.csv/json/md`, `model_card.md` (copy sang `docs/MODEL_CARD.md`), `data_audit.*`, `dataset_info.json`, `portfolio_risk.json/md`, `analysis_summary.json`; `monitor` ghi `monitoring.json/md`.
- **Đóng gói & CI:** `Dockerfile` đa tầng (Node 22 alpine build dashboard → Python 3.12 slim runtime, `pip install --no-cache-dir .`, copy `dashboard/dist`, user không phải root `crip`, EXPOSE 8000, CMD `python -m crip serve --host 0.0.0.0 --port 8000`, volume cho data/artifacts/reports). `.github/workflows/ci.yml` có job `tests` (pytest, smoke synthetic với `CRIP_SYNTHETIC_ROWS=900`, `CRIP_SYNTHETIC_TEST_ROWS=250`, `CRIP_N_SPLITS=3`, `CRIP_OPTUNA_TRIALS=1`, `CRIP_OPTUNA_TIMEOUT=5`, chạy audit/train/analyze/status) và job `dashboard` (Node 22, `npm ci && npm run build`). Không có `Makefile`/`docker-compose.yml` trong repo.

## 13. Retrain và thay champion

1. Khi có dữ liệu mới: chạy lại `audit` → `train` (các mô hình mới đăng ký dạng challenger, phiên bản `v{n}`) → `analyze` → `monitor`.
2. Champion được pipeline chọn theo `val_roc_auc` (tie-break `val_expected_profit`), không theo test.
3. Thay champion có kiểm soát: dùng `registry.promote(name, version, min_auc_gain=...)` để so AUC của challenger với champion hiện tại; nếu đạt ngưỡng → `promoted` và audit log ghi `promote_champion`, nếu không → `kept_champion`/`promotion_rejected`.
4. Sau khi đổi champion, gọi lại `analyze` và `monitor` để làm mới model card, scorecard, báo cáo rủi ro, dashboard payload và monitoring; API tự nạp champion mới từ registry.

## 14. Chiến lược kiểm thử

- Thư mục `tests/` gồm các nhóm kiểm thử (một số test parametrize thành nhiều case): `test_data.py` (audit, sentinel, aggregate, PIT, split), `test_binning_woe.py` (WoE/IV tính tay, smoothing, binner, tính stateless), `test_stats.py` (BH-FDR, Mann-Whitney, KS, bootstrap, DeLong, McNemar, Wilson, PSI, VIF, screening), `test_evaluation.py` (discrimination, decile/gains, calibration, scorecard, risk engine), `test_leakage.py` (target/APP_MONTH không vào X, transformer chỉ fit train, selection trên validation, threshold), `test_zoo.py` (smoke fit/predict toàn bộ 9 mô hình, xác suất hợp lệ), `test_api.py` (health, model info, score, batch, missing/unseen fields, ECL flag, policy, governance/benchmark/monitoring, scoring service).
- Fixture `small_settings` dùng synthetic nhỏ (900/200 dòng, 3 fold, 2 trials, timeout 5s) để test nhanh, tất định, không cần dữ liệu Kaggle.
- Chạy cục bộ: `.\.venv\Scripts\python.exe -m pytest -q` từ thư mục gốc dự án. CI chạy cùng bộ test cùng smoke pipeline.

## 15. MLflow tùy chọn

- Cài `pip install -e ".[mlops]"` (gồm `mlflow>=2.14`, `evidently>=0.4`).
- `ModelRegistry.log_to_mlflow(...)` ghi params, metrics, tags, artifact nếu `mlflow` có sẵn; nếu chưa cài trả về `False` và không làm hỏng pipeline. Có thể cấu hình `CRIP_MLFLOW_TRACKING_URI` trong `.env` (mặc định bị comment trong `.env.example`). Không bắt buộc server MLflow để chạy dự án.
