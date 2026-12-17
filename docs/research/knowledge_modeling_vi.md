# Tri thức mô hình hoá rủi ro tín dụng — tổng hợp từ học liệu

> **Quy ước WoE.** Học liệu dùng $\ln[(G_b/G)/(B_b/B)]$, còn CRIP dùng $\ln[(B_b/B)/(G_b/G)]$. Đổi dấu cả WoE và hiệu tỷ trọng khi tính IV sẽ giữ nguyên IV. Xem [kiến trúc CRIP](../ARCHITECTURE.md).

Tài liệu này chắt lọc các khái niệm, công thức và con số mà bộ slide/notebook huấn luyện dùng để dạy mô hình hoá rủi ro tín dụng. Mọi khái niệm đều ghi kèm file nguồn trong `research/notes/` để tra cứu ngược.

## 0. Quy ước nguồn, dữ liệu và phạm vi

- **Tên nguồn**: viết tắt bằng tên file note (ví dụ `logistic_regression_working__ipynb.md`). Toàn bộ nằm trong `C:\credit-risk-platform\research\notes\`.
- **[Retail]** = ví dụ/định nghĩa hướng khách hàng cá nhân, thẻ tín dụng, khoản vay nhỏ. **[Corporate]** = doanh nghiệp, SME, DSCR/leverage. **[Chung]** = dùng cho cả hai hoặc phương pháp luận chung.
- **[SYN-500]** = dữ liệu tổng hợp `credit_risk_data_500_observations.csv` (500 dòng, 11 cột). **[SYN-1K]** = dữ liệu tổng hợp 1.000 khách do `logistic_regression__ipynb.md` tự sinh. **[SYN-10K]** = dữ liệu 10.000 dòng do `model_validation__ipynb.md` tự sinh. **[ILLUS]** = con số minh hoạ do slide tự đặt, không phải kết quả thực nghiệm.
- **Không có trong học liệu**: được nêu rõ thay vì suy diễn; các công thức chuẩn ngoài học liệu đều được đánh dấu *"công thức chuẩn, không có trong note"*.

### 0.1 Bức tranh dữ liệu xuất hiện trong học liệu

| Nguồn | Quy mô | Đặc điểm chính | Note nguồn |
|---|---|---|---|
| `credit_risk_data_500_observations.csv` **[SYN-500]** | 500 dòng × 11 cột | 9 feature số + `customer_id` + `default_flag`; 116 default (23,2%), 384 good (76,8%); 4 cột mỗi cột thiếu 25 giá trị (5,0%): `annual_income`, `employment_years`, `credit_score`, `debt_to_income` | `data_preparation_for_credit_risk_models__ipynb.md`, `credit_risk_data_500_observations__csv.md` |
| Khách hàng tổng hợp **[SYN-1K]** | 1.000 khách | Sinh ngẫu nhiên có xác suất default theo hàm logistic; accuracy 93,00%, ROC-AUC 0,790 | `logistic_regression__ipynb.md` |
| Portfolio tổng hợp **[SYN-10K]** | 10.000 khoản | Sinh `Predicted_PD` từ risk score + nhiễu; 298 default (2,98%); AUC 0,5581 | `model_validation__ipynb.md` |
| Số liệu minh hoạ trong slide **[ILLUS]** | 10.000 / 100.000 hồ sơ, ₹ | Nhiều bảng điểm, confusion matrix, EL, PSI; slide ghi rõ "illustrative" | nhiều deck, xem từng mục |

Không có note nào đề cập Home Credit hoặc Kaggle Home Credit; mọi số liệu notebook đều là dữ liệu tổng hợp.

## 1. Chuẩn bị dữ liệu

### 1.1 Target: Good/Bad, observation window và performance window [Chung; Retail/Corporate]

- **Định nghĩa target**: $Y_i = 1$ nếu trong *performance window* xảy ra ít nhất một sự kiện xấu theo chính sách, ngược lại $Y_i = 0$.
  - `Y_i`: nhãn của hồ sơ `i`; `1` = Bad, `0` = Good.
  - Sự kiện xấu [Retail]: default, write-off, không còn performing, hoặc DPD vượt ngưỡng chính sách (ví dụ 30 DPD — cách xử lý 30 DPD tuỳ chính sách). Ví dụ 12 tháng: observation date 01-Jan-2026, performance window 01-Jan-2026 → 31-Dec-2026.
  - Sự kiện xấu [Corporate]: 90+ DPD, default, distress-driven restructuring, insolvency/write-off; corporate thường yêu cầu quy tắc rõ cho cure, refinance, restructuring.
  - Nguồn: `target_variable_good_bad_observation_performance_window__pptx.md`.
- **Leakage do target**: mọi feature phải phản ánh thông tin có tại *decision timestamp*; feature chỉ có sau quyết định (ví dụ hành vi trả nợ sau giải ngân) là leakage dù dự báo rất tốt.
  - Nguồn: `target_variable_good_bad_observation_performance_window__pptx.md`; `module_2_ai_ml_tools_and_data_preparation_premium_deck__pptx.md`; `credit_risk_model_development_lifecycle__pptx.md`.
- **Right-censoring**: khoản vay mới chưa hết performance window chưa được gán Good chỉ vì chưa thấy sự kiện xấu; phải theo dõi độ chín của outcome và loại/censor bản ghi chưa quan sát đủ.
  - Nguồn: `target_variable_good_bad_observation_performance_window__pptx.md`.

### 1.2 Giá trị thiếu (missing values) [Chung; ví dụ SME]

- **Tỷ lệ thiếu** của cột `j`: $m_j=\frac1n\sum_{i=1}^n\mathbf1\{x_{ij}\text{ missing}\}$, với `n` = số dòng, `x_ij` = giá trị cột `j` của dòng `i`. Trên **[SYN-500]**: $m_j = 25/500 = 5{,}0\%$ cho 4 cột; tổng 100 ô thiếu.
  - Nguồn: `data_preparation_for_credit_risk_models__ipynb.md`.
- **Điền median chỉ học từ train**: $\tilde x_{\rm miss}=\operatorname{median}(x_{\rm train})$, fit `SimpleImputer(strategy="median")` trên `X_train`, sau đó `transform` lên `X_test`. Trên **[SYN-500]** sau khi loại bản ghi thiếu để phân tích biến, chỉ còn 404 dòng dùng cho variable selection.
  - Nguồn: `data_preparation_for_credit_risk_models__ipynb.md`; `variable_selection_working__ipynb.md`.
- **Cờ thiếu dữ liệu**: $M_i=\mathbf1\{x_i\text{ missing}\}$. Ví dụ **[ILLUS]** SME 10.000 hồ sơ, 12% thiếu thu nhập (1.200 hồ sơ): default rate nhóm thiếu 7,5% so với nhóm quan sát 3,0%. Bỏ hồ sơ thiếu làm mất 1.200 tín hiệu; điền median mù quáng có thể xoá mẫu rủi ro; thêm cờ giữ lại thông tin: `MissingIncome = 1`.
  - Số minh hoạ: dự kiến default nhóm thiếu $1.200 \cdot 7{,}5\% = 90$; nhóm quan sát $8.800 \cdot 3{,}0\% = 264$; tổng 354. (Slide in "90,5" — xem §5.)
  - Nguồn: `module_2_ai_ml_tools_and_data_preparation_premium_deck__pptx.md`.
- **Nguyên tắc**: missingness chỉ nên thành feature khi ổn định, giải thích được và được quản trị; nếu không có thể trở thành proxy ẩn. Nguồn: `module_2_ai_ml_tools_and_data_preparation_premium_deck__pptx.md`.

### 1.3 Outliers: IQR và capping [Chung]

- Với `Q1`, `Q3` là tứ phân vị 25%, 75% của cột: $\mathrm{IQR} = Q3 - Q1$; ngưỡng dưới $L = Q1 - 1{,}5 \mathrm{IQR}$; ngưỡng trên $U = Q3 + 1{,}5 \mathrm{IQR}$; capping $x* = \min(\max(x, L), U)$.
  - `IQR`: khoảng biến thiên tứ phân vị; `L`, `U`: biên winsorize.
  - Trong `data_preparation_for_credit_risk_models__ipynb.md`, `Q1/Q3` được tính **trên train**, sau đó áp **cùng biên** cho cả train và test (`clip`), tránh rò rỉ phân phối test.
  - Nguồn: `data_preparation_for_credit_risk_models__ipynb.md`.

### 1.4 Encoding [Chung — học liệu không trình bày]

- Không có note nào trình bày one-hot, label encoding hay target encoding; **[SYN-500]** toàn bộ feature đều là số, nên bước encoding không xuất hiện. Cách "biến đổi" biến liên tục được dạy thay thế là **binning → WOE** (§2.3, §3.6 scorecard), gắn với scorecard [Retail] nhưng dùng được cho cả hai.
  - Nguồn: `data_preparation_for_credit_risk_models__ipynb.md`; `woe_binning_credit_risk_premium__pptx.md`.

### 1.5 Scaling [Chung]

- **RobustScaler**: $x' = (x - \mathrm{median})/\mathrm{IQR}$; dùng trong pipeline chuẩn bị dữ liệu **[SYN-500]**, fit trên train, transform test. `median`, `IQR` lấy từ train.
  - Nguồn: `data_preparation_for_credit_risk_models__ipynb.md`.
- **StandardScaler**: $z = (x - \mu )/\sigma$; `μ`, `σ` là trung bình, độ lệch chuẩn của train. Dùng trước logistic regression để các hệ số so sánh được theo độ lệch chuẩn; fit trên `X_train`, transform `X_test`.
  - Nguồn: `logistic_regression_working__ipynb.md`; `logistic_regression_credit_risk_6_slides__pptx.md` (lưu ý hệ số đổi theo scale).

### 1.6 Mất cân bằng lớp (imbalance), class weight, SMOTE [Chung; Retail]

- **[SYN-500]**: default 116/500 = 23,2%, good 384/500 = 76,8% — mất cân bằng nhẹ. Các deck cảnh báo accuracy là thước đo dễ đánh lừa khi lớp thiểu số ít; ví dụ **[ILLUS]** phát hiện gian lận với 80 TP, 20 FN, 920 FP: $\mathrm{Precision} = 80/(80+920) = 8{,}0\%$, $\mathrm{Recall} = 80/(80+20) = 80{,}0\%$, gánh nặng `920` review giả. Nguồn: `module_2_ai_ml_tools_and_data_preparation_premium_deck__pptx.md`; `credit_scorecard_performance_evaluation__pptx.md` (red flag "accuracy dominates reporting").
- **Class weight cân bằng** (dùng trong challenger RandomForest của script monitoring): $w_c = n / (K \cdot n_c)$, với `n` = tổng mẫu, `K` = số lớp (2), `n_c` = số mẫu lớp `c`. Trọng số này làm lớp thiểu số có tổng trọng số ngang lớp đa số: $w_1 n_1 = w_0 n_0 = n/2$.
  - Nguồn: `credit_risk_9_4_backtesting_9_5_stability_9_6_benchmarking__py.md` (`class_weight="balanced"`).
- **SMOTE/oversampling/undersampling**: không có trong học liệu; không có thử nghiệm SMOTE nào trong các note.

### 1.7 Chia train/validation/test và stratified k-fold [Chung]

- **Hold-out phân tầng**: `train_test_split(X, y, test_size=0,30, stratify=y, random_state=42)` → **[SYN-500]** 350 train / 150 test; tỷ lệ lớp được giữ nhờ `stratify=y`. Các notebook khác cũng dùng 70/30 + `stratify=y` cho logistic, cây quyết định.
  - Nguồn: `data_preparation_for_credit_risk_models__ipynb.md`; `logistic_regression_working__ipynb.md`; `decision_tree_in_python__ipynb.md`.
- **Stratified k-fold / cross-validation**: không được trình bày chi tiết trong học liệu (không có vòng lặp KFold nào trong các note). Các deck chỉ cảnh báo "random split only" bỏ qua time/cohort drift và yêu cầu **out-of-time (OOT)** validation. Nguồn: `credit_scorecard_performance_evaluation__pptx.md`; `credit_risk_model_validation_final_premium_design__pptx.md`.

### 1.8 Kiểm soát leakage [Chung]

- Nguyên tắc: feature phải join **point-in-time** đúng thời điểm quyết định; kiểm tra target leakage, duplicate theo application key, ngày tháng nhất quán, giữ version cho transformation code. Ví dụ **[ILLUS]**: 12% thiếu thu nhập, 8% hồ sơ trùng, nhiều định dạng ngày bureau, override thủ công bằng spreadsheet — đều phải xử lý trước khi model.
  - Nguồn: `module_2_ai_ml_tools_and_data_preparation_premium_deck__pptx.md`; `target_variable_good_bad_observation_performance_window__pptx.md`.
- **Hệ quả định lượng của leakage**: outcome information lọt vào feature làm metric validation bị thổi phồng; red flag khi train tốt nhưng OOT kém. Nguồn: `credit_scorecard_performance_evaluation__pptx.md`; `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`; `credit_risk_model_development_lifecycle__pptx.md`.

### 1.9 Feature engineering: chỉ tiêu có ý nghĩa kinh tế [Chung; Corporate]

- **Utilisation** = $\frac{\mathrm{Balance}}{\mathrm{Limit}}$; ví dụ ₹4,0L / ₹5,0L = 80%. Chuẩn hoá theo hạn mức giúp so sánh hành vi sử dụng tín dụng thay vì số dư thô. Nguồn: `credit_risk_model_development_lifecycle__pptx.md`.
- **Chỉ tiêu doanh nghiệp [Corporate]**: $\mathrm{Debt}/\mathrm{EBITDA} = 45/18 = 2{,}50$; $\mathrm{Interest} \mathrm{Coverage} = \mathrm{EBITDA}/\mathrm{Interest} = 18/5 = 3{,}60$; DSCR, leverage, revenue growth, utilization dùng làm feature/case. Ví dụ DSCR 1,18x, leverage 3,4x, utilization 81% trong case SME. Nguồn: `credit_risk_data_complete_overview__pptx.md`; `explainable_ai_shap_credit_risk_premium__pptx.md`.
- **Nguyên tắc**: feature phải có ý nghĩa kinh tế, ổn định, giải thích được và không leakage; kiểm tra lineage trước khi chọn. Nguồn: `credit_risk_model_development_lifecycle__pptx.md`.

### 1.10 Năm nhóm dữ liệu đầu vào [Chung; Corporate/Retail]

- Application (mục đích, thu nhập, thâm niên, số tiền đề nghị), Bureau (lịch sử tín dụng, inquiries, delinquencies), Behavioural (DPD, utilisation, payment patterns), Financial (doanh thu, EBITDA, DSCR, cash-flow [Corporate]), Transactional (dòng tiền, tính ổn định giao dịch). Quyết định tín dụng là bài toán tích hợp dữ liệu, không phải một điểm số đơn lẻ. Nguồn: `credit_risk_data_complete_overview__pptx.md`; `credit_risk_model_development_lifecycle__pptx.md`.

## 2. Lựa chọn biến (feature selection)

### 2.1 Tương quan (correlation) [Chung]

- Hệ số Pearson: $r_{xy}=\frac{\sum_i(x_i-\bar x)(y_i-\bar y)}{\sqrt{\sum_i(x_i-\bar x)^2\sum_i(y_i-\bar y)^2}}$; `x̄`, `ȳ` là trung bình mẫu; $r ∈ [-1, 1]$.
  - *Công thức chuẩn, không có trong note*; note dùng `DataFrame.corr()` (mặc định Pearson) và heatmap.
- Ngưỡng loại cặp trùng thông tin: `|r| ≥ 0,70`. Trên **[SYN-500]** (404 dòng sau `dropna`): không cặp nào vượt 0,70; cao nhất là `annual_income`–`loan_amount` $r = 0{,}5758$; `utilization_ratio` với `annual_income` `0,3957`.
  - Nguồn: `variable_selection__ipynb.md`; `variable_selection_working__ipynb.md`.

### 2.2 VIF (Variance Inflation Factor) [Chung]

- $\mathrm{VIF}_j=\frac{1}{1-R_j^2}$, với $R_j^2$ là R² của hồi quy OLS biến `X_j` theo tất cả biến còn lại. Diễn giải trong note: $< 5$ chấp nhận được; `5–10` có thể đa cộng tuyến; $> 10$ đa cộng tuyến mạnh cần điều tra.
  - Nguồn: `variable_selection__ipynb.md`; `variable_selection_working__ipynb.md`.
- Kết quả **[SYN-500]**, 404 dòng: `credit_score` 31,35; `age` 16,53; `debt_to_income` 6,59; `num_open_accounts` 6,53; `utilization_ratio` 5,11; `loan_amount` 4,08; `annual_income` 3,54; `employment_years` 2,04; `delinquencies_2yr` 1,67. Cờ `High_VIF_Flag` bật cho 5 biến VIF > 5.
  - **Cảnh báo kỹ thuật**: notebook gọi `variance_inflation_factor(X_vif.values, i)` **không thêm cột hằng số**, nên VIF bị thổi phồng (R² uncentered) — mâu thuẫn với ma trận tương quan nơi `|r|` lớn nhất chỉ 0,576. Tính lại trên đúng 404 dòng của CSV với intercept cho VIF 1,01–1,67 (cao nhất `annual_income` 1,67), tức không có đa cộng tuyến nghiêm trọng. Xem trích dẫn ở §5.3. Nguồn: `variable_selection_working__ipynb.md`.

### 2.3 IV và WoE [Chung; gắn scorecard Retail]

- **Binning**: chia biến liên tục thành `K` bin (equal-width, equal-frequency, hoặc supervised theo bad rate/WOE và business logic). Trong **[SYN-500]**, `calculate_iv` dùng `pd.qcut(..., q=10)` — 10 bin tần số gần bằng nhau; sau đó thay $\mathrm{dist\_good} = 0$ hoặc $\mathrm{dist\_bad} = 0$ bằng $\varepsilon=10^{-6}$ để tránh `log(0)`.
  - Nguồn: `woe_binning_credit_risk_premium__pptx.md`; `variable_selection__ipynb.md`; `information_value_iv_credit_risk_premium__pptx.md`.
- **Weight of Evidence** của bin `k`: $\mathrm{WoE}_k=\ln\frac{G_k/G}{B_k/B}$
  - `G_k, B_k`: số good/bad trong bin `k`; `G, B`: tổng good/bad toàn mẫu; `%Good_k`, `%Bad_k` là tỷ trọng rời rạc theo tổng. $\mathrm{WoE} > 0$ → bin an toàn hơn trung bình; $\mathrm{WoE} < 0$ → rủi ro hơn. Nguồn: `woe_binning_credit_risk_premium__pptx.md`; `variable_selection__ipynb.md`.
- **Information Value** của biến: $\mathrm{IV}=\sum_k(p_k-q_k)\ln\frac{p_k}{q_k}$, với $p_k = \%\mathrm{Good}_k$, $q_k = \%\mathrm{Bad}_k$. `IV` luôn không âm, đo tổng khả năng phân biệt good/bad sau khi binning.
  - Ngưỡng trong note: $< 0{,}02$ rất yếu; `0,02–0,10` yếu; `0,10–0,30` trung bình; `0,30–0,50` mạnh; $> 0{,}50$ rất mạnh/nghi ngờ leakage hoặc overfit. Notebook dùng ngưỡng sàng lọc $\mathrm{IV} \ge  0{,}02$. Nguồn: `information_value_iv_credit_risk_premium__pptx.md`; `variable_selection__ipynb.md`; `variable_selection_working__ipynb.md`.
- **Ví dụ số [ILLUS]** (1.000 Good, 300 Bad; bin thu nhập):  
  `< ₹40k`: `%Good 30%`, `%Bad 40%` → $\mathrm{WoE} = \ln(0{,}30/0{,}40) = -0{,}288$, đóng góp $(0{,}30-0{,}40)(-0{,}288) = 0{,}0288$.  
  `₹40–70k`: $45\% / 40\%$ → $\mathrm{WoE} = +0{,}118$, đóng góp `0,0059`.  
  `> ₹70k`: $25\% / 20\%$ → $\mathrm{WoE} = +0{,}223$, đóng góp `0,0112`.  
  Tổng $\mathrm{IV} = 0{,}0459$ (mức yếu). Nguồn: `woe_binning_credit_risk_premium__pptx.md`; `information_value_iv_credit_risk_premium__pptx.md`.
- **IV trên [SYN-500]** (404 dòng): `debt_to_income` 0,3021; `utilization_ratio` 0,2886; `credit_score` 0,1889; `age` 0,1666; `employment_years` 0,1229; `loan_amount` 0,0912; `num_open_accounts` 0,0814; `annual_income` 0,0662; `delinquencies_2yr` 0,0327. Cả 9 biến vượt 0,02. Nguồn: `variable_selection_working__ipynb.md`.

### 2.4 Kiểm định đơn biến: chi-square, ANOVA, Mann-Whitney, KS [Chung — phần lớn không có]

- **Chi-square / ANOVA / Mann-Whitney**: không có trong bất kỳ note nào (không có `chi2`, `f_classif`, `SelectKBest`, `mannwhitneyu`). Học liệu thay bằng: WOE/IV + bad-rate pattern + monotonicity + correlation/VIF + business logic. Nguồn: `logistic_regression_credit_risk_6_slides__pptx.md` (slide "Variable Selection in Logistic Regression"); `variable_selection__ipynb.md`.
- **KS** được dạy như metric *đánh giá xếp hạng* (§3.6), không phải test chọn biến; chi-square chỉ xuất hiện như goodness-of-fit khi backtesting. Nguồn: `credit_risk_backtesting_premium__pptx.md`.

### 2.5 L1/Lasso và regularization [Chung — không có Lasso]

- Không note nào trình bày L1/Lasso, ElasticNet hay hệ số phạt của logistic; notebook `logistic_regression_working__ipynb.md` gọi `LogisticRegression(solver="lbfgs", max_iter=10000)` với mặc định sklearn (L2, `C=1.0`) nhưng không thảo luận regularization. XGBoost có `reg_alpha` (L1) / `reg_lambda` (L2) như tham số kiểm soát phức tạp. Nguồn: `logistic_regression_working__ipynb.md`; `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`.
- **Chọn biến bằng tree importance**: notebook cây quyết định xuất `model.feature_importances_` (impurity importance); cảnh báo: importance không phải nhân quả, biến tương quan chia sẻ importance cho nhau. Nguồn: `decision_tree_in_python__ipynb.md`; `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`.
- **Permutation importance** (định nghĩa trong deck, không có code): với biến `j`, xáo trộn cột `j` rồi đo $\Delta_j=M_{\rm original}-M_{\rm permuted}$; xếp hạng theo `Δ_j` lớn. Deck đánh giá đây là thước đo gắn trực tiếp hơn với đóng góp dự đoán. Nguồn: `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`.
- **SHAP** dùng cho cả chọn biến (global `mean|SHAP|`) lẫn giải thích từng hồ sơ — xem §4. Nguồn: `explainable_ai_shap_credit_risk_premium__pptx.md`.

### 2.6 Ổn định của biến (stability) [Chung]

- Sau khi chọn, biến phải được kiểm tra **ổn định**: $\mathrm{CSI}_j=\sum_k(A_{jk}-E_{jk})\ln\frac{A_{jk}}{E_{jk}}$ (cùng dạng PSI, tính cho từng đặc trưng `j`); `A`, `E` là tỷ trọng hiện tại và tham chiếu. CSI dùng để chỉ ra *biến nào* gây dịch chuyển. Nguồn: `model_stability_psi_csi_backtesting_premium__pptx.md`.
- IV cao phải được kiểm tra out-of-time, leakage và business sense; hướng dẫn: IV là thống kê xếp hạng/sàng lọc, không chứng minh quan hệ nhân quả hay phù hợp production. Nguồn: `information_value_iv_credit_risk_premium__pptx.md`.

### 2.7 Hệ quả của mẫu nhỏ (500 dòng) [SYN-500]

- `dropna` để tính selection làm mất 96/500 dòng (19,2%), chỉ còn 404 dòng; ngưỡng tương quan 0,70 không bắt được cặp nào; VIF cao bất thường do thiếu intercept (§5.3).
- Với 10 bin và 404 dòng, trung bình ~40 quan sát/bin; đếm trực tiếp trên `credit_risk_data_500_observations.csv` cho thấy 404 dòng đủ dữ liệu gồm 96 bad (23,8%) → ~9–10 bad/bin, đủ để IV/WoE dao động mạnh khi thay đổi bin hoặc mẫu. Các deck cảnh báo "small bad count" làm KS/AUC nhảy vọt; cần khoảng tin cậy và lặp mẫu. Nguồn: `variable_selection_working__ipynb.md`; `credit_scorecard_performance_evaluation__pptx.md`; `credit_risk_data_500_observations__csv.md`.

### 2.8 Unsupervised và econometric (bổ trợ) [Chung; ILLUS]

- **K-means / PCA / hierarchical / DBSCAN / association**: được liệt kê trong bản đồ kỹ thuật; khuyến nghị K-means: chuẩn hoá biến trước, thử nhiều `k`, dùng silhouette/stability diagnostics, kiểm tra kích thước cluster và drift, profile cluster theo kinh tế; không biến cluster thành chính sách khi chưa validate. Nguồn: `ai_ml_unsupervised_supervised_econometric_techniques_premium_deck__pptx.md`.
- **Hồi quy kinh tế lượng**: ví dụ $\mathrm{PD} = \beta _0 + \beta _1 \mathrm{leverage} + \beta _2 \mathrm{unemployment}$; hệ số là **marginal association có điều kiện**, SE phản ánh bất định, residual là phần chưa giải thích; caveat: biến bỏ sót, nhân quả ngược, sai số đo lường có thể làm sai diễn giải — không mặc định nhân quả. Nguồn: `ai_ml_unsupervised_supervised_econometric_techniques_premium_deck__pptx.md`.

## 3. Mô hình và đánh giá

### 3.1 Logistic Regression: log-odds, odds ratio, MLE [Chung; ví dụ Retail]

- **Odds**: $\mathrm{Odds} = P(\mathrm{Default})/(1 - P(\mathrm{Default}))$; ví dụ P = 0,10 → 0,10/0,90 = 0,111; P = 0,50 → 1,00. **Log-odds/logit**: $\ln[P/(1-P)] = \beta _0 + \beta _1X_1 + \ldots  + \beta_k X_k = z$.
- **Hàm logistic**: $\mathrm{PD} = 1/(1 + e^{-z})$. Ký hiệu: `β₀` intercept, `β_j` hệ số biến `X_j`, `z` linear predictor; `PD` xác suất default. Nguồn: `logistic_regression_for_credit_risk__pptx.md`; `logistic_regression_credit_risk_6_slides__pptx.md`; `semi_supervised_rl_model_estimation_performance_evaluation_credit_risk__pptx.md`.
- **Odds ratio**: $\mathrm{OR}_j = e^{\beta _j}$; $\mathrm{OR} > 1$ làm tăng odds default, $\mathrm{OR} < 1$ làm giảm. Ví dụ **[ILLUS]**: $\beta  = +0{,}08 \to  \mathrm{OR} = 1{,}083$; $\beta  = +1{,}20 \to  3{,}320$; $\beta  = +0{,}55 \to  1{,}733$; $\beta  = -0{,}00002 \to  0{,}99998$. Lưu ý: hệ số không phải % điểm thay đổi của PD; tác động lên PD phụ thuộc mức nền và biến khác.
  - Nguồn: `logistic_regression_credit_risk_6_slides__pptx.md`; `logistic_regression_for_credit_risk__pptx.md`; `logistic_regression_working__ipynb.md` (`Odds_Ratio = np.exp(Coefficient)`).
- **Ví dụ tính [ILLUS, Retail]** khoản vay ₹10 lakh: $\beta _0 = -2{,}00$; thu nhập $-0{,}00001 \cdot 70.000 = -0{,}70$; utilization $+1{,}20 \cdot 0{,}60 = +0{,}72$; past DPD `+0,80`; tenure $-0{,}10 \cdot 3 = -0{,}30$ → $z = -2{,}00 - 0{,}70 + 0{,}72 + 0{,}80 - 0{,}30 = -1{,}48$ → $\mathrm{PD}=1/(1+e^{1{,}48})\approx18{,}5\%$. Nguồn: `logistic_regression_for_credit_risk__pptx.md`.
- **Ước lượng**: học liệu không viết công thức MLE/log-likelihood cho logistic; chỉ nêu quy trình fit bằng `LogisticRegression(solver="lbfgs", max_iter=10000, random_state=...)` trên biến đã `StandardScaler`, dự báo xác suất lớp 1 (`predict_proba[:,1]`) và dùng ngưỡng `0,50`. Trên **[SYN-500]**: accuracy/AUC/confusion matrix được xuất nhưng note không ghi giá trị in ra; trên **[SYN-1K]** accuracy 93,00% và ROC-AUC 0,790 (dữ liệu sinh có tín hiệu mạnh nên con số không đại diện **[SYN-500]**).
  - Nguồn: `logistic_regression_working__ipynb.md`; `logistic_regression__ipynb.md`.
- **Scorecard từ logistic** [Retail]: $\mathrm{Score} = A + B \ln(\mathrm{Odds})$, $\mathrm{Odds} = \mathrm{Good}/\mathrm{Bad}$, $B = \mathrm{PDO}/\ln(2)$, $A = \mathrm{Base} - B \ln(\mathrm{BaseOdds})$. Ký hiệu: `PDO` = points to double the odds; `A` offset, `B` factor. Ví dụ **[ILLUS]**: BaseScore 600, BaseOdds 20:1, PDO 20 → $B = 20/\ln2 = 28{,}85$; $A = 600 - 28{,}85 \ln20 = 513{,}56$; $\mathrm{Score} = 600 + 28{,}85 \ln(\mathrm{Odds}/20)$; 20:1 → 600, 40:1 → 620. Nguồn: `credit_scorecard_premium_training__pptx.md`.

### 3.2 Cây quyết định CART: Gini, entropy, split gain [Chung]

- **Gini impurity** tại node: $\mathrm{Gini} = 1 - \sum _i p_i^2$; **Entropy**: $H = -\sum _i p_i \log_2 p_i$; `p_i` = tỷ lệ lớp `i` trong node. Node càng thuần nhất thì Gini/entropy càng thấp. Split được chọn theo mức giảm impurity lớn nhất.
- **Information gain** (công thức chuẩn, note chỉ diễn đạt bằng lời "largest reduction in impurity"): $\Delta I=I_P-\sum_{c\in\{L,R\}}\frac{N_c}{N_P}I_c$, với `I` là Gini hoặc entropy, `N_c` số mẫu nhánh con. Nguồn: `decision_tree_credit_risk_ppt__pptx.md`.
- **Cấu hình và kết quả [SYN-500]**: `DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=20, random_state=42)`; accuracy 0,7133; ROC-AUC 0,5785; confusion matrix `[[104, 11], [32, 3]]` (lớp dương = default: TP = 3, FN = 32, FP = 11, TN = 104). $\mathrm{Accuracy} = (104+3)/150 = 0{,}7133$; recall default $= 3/35 \approx  8{,}6\%$; precision $= 3/14 \approx  21{,}4\%$ — cây gần như bỏ sót lớp bad. Nguồn: `decision_tree_in_python__ipynb.md`.
- Luật minh hoạ [ILLUS]: root $\mathrm{Debt}-\mathrm{to}-\mathrm{Income} \mathrm{Ratio} > 40\%$; nhánh NO hỏi utilization, nhánh YES hỏi recent delinquencies; lá dự đoán Good/Bad. Nguồn: `decision_tree_credit_risk_ppt__pptx.md`.

### 3.3 Random Forest: bagging + feature subsampling [Chung; ví dụ Retail]

- Cơ chế: (1) bootstrap `n` dòng cho mỗi cây; (2) chọn ngẫu nhiên tập con feature tại mỗi split; (3) trồng nhiều cây; (4) trung bình PD hoặc bỏ phiếu. $\hat y_{\rm RF}(x)=\frac1T\sum_{t=1}^T f_t(x;\theta_t)$, `T` = số cây, `θ_t` = mẫu bootstrap + tập feature ngẫu nhiên của cây `t`. Mục tiêu chính là giảm variance; sai số các cây không tương quan hoàn toàn nên aggregation ổn định hơn một cây.
  - Nguồn: `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`.
- **[ILLUS]** portfolio 10.000 khoản vay tiêu dùng: Applicant A PD 2,8%, Applicant B PD 11,6%; RF AUC 0,82, KS 48. Nguồn: `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`.
- **Tầm quan trọng**: impurity/gain importance nhanh nhưng có thể đánh lừa; biến tương quan chia sẻ importance; importance không chứng minh nhân quả. Nguồn: `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`; `decision_tree_in_python__ipynb.md`.

### 3.4 Gradient Boosting / XGBoost: additive, residual, shrinkage [Chung; Retail]

- **Mô hình cộng dồn**: $F_M(x)=\sum_{m=1}^M\eta f_m(x)$, `f_m` là cây thứ `m`, `η` = learning rate/shrinkage, `M` = số vòng boosting (`n_estimators`). Mỗi cây mới học phần **residual/pseudo-residual** mà ensemble hiện tại còn sai; classification thường tối ưu **log loss** (objective khả vi) thay vì đếm đúng/sai.
  - `η` nhỏ → học chậm, thường cần nhiều cây hơn; `η` lớn → fit nhanh, dễ overfit. Nguồn: `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`.
- **Hyperparameter chính**: `n_estimators` (số vòng, dùng early stopping); `max_depth` (độ sâu, tăng tương tác nhưng dễ overfit); `learning_rate`; `subsample` (tỷ lệ dòng, thêm stochasticity); `colsample_bytree` (tỷ lệ feature); `min_child_weight` (càng cao càng thận trọng); `reg_alpha`/`reg_lambda` (phạt L1/L2). Nguồn: `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`.
- **So sánh RF vs XGBoost [ILLUS]**: RF AUC 0,82/KS 48, ổn định trên hai mẫu validation; XGBoost AUC 0,85/KS 52 nhưng tinh chỉnh phức tạp, cần kiểm soát mạnh hơn. Giá trị kinh tế minh hoạ: `1.000 × ₹150.000 × 2% × 60% = ₹1,8 triệu` EL tránh được — slide nhấn mạnh đây không phải bằng chứng nhân quả, phụ thuộc cut-off, hành động, pricing, recovery; $\mathrm{Business} \mathrm{value} = \mathrm{predictive} \mathrm{lift} \cdot \mathrm{decision} \mathrm{response}$. Nguồn: `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`.
- **LightGBM và CatBoost**: không được đề cập trong bất kỳ note nào; học liệu chỉ dạy RF và XGBoost. Không có so sánh XGBoost vs LightGBM vs CatBoost trong nguồn.

### 3.5 Ma trận nhầm lẫn và metric phân loại [Chung]

- Với lớp dương = default: `TP`, `FN`, `FP`, `TN` là số dự báo đúng bad, bỏ sót bad, báo động giả, đúng good.
  - $\mathrm{Precision} = \mathrm{TP}/(\mathrm{TP}+\mathrm{FP})$; $\mathrm{Recall}/\mathrm{TPR} = \mathrm{TP}/(\mathrm{TP}+\mathrm{FN})$; $F1 = 2 \mathrm{Precision} \mathrm{Recall}/(\mathrm{Precision}+\mathrm{Recall})$; $\mathrm{Accuracy} = (\mathrm{TP}+\mathrm{TN})/(\mathrm{TP}+\mathrm{TN}+\mathrm{FP}+\mathrm{FN})$; $\mathrm{FPR} = \mathrm{FP}/(\mathrm{FP}+\mathrm{TN})$.
  - *Công thức chuẩn, không có trong note*; note minh hoạ bằng ví dụ (80 TP, 20 FN, 920 FP → precision 8,0%, recall 80,0%) và confusion matrix cây quyết định. Nguồn: `module_2_ai_ml_tools_and_data_preparation_premium_deck__pptx.md`; `decision_tree_in_python__ipynb.md`; `credit_scorecard_performance_evaluation__pptx.md`.
- **Điểm cần nhớ**: accuracy cao có thể che lấp khả năng xếp hạng kém khi lớp bad ít; deck liệt kê "class imbalance: accuracy dominates reporting" là red flag. Nguồn: `credit_scorecard_performance_evaluation__pptx.md`; `module_6_ai_ml_case_studies_practitioner_perspectives__pptx.md` (red flag "Imbalanced classes").

### 3.6 Discrimination: ROC-AUC, Gini, KS, Lift/Gains, decile [Chung; Retail scorecard]

- **ROC-AUC**: diện tích dưới đường ROC (TPR theo FPR); tương đương xác suất một bad ngẫu nhiên được xếp hạng rủi ro cao hơn một good ngẫu nhiên (với quy ước chiều score đúng). **[ILLUS]** AUC 0,86. Nguồn: `credit_scorecard_performance_evaluation__pptx.md`; `model_validation__ipynb.md`.
- **PR-AUC**: chỉ được nêu tên một lần trong capstone ("Discrimination: ROC-AUC / PR-AUC"), không có công thức hay ví dụ trong học liệu. Công thức chuẩn (không có trong note): $\mathrm{PR\!-\!AUC}=\int_0^1\mathrm{Precision}(r)\,dr$ (diện tích dưới đường Precision–Recall; tương đương average precision khi tính rời rạc), phù hợp khi lớp bad rất ít. Nguồn: `ai_credit_crisis_final_capstone_risk_ai_2026__pptx.md`.
- **Gini**: $\mathrm{Gini} = 2 \mathrm{AUC} - 1$; AUC 0,86 → Gini 0,72. Trên **[SYN-10K]**: AUC 0,5581 → Gini 0,1161 (≈ 2×0,5581−1). Nguồn: `credit_scorecard_performance_evaluation__pptx.md`; `model_validation__ipynb.md`.
- **KS**: $\mathrm{KS}=\max_s\lvert F_{\rm bad}(s)-F_{\rm good}(s)\rvert$ (tương đương $\max(\mathrm{TPR} - \mathrm{FPR})$), đo khoảng cách dọc lớn nhất giữa hai phân phối tích luỹ. Bảng **[ILLUS]** 5 score band cho `Cum.Bad` 20/45/70/90/100% và `Cum.Good` 5/15/35/65/100% → KS = 35 điểm tại band 561–600. Trên **[SYN-10K]**: KS = $\max(\mathrm{TPR}-\mathrm{FPR})$ = 0,1063 (10,63%); ngưỡng "optimal threshold" trong notebook được chọn tại điểm KS cực đại = 0,0200. Nguồn: `credit_scorecard_performance_evaluation__pptx.md`; `model_validation__ipynb.md`.
- **Lift@x**: $\mathrm{Lift}(x)=\mathrm{Gain}(x)/x$. **Gain**: $\mathrm{Gain}(x)=B_{\mathrm{top}\,x}/B$. Ví dụ **[ILLUS]** 10.000 hồ sơ, bad rate 5% (500 bad): top 5% bắt 15,5% bad → $\mathrm{Lift} = 15{,}5\%/5\% = 3{,}1$; top 10% lift 1,28× trên **[SYN-10K]** (bad rate top 10% 3,80% / 2,98% = 1,28×). Nguồn: `credit_scorecard_performance_evaluation__pptx.md`; `model_validation__ipynb.md`.
- **Decile analysis**: xếp hạng theo score, chia 10 band, tính bad rate, %bad captured, lift từng band; **[SYN-10K]** xuất bảng decile (`decile_table`) và lưu `credit_scorecard_decile_analysis.csv`. Nguồn: `model_validation__ipynb.md`.
- **Cảnh báo**: AUC/KS/Gini cao là điều kiện cần, không đủ; phải xem calibration, stability, fairness, policy và kinh tế. Nguồn: `credit_scorecard_performance_evaluation__pptx.md`; `ai_credit_crisis_final_capstone_risk_ai_2026__pptx.md`.

### 3.7 Calibration: expected vs observed, slope/intercept, Brier [Chung]

- **Calibration**: so sánh PD dự báo với tần suất default thực tế theo band. $\mathrm{Expected} = \sum _b N_b \mathrm{PD}_b$; $\mathrm{Observed} = \sum _b D_b$; $\mathrm{Gap} = \mathrm{Observed} \mathrm{rate} - \mathrm{Predicted} \mathrm{rate}$. Ví dụ **[ILLUS]** 10.000 tài khoản, 5 band: $2.000 \cdot 1{,}5\% + 2.500 \cdot 3\% + 2.500 \cdot 6\% + 2.000 \cdot 11\% + 1.000 \cdot 18\% = 30+75+150+220+180 = 655$; thực tế $34+85+138+250+200 = 707$; observed 7,07% vs predicted 6,55% → gap +0,52 pp (dự báo thấp hơn thực tế).
  - Nguồn: `model_validation_discrimination_calibration_stability__pptx.md`; `credit_risk_model_validation_final_premium_design__pptx.md`.
- **Calibration slope & intercept** (hồi quy outcome lên logit(PD)): lý tưởng $\mathrm{intercept} \approx  0$, $\mathrm{slope} \approx  1$. $\mathrm{Intercept} > 0$ → rủi ro thực tế cao hơn dự báo; $\mathrm{Intercept} < 0$ → dự báo cao hơn thực tế. $\mathrm{Slope} < 1$ → dự báo quá cực đoan (spread quá rộng); $\mathrm{Slope} > 1$ → dự báo quá nén. Ví dụ: intercept +0,10 và slope 0,75 → nền rủi ro cao hơn nhưng spread hẹp/dự báo quá cực đoan. Nguồn: `model_validation_discrimination_calibration_stability__pptx.md`.
- **Brier score**: học liệu chỉ nêu tên "Brier" như metric calibration ("Brier • calibration curve") và **[ILLUS]** scorecard 0,142 vs ML 0,151 trong capstone; không viết công thức. Công thức chuẩn (không có trong note): $\mathrm{BS}=\frac1N\sum_i(p_i-y_i)^2$, `p_i` = PD dự báo, `y_i ∈ {0,1}` là default thực tế; càng nhỏ càng tốt. Nguồn: `credit_scorecard_performance_evaluation__pptx.md`; `ai_credit_crisis_final_capstone_risk_ai_2026__pptx.md`.
- **Platt scaling / isotonic regression**: không có trong học liệu.
- **Ngưỡng theo chi phí kinh doanh**: các deck chủ trương chọn threshold theo loss, capital, appetite, chi phí FN/FP chứ không chỉ accuracy; notebook chọn ngưỡng theo KS. Công thức chi phí chuẩn (không có trong note): $C(t) = C_\mathrm{FN} \mathrm{FN}(t) + C_\mathrm{FP} \mathrm{FP}(t)$, chọn `t* = argmin_t C(t)`; `t` = ngưỡng PD, `C_FN`/`C_FP` = chi phí một bỏ sót/ một báo động giả. Nguồn: `module_6_ai_ml_case_studies_practitioner_perspectives__pptx.md`; `ai_and_risk_module_1_premium_deck_with_real_bank_use_cases__pptx.md`; `model_validation__ipynb.md`.

### 3.8 Ổn định, PSI/CSI và backtesting [Chung]

- **PSI**: $\mathrm{PSI}=\sum_k(A_k-E_k)\ln\frac{A_k}{E_k}$, `A_k` = tỷ trọng hiện tại của band `k`, `E_k` = tỷ trọng tham chiếu. Ví dụ **[ILLUS]**: Low $E=40\%\to A=32\%$ cho 0,017; Medium `40%→42%` cho 0,001; High `20%→26%` cho 0,016 → PSI ≈ 0,034. Ngưỡng không phổ quát, theo chính sách ngân hàng. **CSI** cùng công thức áp cho từng biến (ví dụ utilisation 0,19). Nguồn: `model_stability_psi_csi_backtesting_premium__pptx.md`; `credit_risk_9_4_backtesting_9_5_stability_9_6_benchmarking__py.md`.
- **Backtesting xác suất**: so sánh forecast (chốt tại vintage) với thực tế sau performance window. Kiểm định binomial xấp xỉ: $Z=\frac{O-np}{\sqrt{np(1-p)}}$, `O` = số default quan sát, `n` = số khoản, `p` = PD dự báo. Ví dụ **[ILLUS]**: $p = 5\%$, $n = 10.000$, $O = 580$; kỳ vọng 500; $\mathrm{SD} = \sqrt{10.000 \cdot 0{,}05 \cdot 0{,}95} \approx  21{,}8$; $Z=(580-500)/21{,}8\approx3{,}67$ → cao hơn kỳ vọng đáng kể, điều tra chứ chưa vội tái phát triển. Nguồn: `credit_risk_backtesting_premium__pptx.md`.
- **Benchmarking/challenger**: so sánh champion (ví dụ logistic/scorecard) với challenger (RF) trên cùng target, population, period; so sánh discrimination, calibration, stability, operational impact. Script `credit_risk_9_4...` dùng pipeline median imputer + `RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=8, class_weight="balanced")` làm challenger, chốt ngưỡng 0,50; cảnh báo "pseudo-periods" khi giả lập thời gian. Nguồn: `credit_risk_9_4_backtesting_9_5_stability_9_6_benchmarking__py.md`; `model_benchmarking_challenger_models_premium__pptx.md`.

### 3.9 Từ PD đến tổn thất kỳ vọng và quyết định tín dụng [Chung; Retail/Corporate]

- **Expected Loss**: $\mathrm{EL} = \mathrm{PD} \cdot \mathrm{LGD} \cdot \mathrm{EAD}$; `PD` xác suất default, `LGD` tỷ lệ tổn thất khi default, `EAD` dư nợ tại thời điểm default. Ví dụ **[ILLUS]**: $\mathrm{PD} = 3{,}0\%$, $\mathrm{LGD} = 45\%$, `EAD = ₹50 lakh` → `EL = 0,03 × 0,45 × ₹50,00,000 = ₹67.500`. Ví dụ **[ILLUS, Retail]**: 1.000 khoản dịch chuyển khỏi nhóm rủi ro cao, EAD bình quân ₹150.000, giảm 2 pp default, LGD 60% → `1.000 × ₹150.000 × 2% × 60% = ₹1,8 triệu`. Nguồn: `ai_powered_credit_risk_modeling_premium__pptx.md`; `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`.
- **EL theo kịch bản**: EAD ₹1B, LGD 40%; PD 2,5% → `EL = ₹10M`; PD tăng lên 4,0% → `EL = ₹16M` (+₹6M). Nguồn: `module_6_ai_ml_case_studies_practitioner_perspectives__pptx.md`.
- **Dải PD minh hoạ [ILLUS, Retail]**: PD < 5% → approve/standard pricing; 5–15% → approve with normal controls; 15–25% → review/price/limit carefully; > 25% → decline/refer/mitigate. PD chỉ là một đầu vào cùng EAD, LGD, lợi nhuận, tài sản bảo đảm, chính sách và quy định. Nguồn: `logistic_regression_for_credit_risk__pptx.md`.
- **Dải điểm scorecard [ILLUS, Retail]**: 750+ low risk (pricing tốt/hạn mức cao); 650–749 good (duyệt chuẩn); 550–649 watch (review/tighten); < 550 high risk (từ chối/giảm thiểu mạnh). Nguồn: `credit_scorecard_premium_training__pptx.md`.

### 3.10 Semi-supervised và Reinforcement Learning (bổ trợ) [Chung; ILLUS]

- **Semi-supervised**: bối cảnh tín dụng điển hình 20% hồ sơ đã chín (matured, có nhãn) / 80% chưa chín (unlabelled). Vòng lặp: nhãn → mô hình khởi tạo → pseudo-label/consistency → retrain + validate; pseudo-label **không bao giờ** tương đương outcome quan sát được. Ví dụ 1.000 hồ sơ → 200 có nhãn, 800 còn mở. Red flag: confirmation bias, selection bias trong mẫu có nhãn, leakage theo thời gian/khách hàng. Control: out-of-time validation. Nguồn: `semi_supervised_rl_model_estimation_performance_evaluation_credit_risk__pptx.md`.
- **Reinforcement learning**: `state → action → reward → next state`; policy `π(state)` chọn hành động; `reward` có thể là $\mathrm{profit} - \mathrm{loss} - \mathrm{risk} \mathrm{cost}$. Ví dụ **[ILLUS]** collections 2 bước: A SMS (reward ₹20, xác suất recover 40% → kỳ vọng 0,40×₹80 = ₹32, tổng 52); B agent call (₹10 + 0,65×₹80 = ₹62); C hard escalation (₹0 + 0,75×₹80 = ₹60) — hành động tốt nhất theo tổng giá trị không phải hành động có reward tức thời cao nhất. Reward definition, constraints, exploration policy và human override phải được quản trị. Nguồn: `semi_supervised_rl_model_estimation_performance_evaluation_credit_risk__pptx.md`.
- **Reward thiết kế**: $\mathrm{Reward} = \mathrm{recovery} \mathrm{value} - \mathrm{intervention} \mathrm{cost} - \mathrm{risk}/\mathrm{customer}-\mathrm{treatment} \mathrm{penalty}$; reward kém có thể tối ưu sai mục tiêu dù thuật toán đúng. Nguồn: `semi_supervised_rl_model_estimation_performance_evaluation_credit_risk__pptx.md`.

### 3.11 Model risk, validation và benchmark [Chung]

- **Validation là gì**: đánh giá độc lập, dựa trên bằng chứng về conceptual soundness, dữ liệu, triển khai, hiệu năng, giới hạn và mục đích sử dụng; kiểm tra discrimination + calibration + stability + implementation + governance. Nguồn: `credit_risk_model_validation_final_premium_design__pptx.md`; `model_validation_discrimination_calibration_stability__pptx.md`.
- **Red flags thường gặp**: leakage (thông tin sau quyết định/post-default), overfit (train tốt, OOT kém), biến tương quan làm importance không ổn định, drift, imbalance/accuracy ảo, "random split only", single-metric, small bad count, score-direction sai. Nguồn: `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md`; `credit_scorecard_performance_evaluation__pptx.md`; `credit_risk_model_validation_final_premium_design__pptx.md`.
- **Champion–challenger**: so sánh cùng target/population/period; challenger chỉ thay champion nếu vượt trội có ý nghĩa về discrimination, calibration, stability, operational impact và kinh tế, không chỉ vì AUC cao hơn. Nguồn: `model_benchmarking_challenger_models_premium__pptx.md`; `traditional_scorecard_vs_machine_learning_credit_risk__pptx.md`.

## 4. Giải thích mô hình (Explainability)

### 4.1 SHAP: định nghĩa Shapley, phân rã cộng tính [Chung; case SME Corporate]

- **Giá trị Shapley** (công thức chuẩn từ lý thuyết game hợp tác; deck chỉ nêu ý tưởng, không viết công thức):  
  $\phi_j(v)=\sum_{S\subseteq F\setminus\{j\}}\frac{\lvert S\rvert!(\lvert F\rvert-\lvert S\rvert-1)!}{\lvert F\rvert!}[v(S\cup\{j\})-v(S)]$  
  `F` = tập feature, `S` = tập con feature, `v(S)` = giá trị dự đoán (hoặc payoff) khi chỉ dùng `S`, `φ_j` = đóng góp của feature `j`; các `φ_j` cộng lại bằng chênh lệch giữa dự đoán và baseline.
- **Phân rã cộng tính**: $f(x) = \phi _0 + \sum _j \phi _j(x)$, `φ_0` = baseline/expected prediction. Ví dụ **[ILLUS]**: baseline PD 3,10 pp; DTI +1,70 pp; delinquency +2,10 pp; credit score −0,80 pp; stable employment −0,40 pp; other +2,10 pp → $3{,}10 + 1{,}70 + 2{,}10 - 0{,}80 - 0{,}40 + 2{,}10 = 7{,}80\%$. Thứ tự dương/âm thể hiện feature đẩy rủi ro lên/xuống. Nguồn: `explainable_ai_shap_credit_risk_premium__pptx.md`.
- **Local vs global**: local = waterfall/top drivers cho một hồ sơ, phục vụ analyst/underwriter/relationship manager; global = `mean|SHAP|`, dependence plots, so sánh segment, phục vụ model risk/portfolio/governance. Nguồn: `explainable_ai_shap_credit_risk_premium__pptx.md`.
- **TreeSHAP / KernelSHAP**: không được nêu tên trong học liệu; deck chỉ nói "practical implementations use approximations and model-specific explainers". Không có code SHAP nào trong các note.
- **Caveat**: SHAP là attribution của *model*, không phải nhân quả; correlation có thể làm attribution sai lệch; top feature có thể thay đổi sau thay đổi portfolio/chính sách; feature có thể mã hoá gián tiếp thuộc tính nhạy cảm/bảo vệ. Nguồn: `explainable_ai_shap_credit_risk_premium__pptx.md`.
- **Case SME [Corporate; ILLUS]**: doanh nghiệp doanh thu ₹12 Cr, DSCR 1,18x, leverage 3,4x, utilization 81% → SHAP chỉ ra leverage, DSCR dưới chuẩn, utilization cao làm tăng rủi ro; tăng trưởng doanh thu mạnh bù trừ một phần. Nguồn: `explainable_ai_shap_credit_risk_premium__pptx.md`.

### 4.2 PDP và LIME [Chung — không có trong học liệu]

- **Partial dependence (PDP)**: chỉ xuất hiện một lần trong danh sách "SHAP / partial dependence etc." của deck unsupervised/econometric; không có định nghĩa, công thức hay biểu đồ. (Công thức chuẩn, không có trong note: $\mathrm{PD}_j(x)=\frac1n\sum_i f(x,x_{-j}^{(i)})$.)
  - Nguồn: `ai_ml_unsupervised_supervised_econometric_techniques_premium_deck__pptx.md`.
- **LIME**: không có trong học liệu.

## 5. Lỗi toán học và điểm bất nhất

### 5.1 Công thức lõi — không phát hiện sai

Đã đối chiếu lại: WOE/IV (ví dụ 1.000 good/300 bad), $\mathrm{Gini} = 2 \mathrm{AUC}-1$, KS từ bảng tích luỹ, PSI, binomial Z, calibration expected/observed 655 vs 707, scorecard $B = \mathrm{PDO}/\ln2$, ví dụ logistic z = −1,48 → PD 18,5%, EL 0,03×45%×₹50 lakh = ₹67.500, EL 1.000×₹150.000×2%×60% = ₹1,8 triệu, PSI 0,034 — tất cả khớp. Không phát hiện sai công thức lõi; các lỗi số học được liệt kê dưới đây.

### 5.2 Lỗi số học trong deck (trích dẫn nguyên văn)

1. `ai_and_risk_module_1_premium_deck_with_real_bank_use_cases__pptx.md` (slide16):  
   > "Group A / Applicants: 1,000 / Approved: 60 / Approval rate: 60%"  
   > "Group B / Applicants: 1,000 / Approved: 40 / Approval rate: 40%"  
   60/1.000 = **6%** (không phải 60%); 40/1.000 = **4%** (không phải 40%). Nếu tác giả muốn approval rate 60%/40% thì số approved phải là 600/400, hoặc applicants phải là 100.
2. `credit_scorecard_performance_evaluation__pptx.md` (slide11, case study thẻ tín dụng [ILLUS], default rate 6%):  
   > "Top-risk 5% / 18% of bads / 3.0× lift"  
   Theo chính định nghĩa của deck ($\mathrm{Lift}(x)=\mathrm{Gain}(x)/x$, tức $\mathrm{Gain}(x)/x$), 18%/5% = **3,6×**, không phải 3,0×. Các dòng còn lại nhất quán (32%/10% = 3,2×; 55%/20% = 2,75×; 72%/30% = 2,4×) nên đây là lỗi đơn lẻ.
3. `ai_ml_unsupervised_supervised_econometric_techniques_premium_deck__pptx.md` (slide8):  
   > "PD = 2.0% + 0.8×2.0 + 0.4×5= 7.6%  (illustrative)"  
   2,0 + 1,6 + 2,0 = **5,6%**, không phải 7,6%.
4. `module_2_ai_ml_tools_and_data_preparation_premium_deck__pptx.md` (slide6):  
   > "Estimated defaults in missing group = 1,200 × 7.5% = 90.5. ... Total illustrative defaults = 354."  
   1.200 × 7,5% = **90** (không phải 90,5); tổng 354 = 90 + 264, nên "90,5" là lỗi đánh máy và 354 mới khớp.

### 5.3 Bất nhất không phải lỗi số học (có trích dẫn)

- **Dấu hệ số credit score** — `logistic_regression_credit_risk_6_slides__pptx.md` (slide2):  
  > "Credit score / +0.08 / 1.083 / Higher score → lower risk*"  
  Với target default, $\beta  = +0{,}08$ và $\mathrm{OR} = 1{,}083 > 1$ nghĩa là điểm tín dụng cao hơn làm **tăng** log-odds default; nhãn "lower risk" ngược dấu. Deck có miễn trừ: `*Illustrative coefficients for training; signs should be validated against the actual development dataset.` nên đây là bất nhất minh hoạ, không phải lỗi tính toán.
- **VIF thiếu intercept** — `variable_selection_working__ipynb.md`:  
  > `variance_inflation_factor(X_vif.values, i)` (không có cột hằng số)  
  Kết quả `age` VIF 16,53 và `credit_score` VIF 31,35 trong khi ma trận tương quan cùng 404 dòng có `|r|` lớn nhất 0,576. `variance_inflation_factor` không tự thêm intercept; thiếu hằng số khiến R² uncentered bị thổi phồng. Kiểm tra lại trên đúng 404 dòng của CSV với intercept: VIF từ 1,01 (`debt_to_income`) đến 1,67 (`annual_income`), nên cờ `High_VIF_Flag` cho 5 biến trong notebook là hệ quả của lỗi thiếu intercept; cần thêm cột `1` trước khi tính lại VIF.
- **PD từ hệ số minh hoạ** — `semi_supervised_rl_model_estimation_performance_evaluation_credit_risk__pptx.md` (slide7):  
  > "β₀ = −3.20   β₁ = −0.03   β₂ = 1.8   β₃ = 0.55" với $\mathrm{Score} = 650$  
  $z = -3{,}20 - 0{,}03 \cdot 650 + 1{,}8 \cdot 0{,}35 + 0{,}55 \cdot 1 = -21{,}52$ → $\mathrm{PD} \approx  4{,}5 \cdot 10^{-10}$ (về 0). Các hệ số được ghi là illustrative nhưng thang của `Score` không được chuẩn hoá khiến ví dụ mất ý nghĩa thực hành.
- **Ngưỡng KS-optimal thay vì cost-optimal** — `model_validation__ipynb.md` chọn `optimal_threshold = ks_threshold = 0,0200`; các deck lại yêu cầu threshold theo chi phí/loss (xem §3.7). Đây là khác biệt về triết lý, không phải lỗi công thức.
- **IV interpretation trùng nhãn** — `variable_selection__ipynb.md`: $< 0.02 \to  \mathrm{Weak} \mathrm{predictive} \mathrm{power}$ và `0.02–0.10 → Weak`; phân loại trùng từ "Weak" nhưng ngưỡng số vẫn rời nhau, không phải lỗi toán.

## 6. Bản đồ nguồn theo chủ đề

| Chủ đề | Ghi chú nổi bật trong nguồn |
|---|---|
| Chuẩn bị dữ liệu **[SYN-500]** | median imputer fit train; IQR capping dùng biên train; RobustScaler; split 350/150 stratified; 4 cột × 25 missing; 23,2% default — `data_preparation_for_credit_risk_models__ipynb.md` |
| Missingness & leakage **[ILLUS]** | SME 10.000 hồ sơ, 12% thiếu thu nhập, 3,0% vs 7,5% default; cờ missing; precision 8%/recall 80% — `module_2_ai_ml_tools_and_data_preparation_premium_deck__pptx.md` |
| Target/leakage | observation vs performance window, right-censoring, bad rule retail và corporate — `target_variable_good_bad_observation_performance_window__pptx.md` |
| Feature selection **[SYN-500]** | correlation 0,70; VIF; IV trên 404 dòng; IV≥0,02; 9 biến đều đạt — `variable_selection__ipynb.md`, `variable_selection_working__ipynb.md` |
| WOE/IV lý thuyết **[ILLUS]** | bảng good/bad, WOE −0,288/+0,118/+0,223, IV 0,0459 — `woe_binning_credit_risk_premium__pptx.md`, `information_value_iv_credit_risk_premium__pptx.md` |
| Logistic **[SYN-1K]/[ILLUS, Retail]** | odds→log-odds→PD; OR = e^β; ví dụ PD 18,5%; scorecard 600/20:1/PDO 20 — `logistic_regression_for_credit_risk__pptx.md`, `logistic_regression_credit_risk_6_slides__pptx.md`, `credit_scorecard_premium_training__pptx.md`, `logistic_regression__ipynb.md` |
| CART **[SYN-500]** | gini/entropy; depth 4; leaf 20; accuracy 0,7133; AUC 0,5785; CM [[104,11],[32,3]] — `decision_tree_in_python__ipynb.md`, `decision_tree_credit_risk_ppt__pptx.md` |
| RF/XGBoost **[ILLUS, Retail]** | bagging vs boosting; AUC 0,82/0,85; KS 48/52; EL tránh được ₹1,8 triệu — `ensemble_learning_credit_risk_random_forest_xgboost__pptx.md` |
| Validation/calibration **[SYN-10K]/[ILLUS]** | AUC 0,5581; Gini 0,1161; KS 0,1063; decile; expected 655 vs observed 707 — `model_validation__ipynb.md`, `model_validation_discrimination_calibration_stability__pptx.md`, `credit_risk_model_validation_final_premium_design__pptx.md` |
| Stability/backtest **[ILLUS]** | PSI 0,034; CSI; binomial Z 3,67; challenger RF `class_weight="balanced"` — `model_stability_psi_csi_backtesting_premium__pptx.md`, `credit_risk_9_4_backtesting_9_5_stability_9_6_benchmarking__py.md`, `credit_risk_backtesting_premium__pptx.md` |
| XAI **[Chung; Corporate SME]** | SHAP baseline 3,10→7,80%; local/global; caveat nhân quả; case SME — `explainable_ai_shap_credit_risk_premium__pptx.md` |
| Scorecard vs ML **[ILLUS]** | AUC 0,78 vs 0,84; không thay chỉ vì AUC cao — `traditional_scorecard_vs_machine_learning_credit_risk__pptx.md`; capstone AUC 0,74/0,79, Brier 0,142/0,151 — `ai_credit_crisis_final_capstone_risk_ai_2026__pptx.md` |
| Áp dụng & kinh tế **[ILLUS, Retail/Corporate]** | case retail lender: approval 62%→65%, bad rate 4,1%→3,4%, EL tránh 332×₹0,40M = ₹132,8M; EL công thức PD×LGD×EAD — `module_6_ai_ml_case_studies_practitioner_perspectives__pptx.md`, `ai_powered_credit_risk_modeling_premium__pptx.md` |
| Dữ liệu & vòng đời **[Chung]** | 5 nhóm dữ liệu (application, bureau, behavioural, financial, transactional); lifecycle 5 bước; utilisation = balance/limit — `credit_risk_data_complete_overview__pptx.md`, `credit_risk_model_development_lifecycle__pptx.md` |
| Unsupervised/econometric **[ILLUS]** | decision map unsupervised/supervised/econometric; K-means, PCA, silhouette; PD = 2,0% + 0,8×leverage + 0,4×unemployment — `ai_ml_unsupervised_supervised_econometric_techniques_premium_deck__pptx.md` |
| Semi-supervised/RL **[ILLUS]** | state→action→reward; pseudo-label ≠ observed outcome; reward = recovery − cost − penalty — `semi_supervised_rl_model_estimation_performance_evaluation_credit_risk__pptx.md` |

## 7. Khoảng trống học liệu (không có trong các note đã đọc)

- **Không có**: chi-square, ANOVA, Mann-Whitney trong chọn biến; L1/Lasso/ElasticNet; stratified k-fold/cross-validation; SMOTE hoặc oversampling/undersampling; Platt scaling/isotonic regression; LIME; PDP (chỉ nhắc tên); TreeSHAP/KernelSHAP (chỉ nói chung "model-specific explainers").
- **Không có**: LightGBM, CatBoost, hay so sánh ba thư viện boosting.
- **Không có**: công thức MLE/log-likelihood của logistic regression; công thức PR-AUC (chỉ nêu tên); công thức Brier; công thức chi phí threshold; công thức Shapley (chỉ có ý tưởng và ví dụ cộng tính).
- **Không có**: Home Credit hoặc dữ liệu ngân hàng thật; tất cả notebook chạy trên dữ liệu tổng hợp (**[SYN-500]**, **[SYN-1K]**, **[SYN-10K]**); phần lớn bảng trong slide ghi rõ "illustrative".

## 8. Kết luận ngắn

Học liệu dạy một pipeline nhất quán: định nghĩa target theo thời gian → xử lý missing/outlier/scaling chỉ fit trên train → chọn biến bằng correlation/VIF/IV–WoE (ưu tiên business sense) → logistic/CART/RF/XGBoost → đánh giá đồng thời discrimination (AUC/Gini/KS/lift/decile), calibration (expected–observed, slope/intercept), stability (PSI/CSI/backtest) → giải thích bằng SHAP và chốt ngưỡng theo chi phí kinh doanh. Điểm cần nhớ khi dùng lại: mọi con số notebook đến từ **[SYN-500]**, **[SYN-1K]** hoặc **[SYN-10K]**, các bảng trong slide là **[ILLUS]**, và các lỗi số học đáng chú ý nhất nằm ở approval rate (60%/40% thay vì 6%/4%), lift top 5% (3,0× thay vì 3,6×), 90,5 (đúng là 90) và 7,6% (đúng là 5,6%) — chi tiết ở §5.2.
