# Câu hỏi phỏng vấn theo giai đoạn (Interview Questions)

> **Ký hiệu.** $p$ là xác suất xảy ra biến cố. $B_b$ và $G_b$ là số hồ sơ xấu và tốt trong nhóm $b$, với tổng tương ứng $B$ và $G$. Thang điểm dùng hệ số $F$, độ lệch $O$, điểm gốc $S_0$ và tỷ lệ tốt trên xấu ban đầu $o_0$. Thời hạn $T$ tính bằng năm, thời điểm tổn thất $\tau$ tính bằng tháng.

Bộ 43 câu hỏi–trả lời ngắn gọn theo đúng luồng dự án, dùng để luyện phỏng vấn DS/AI Engineer và bảo vệ luận văn. Câu trả lời bám sát code trong repo; các bẫy được đánh dấu rõ và gắn với bản kiểm tra mã nguồn tham khảo (không kèm theo) (26 phát hiện F-01…F-26 trên upstream không có license).

## Giai đoạn 1 — Dữ liệu và kiểm soát chất lượng

**1. Dữ liệu mặc định của dự án là gì? Vì sao phải nói rõ?**
Mặc định là dữ liệu synthetic sinh bởi `src/crip/data/synthetic.py`, mô phỏng schema Home Credit. Không có dữ liệu Kaggle trong repo; mọi báo cáo/API đều gắn cờ `synthetic`/`data_source`. Nếu trình bày số liệu synthetic như kết quả Home Credit thật là sai lệch học thuật.

**2. Kể tên 8 bảng và quan hệ chính.**
`application_train`/`application_test` (1 dòng/hồ sơ), `bureau` (1 khoản tín dụng ngoài), `bureau_balance` (snapshot tháng theo `SK_ID_BUREAU`), `previous_application` (1 đơn vay trước), `POS_CASH_balance` và `credit_card_balance` (snapshot tháng theo `SK_ID_PREV`), `installments_payments` (1 kỳ trả góp). Tất cả nối về khách hàng qua `SK_ID_CURR`; các bảng con nối `previous_application` qua `SK_ID_PREV`.

**3. Sentinel trong Home Credit là gì và xử lý thế nào?**
`365243` ở `DAYS_EMPLOYED` (và một số cột ngày trong `previous_application`) nghĩa là "không áp dụng/vô hạn", không phải số ngày thật. Code đổi `DAYS_EMPLOYED == 365243` thành `NaN` và tạo `DAYS_EMPLOYED_SPECIAL_FLAG = 1`; `CODE_GENDER == "XNA"` cũng đổi thành `NaN`. Audit cảnh báo nếu còn sentinel.

**4. Target được định nghĩa thế nào? Dự án có tự định nghĩa lại không?**
`TARGET` nhị phân trong `application_train`: `1` = bad/default theo định nghĩa bộ dữ liệu Home Credit gốc, `0` = good. Dự án không tự định nghĩa lại performance window hay ngưỡng DPD; `application_test` không có target.

**5. Point-in-time (PIT) được kiểm soát ra sao?**
Khi `CRIP_PIT_STRICT=true` (mặc định), các bảng snapshot tháng (`bureau_balance`, `POS_CASH_balance`, `credit_card_balance`) bị lọc $\mathrm{MONTHS\_BALANCE} \le  0$ trước khi aggregate, tức chỉ dùng tháng tại hoặc trước hồ sơ. `bureau`, `previous_application`, `installments_payments` được xem là lịch sử tại thời điểm nộp.

**6. Vì sao không có out-of-time validation thật? `APP_MONTH` để làm gì?**
Home Credit gốc không có ngày nộp hồ sơ nên không thể chia theo thời gian hay backtest vintage thật. `APP_MONTH` (0..19) chỉ có ở synthetic để minh họa các luồng này và bị loại khỏi `X`; monitoring trên dữ liệu thật báo `available: false`.

**7. Audit dữ liệu kiểm tra những gì?**
Cột bắt buộc theo schema, PK trùng, FK mồ côi, target nhị phân/mất cân bằng, trùng ID train–test, dòng trùng, cột hằng, cột thiếu ≥ 80%, sentinel ngày, $\mathrm{DAYS\_BIRTH} > 0$, thu nhập ≤ 0, giới tính `XNA`, dòng $\mathrm{MONTHS\_BALANCE} > 0$; kết quả ghi `reports/data_audit.*` và `data_card.md`.

## Giai đoạn 2 — Feature engineering, thống kê, chọn biến

**8. Nêu các feature application chính và công thức.**
Tuổi $-\mathrm{DAYS\_BIRTH}/365.25$; thâm niên $-\mathrm{DAYS\_EMPLOYED}/365.25$; `EMPLOYMENT_TO_AGE`; thu nhập/người, tỷ lệ con; các tỷ lệ nợ như `CREDIT_TO_INCOME`, `ANNUITY_TO_INCOME`, `GOODS_TO_INCOME`, `CREDIT_TO_ANNUITY`, `CREDIT_TO_GOODS`, `ANNUITY_TO_CREDIT` (mẫu số 0 → NaN); thống kê `EXT_SOURCE_*` (`EXT_MEAN/MIN/MAX/STD/AVAILABLE_COUNT`) và tích cặp; đếm `FLAG_DOCUMENT_*`; tổng/max enquiry bureau.

**9. Aggregate quan hệ gồm những nhóm nào? Vì sao cột count-like điền 0?**
Sáu nhóm: `bureau_*`, `bb_*`, `prev_*`, `pos_*`, `cc_*`, `inst_*` — ví dụ số khoản, dư nợ, tỷ lệ active, quá hạn, DPD, số tháng trễ, tỷ lệ trả thiếu. Khách không có bản ghi bảng con nhận `0` cho cột đếm (`_count`, `_months`, `_sum`, `has_overdue`) vì "không có lịch sử" khác với thiếu dữ liệu; các tỷ lệ/trung bình để `NaN`.

**10. Binning có những phương pháp nào? Optimal binning hoạt động ra sao?**
Equal-width, equal-frequency, decision-tree, optimal và categorical (gom hiếm vào `RARE`, thiếu vào `MISSING`). Optimal binning tối ưu IV bằng quy hoạch động trên lưới ≤ 64 pre-bin phân vị, `max_bins` mặc định 8, `min_bin_share=0.05`; ràng buộc đơn điệu bằng cách gộp cặp vi phạm kề nhau nhỏ nhất, hướng xác định từ bad rate bin cuối so với bin đầu.

**11. WoE/IV của dự án quy ước dấu thế nào? Xử lý ô 0 và bin lạ?**
Risk-positive: $\mathrm{WoE}_b=\ln\frac{B_b/B}{G_b/G}$, nên WoE dương = rủi ro cao hơn trung bình; $\mathrm{IV}=\sum_b (B_b/B-G_b/G)\,\mathrm{WoE}_b$. Ô đếm 0 được cộng smoothing 0.5; bin chưa gặp khi transform nhận WoE 0.0. Chú ý nhiều tài liệu dùng dấu ngược (upstream F-06).

**12. Vì sao dùng Benjamini–Hochberg thay vì chỉ p < 0.05?**
Sàng lọc hàng trăm feature tạo nhiều kiểm định, dễ false positive. BH-FDR tính q-value `q_(i)=min_{k≥i}(p_(k)·m/k)` và cờ ý nghĩa khi $q < 0.05$, kiểm soát tỷ lệ phát hiện sai thay vì family-wise error quá bảo thủ.

**13. VIF là gì và cần lưu ý gì khi tính?**
VIF đo đa cộng tuyến: $\mathrm{VIF}_j=\frac{1}{1-R_j^2}$ khi hồi quy feature `j` theo các feature còn lại **có intercept**. Code dùng `vif_table` (median impute, thêm cột `_const = 1.0`) rồi `select_by_vif` loại lặp ngưỡng 10. Thiếu intercept làm VIF bị thổi phồng giả tạo.

> **Bẫy 1 — VIF không có intercept (upstream F-04):** audit upstream ghi nhận VIF tính thiếu `add_constant` khiến `age` ≈ 16.53 và `credit_score` ≈ 31.35, trong khi giá trị đúng xấp xỉ 1.0. Ứng viên cần kiểm tra intercept trước khi kết luận đa cộng tuyến; đây là lỗi trong bản kiểm tra mã nguồn tham khảo (không kèm theo).

**14. Vì sao phải fit imputer/scaler/binning chỉ trên train?**
Fit trên toàn bộ dữ liệu rò rỉ thông tin phân phối/giá trị test vào quá trình học (data leakage), làm metric lạc quan. Dự án fit transformer trên train, transform validation/test stateless; calibrator học trên tập con riêng của train, ngưỡng chọn trên validation.

**15. Chọn feature trước hay sau khi split? Có bẫy gì?**
Phải split trước, mọi bước chọn lọc chỉ dùng train (và validation theo thiết kế), test chỉ để đánh giá cuối. Upstream từng chọn biến trên toàn bộ dữ liệu trước khi split.

> **Bẫy 2 — Chọn biến trước khi split (upstream F-01):** audit upstream ghi nhận selection trên toàn bộ dữ liệu trước khi chia train/test, làm rò rỉ thông tin nhãn vào bước chọn biến. Ngoài ra F-02 còn `fillna` trước split. Trong dự án này split nằm ở `data/split.py`, selection/transform chỉ chạy sau split và chỉ trên train/validation.

**16. Có bẫy leakage đặc biệt nào ở aggregate bureau không?**
Có: nếu tạo cờ default từ chính target rồi đưa vào `X` thì mô hình học nhãn. Dự án chỉ tổng hợp hành vi bureau có sẵn (dư nợ, quá hạn, trạng thái tháng...), không sinh cờ từ `TARGET`.

> **Bẫy 3 — Target leakage ở `bureau_data_python_code` (upstream F-03):** upstream tạo `default_flag = where(default_count > 0, 1, 0)` từ target rồi giữ `default_flag`, `default_count`, `bureau_risk_points`, `bureau_risk_band` trong `X` — leakage trực tiếp. Bản clean-room không tạo các cột này; xem chi tiết trong bản kiểm tra mã nguồn tham khảo (không kèm theo).

## Giai đoạn 3 — Model zoo, tuning và chọn champion

**17. Kể tên 9 mô hình trong zoo và vai trò.**
`dummy` (baseline prior), `logreg`, `woe_logreg` (scorecard có thể giải thích), `tree`, `rf`, `gbdt`, `xgboost`, `lightgbm`, `catboost`. Dummy là mốc tối thiểu; woe_logreg cho scorecard/điểm bin; các mô hình cây cho phi tuyến; benchmark so sánh công bằng trên cùng split.

**18. Xử lý mất cân bằng lớp thế nào?**
Mặc định `imbalance=balanced`: `class_weight="balanced"` cho logreg/woe_logreg/tree/gbdt/lightgbm, `balanced_subsample` cho rf, `scale_pos_weight = n_neg/max(n_pos,1)` tính trong từng fold fit cho xgboost, `auto_class_weights="Balanced"` cho CatBoost; `none` tắt các trọng số này. Dự án không dùng SMOTE; đánh giá bằng PR-AUC/KS/decile và calibration thay vì chỉ accuracy.

**19. Vì sao logreg dùng $\mathrm{alpha}=1/C$?**
Scikit-learn ≥ 1.10 thay đổi API regularization của LogisticRegression (tham số `C` bị thay bằng `alpha`); code tính $\mathrm{alpha} = 1/C$ để tương thích và vẫn tune theo thang C. Tuning `woe_logreg` còn tune `max_bins` của binner.

**20. Optuna tune cái gì và trên tập nào?**
TPE sampler seed theo `settings.seed`, mục tiêu maximize mean ROC-AUC qua stratified K-fold **chỉ trong train**; mặc định 12 trials, timeout 240 giây mỗi mô hình (có thể tắt `--no-tune`). Không dùng validation/test trong objective để tránh overfit vào hold-out.

**21. Champion được chọn thế nào? Test set có tham gia không?**
Champion xếp theo `val_roc_auc` giảm dần, tie-break `val_expected_profit`; test chỉ dùng báo cáo cuối. Nhờ vậy test giữ vai trò hold-out tương đối khách quan cho tuyên bố hiệu năng.

**22. Vì sao cần cả mô hình đơn giản và phức tạp?**
Mô hình phức tạp không tự động thắng trên dữ liệu ít tín hiệu/mất cân bằng; dummy phát hiện mô hình vô dụng, logreg/scorecard dễ giải thích và kiểm định, cây/tree ensembles bắt tương tác phi tuyến. Benchmark định lượng đánh đổi hiệu năng–giải thích–chi phí vận hành.

## Giai đoạn 4 — Validation, calibration, stability, kinh doanh

**23. Mô tả split của dự án.**
Hold-out test 20% stratified; từ phần còn lại tách validation 20% stratified → xấp xỉ 64% train / 16% validation / 20% test. CV 5 fold stratified chỉ trong train. Không có OOT thật vì thiếu ngày.

**24. Vì sao không dùng accuracy làm metric chính?**
Với dữ liệu mất cân bằng, dự đoán tất cả là good vẫn có accuracy cao nhưng bỏ sót bad. Cần ROC-AUC/PR-AUC/Gini/KS để đo discrimination, decile/lift để đo xếp hạng, calibration để đo độ tin cậy xác suất, và chi phí/lợi nhuận để đo tác động kinh doanh.

**25. Gini, KS, lift/decile và gains khác nhau thế nào?**
Gini $= 2 \mathrm{AUC} - 1$; KS $=\max_t\lvert\mathrm{TPR}(t)-\mathrm{FPR}(t)\rvert$; decile xếp hạng `p` giảm dần (decile 1 rủi ro nhất), lift = bad rate decile / bad rate tổng, gain = % bad bắt được; gains table đo % bad bắt được khi từ chối top 5/10/20/30/50%.

**26. Brier, log-loss, ECE khác gì nhau?**
Brier đo sai số bình phương trung bình của xác suất; log-loss phạt nặng dự báo tự tin nhưng sai; ECE đo chênh lệch giữa xác suất dự báo trung bình và tỷ lệ bad thực tế theo bin (10 bin phân vị). Brier/log-loss đo tổng thể, ECE chỉ đo hiệu chuẩn theo bin; kèm calibration intercept/slope và CITL.

**27. Vì sao cần tách riêng dữ liệu hiệu chuẩn?**
Fit trên train dễ học lại phân phối train (đặc biệt isotonic dễ overfit); fit trên test là leakage. Dự án dành một phần train để học ánh xạ xác suất. Validation dùng để chọn mô hình và ngưỡng; test chỉ để báo cáo sau cùng. Sigmoid (Platt) mượt, ít tham số; isotonic linh hoạt hơn nhưng dễ overfit khi mẫu nhỏ.

**28. Bootstrap, DeLong, McNemar, Wilson dùng khi nào?**
Bootstrap CI cho AUC/metric không giả định phân phối; paired bootstrap cho chênh lệch AUC hai mô hình cùng mẫu; DeLong là kiểm định AUC chính thức dựa trên ROC; McNemar so sánh hai mô hình tại một ngưỡng phân loại; Wilson cho khoảng tin cậy tỷ lệ (approval rate, bad rate) khi mẫu nhỏ.

**29. Threshold kinh doanh được chọn thế nào?**
Với mỗi threshold, duyệt nếu $p < t$; lợi nhuận kỳ vọng mỗi hồ sơ = $(1-p) \mathrm{margin} \mathrm{EAD} - p \mathrm{LGD} \mathrm{EAD}$ nếu duyệt, ngược lại 0; $\mathrm{margin} = (0.22-0.03) 1 = 0.19$; `optimal_threshold` chọn `t` tối đa lợi nhuận kỳ vọng trên validation. Chi phí bỏ sót bad (`cost_fn=5`) và từ chối good (`cost_fp=1`) là giả định.

**30. PSI/CSI tính thế nào và đọc band ra sao?**
PSI so phân phối expected (train) và actual (test/monitoring) trên bin phân vị của expected, biên ±∞, eps `1e-6`; CSI là PSI cho từng feature. Band tham khảo: $< 0.10$ ổn định, $< 0.25$ cần theo dõi, còn lại shift — quy tắc kinh nghiệm, không phải quy định. Monitoring cũng báo KS drift và backtest theo tháng nếu có `APP_MONTH`.

## Giai đoạn 5 — Scorecard và risk engine

**31. Scorecard scaling hoạt động thế nào?**
$F=\mathrm{PDO}/\ln 2$; $O=S_0-F\ln o_0$; mặc định Base 600, BaseOdds 50, PDO 20. $S=O+F\ln\frac{1-p}{p}$. Với `woe_logreg`, điểm bin $=-F\beta_j\mathrm{WoE}_{jb}$, điểm cơ sở $=O-F\beta_0$; cộng điểm cơ sở và một bin mỗi feature cho đúng score. Grade A–F theo dải PD.

**32. Reason codes của scorecard khác SHAP thế nào?**
Scorecard lấy $\Delta P_{jb}=\max_k P_{jk}-P_{jb}$ (mất bao nhiêu điểm so với bin tốt nhất). Với mô hình khác, API dùng `explain_single` (SHAP dương hàng đầu); dummy không có lý do. Cả hai đều là giải thích mô hình, không phải nhân quả.

**33. ECL 12 tháng và lifetime ECL được tính thế nào?**
12 tháng: $p\,\mathrm{LGD}\,\mathrm{EAD}\,(1+\mathrm{EIR})^{-\tau/12}$ (timing mặc định 6 tháng). Lifetime: hazard tháng $h=1-(1-p_{12})^{1/12}$, xác suất default biên tháng `t` là $(1-h)^{t-1}h$, chiết khấu $(1+\mathrm{EIR})^{-t/12}$ đến `lifetime_years` (mặc định 3), trả về `ecl_lifetime`, `lifetime_pd`, `annual_survival`, `cumulative_discount_pd`.

**34. IFRS 9 staging trong dự án có phải chuẩn IFRS 9 không?**
Không. Đây là mô phỏng minh họa: Stage 3 nếu DPD > 90 hoặc default; Stage 2 nếu PD tăng ≥ 0.05 tuyệt đối hoặc tỷ lệ ≥ 2.0 hoặc DPD > 30; còn lại Stage 1; Stage 1 ghi nhận 12 tháng, Stage 2/3 ghi nhận lifetime. Thiếu forward-looking scenarios, macro overlay, kiểm định SICR và phê duyệt mô hình.

**35. LGD, CCF, EAD và RWA được mô hình hóa ra sao?**
LGD workout $1 - \mathrm{PV}(\mathrm{recoveries})/\mathrm{EAD}$ kẹp [0,1], hoặc giả định theo hợp đồng (Cash 0.65, Revolving 0.75); CCF từ thay đổi hạn mức kẹp [0,1] hoặc 0.40; $\mathrm{EAD} = \mathrm{drawn} + \mathrm{CCF} \mathrm{undrawn}$. RWA gồm SA theo grade (A 0.50, B 0.75, C/D 1.0, E/F 1.5) và IRB retail-other rút gọn với PD floor 0.0003, correlation $R = 0.03k + 0.16(1-k)$, $K = \max(\mathrm{LGD} \Phi (z) - \mathrm{PD} \mathrm{LGD}, 0)$, $\mathrm{RWA} = 12.5 K \mathrm{EAD}$.

**36. Credit policy minh họa gồm những rule gì?**
Hard decline nếu score < 560, PD > 0.10, DTI > 0.50 hoặc LTI > 4.0; REFER nếu score < 600; còn lại APPROVE. Báo cáo danh mục dùng proxy $\mathrm{DTI} = \mathrm{AMT\_ANNUITY}/\mathrm{AMT\_INCOME\_TOTAL}$, $\mathrm{LTI} = \mathrm{AMT\_CREDIT}/\mathrm{AMT\_INCOME\_TOTAL}$. Đây là rule ví dụ, không phải chính sách ngân hàng thật.

**37. Báo cáo rủi ro danh mục và stress test làm gì?**
Trên test split: $\mathrm{EAD} = \max(\mathrm{AMT\_CREDIT},0)$, LGD theo loại hợp đồng, mặc định Stage 1; minh họa Stage 2 = top 20% PD, Stage 3 = top 2% PD. Stress dùng odds multiplier `m ∈ {1.0, 1.25, 1.5, 2.0}` với $p'=\frac{mp}{1-p+mp}$, kèm staging theo kịch bản, LGD +10 điểm phần trăm; báo mean PD, AUC, KS, Brier, bad rate top decile và ECL/RWA. Tất cả là giả định minh họa.

## Giai đoạn 6 — XAI, fairness, governance

**38. SHAP trong dự án dùng explainer nào và đơn vị gì?**
TreeExplainer cho mô hình cây (kể cả CatBoost qua `catboost.Pool` với chỉ số categorical); LinearExplainer cho logreg/woe_logreg với background mẫu tối đa 200 dòng; dummy trả 0. SHAP trên log-odds lớp dương; lấy mẫu mặc định 500 dòng, seed 42. Permutation importance dùng ROC-AUC, PDP lưới 20 phân vị.

**39. Vì sao SHAP/PDP không được gọi là quan hệ nhân quả?**
Chúng giải thích hành vi mô hình đã học, không phải cơ chế thực tế sinh ra default. PDP thay đổi một feature trong khi giữ nguyên các feature khác, bỏ qua tương quan; permutation importance có thể đánh lừa khi feature tương quan; SHAP bị ảnh hưởng bởi tương quan và mô hình. Cần thận trọng khi diễn giải cho khách hàng hoặc regulator.

**40. Fairness được đánh giá thế nào và giới hạn ra sao?**
Theo `CODE_GENDER` và `AGE_BAND` (<30, 30-39, 40-49, 50+, MISSING) trên test split; approval = $p < \mathrm{threshold}$; disparate impact = approval rate nhóm / approval rate nhóm cao nhất, cờ khi < 0.8 (four-fifths rule of thumb). Đây chỉ là chẩn đoán sàng lọc 2 thuộc tính, không chứng minh công bằng, không kiểm định ý nghĩa thống kê, bỏ qua proxy discrimination và các nhóm khác.

**41. Registry, model card, data card và audit log dùng để làm gì?**
Registry lưu version bundle, role champion/challenger, metrics, hyperparameters, data fingerprint, synthetic, seed và audit log JSONL. Model card tóm tắt mục đích, tham số, metric test, calibration, fairness, giới hạn; data card tóm tắt nguồn, fingerprint, audit, target, PIT. `promote` so AUC challenger với champion và ghi `promote_champion`/`promotion_rejected`; `set_champion` hạ champion cũ.

## Giai đoạn 7 — MLOps, serving, kiểm thử

**42. CLI, API và dashboard nối với nhau thế nào? Có giới hạn gì khi score qua API?**
CLI (`python -m crip`) chạy pipeline và ghi báo cáo/registry; FastAPI đọc registry và báo cáo để phục vụ `/health`, `/model/info`, `/score`, `/score/batch`, `/ecl`, `/policy`, `/governance/models`, `/benchmark/summary`, `/monitoring/summary`, `/dashboard/summary`; dashboard build ra `dashboard/dist` được serve tại `/app`. Thiếu champion trả 503, thiếu báo cáo trả 404. **Giới hạn:** `ScoringService` chỉ dựng feature từ application, không có aggregate quan hệ → cột aggregate thành NaN khi score online/batch, dù bundle train với đủ feature.

**43. Chiến lược kiểm thử và tái lập của dự án gồm gì?**
61 hàm pytest trong `tests/` (data/audit, sentinel/PIT, binning/WoE tính tay, thống kê, evaluation/risk, leakage, smoke 9 mô hình, API/service), fixture synthetic nhỏ 900/200 dòng, seed cố định. CI chạy pytest và smoke pipeline synthetic nhỏ + build dashboard; Dockerfile đa tầng Node + Python 3.12 chạy non-root. Seed 42, cache theo `{rows}_{test_rows}_{seed}`, fingerprint `sha256[:16]`, `.env.example` ghi đủ biến `CRIP_*`; MLflow là tùy chọn, không bắt buộc.
