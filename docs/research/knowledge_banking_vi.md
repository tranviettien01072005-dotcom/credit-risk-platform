# Kiến thức Ngân hàng / Rủi ro Tín dụng — Bản tổng hợp học tập (từ kho ghi chú đào tạo)

> **Quy ước WoE.** Học liệu dùng $\ln[(G_b/G)/(B_b/B)]$, còn CRIP dùng $\ln[(B_b/B)/(G_b/G)]$. Đổi dấu cả WoE và hiệu tỷ trọng khi tính IV sẽ giữ nguyên IV. Xem [kiến trúc CRIP](../ARCHITECTURE.md).

> Nguồn: kho `research/notes/` (trích xuất từ PPTX/ DOCX / IPYNB của các deck đào tạo credit-risk). Mỗi công thức/khái niệm ghi rõ **file nguồn** trong ngoặc.
> Nguyên tắc biên soạn: chỉ ghi lại điều các deck **thực sự trình bày**; chỗ mơ hồ, mâu thuẫn hoặc không có công thức thì ghi rõ là **[THIẾU]**, **[MƠ HỒ]**, **[MÂU THUẪN]** — không tự bịa thay deck.
> Bối cảnh ưu tiên: dữ liệu bán lẻ (retail) kiểu Home Credit. Nội dung gắn với doanh nghiệp được đánh dấu **[CORPORATE-ONLY]**.
> Tất cả ví dụ số trong các deck là **số minh họa tổng hợp (illustrative/ synthetic)**, không phải dữ liệu ngân hàng thật; đơn vị tiền tệ trộn lẫn (₹ lakh/₹cr/₹m/USD triệu) giữ nguyên như deck.

---

## 0. Bức tranh tổng thể

- Chuỗi lõi mà các deck lặp lại: **Default → PD → LGD → EAD → EL/ECL → vốn (RWA) → pricing / limit / provisioning** (`expected_loss_pd_lgd_ead_el__pptx.md`, `probability_of_default_pd_corporate_training__pptx.md`).
- Vòng đời mô hình: **Define → Data → Develop → Validate → Implement → Monitor** (`credit_risk_model_development_lifecycle__pptx.md`, `model_risk_and_governance_premium_corporate__pptx.md`, `model_implementation_credit_risk__pptx.md`).
- Luận điểm lặp xuyên suốt: mô hình tốt không chỉ là AUC cao; phải **phân biệt đúng (discrimination) + hiệu chuẩn đúng (calibration) + ổn định (stability) + được quản trị bằng bằng chứng (governance)** (`model_validation_discrimination_calibration_stability__pptx.md`, `credit_risk_model_validation_final_premium_design__pptx.md`).
- Cảnh báo chung: model output là **đầu vào cho phán quyết**, không thay thế phán quyết (`credit_risk_model_development_lifecycle__pptx.md`, `model_risk_and_governance_premium_corporate__pptx.md`).

---

## 1. Default, DPD, IFRS 9 default, mục tiêu (target) và PD

### 1.1 Default là gì
- Deck phân biệt các lớp định nghĩa (`default_dpd_delinquency_npa_credit_training__pptx.md`):
  1. **Contractual default / delinquency**: không trả nghĩa vụ đến hạn theo hợp đồng.
  2. **Credit-risk default**: lender kết luận borrower **unlikely to pay in full** (không có khả năng trả đầy đủ), hoặc một trigger default đã định nghĩa xảy ra.
- **DPD (Days Past Due)** = ngày hiện tại − ngày đến hạn (`default_dpd_delinquency_npa_credit_training__pptx.md`). Deck nêu DPD **chỉ reset khi nợ quá hạn được tất toán/khắc phục hoàn toàn** (fully cured), không phải trả được một phần.
- Chuẩn mực tham chiếu trong deck: **RBI 90-day NPA** cho khoản vay kỳ hạn ở Ấn Độ (DPD 90+ → NPA) — **[CORPORATE-ONLY / thị trường Ấn Độ]**, không phải chuẩn IFRS 9 toàn cầu (`default_dpd_delinquency_npa_credit_training__pptx.md`).
- **IFRS 9 / ECL**: các deck dùng **DPD / default event** và **SICR 30 DPD** làm ngưỡng staging; deck `sicr_ifrs9_staging_premium_training__pptx.md` chỉ nêu **30 DPD là rebuttable presumption (backstop)** cho SICR. **[THIẾU]** không có deck nào trong kho nêu rõ ngưỡng 90 DPD rebuttable presumption cho default IFRS 9 (chỉ có 90-day NPA của RBI).

### 1.2 Target: Good/Bad, observation point, performance window
- Khái niệm (`target_variable_good_bad_observation_performance_window__pptx.md`):
  - **Observation point (điểm quan sát)**: thời điểm chốt đặc trưng (feature cut-off) của borrower/khoản vay.
  - **Performance window (cửa sổ quan sát kết quả)**: khoảng thời gian sau observation point để ghi nhận default hay không.
  - **Label**: $\mathrm{Bad} = 1$ nếu default xảy ra trong performance window, $\mathrm{Good} = 0$ nếu không (và không thuộc nhóm loại trừ).
- Rủi ro **leakage**: dùng thông tin chỉ biết sau observation point (hành vi trả nợ tương lai, bureau cập nhật sau cut-off) → AUC đẹp giả tạo, đổ vỡ khi production (`credit_risk_model_validation_final_premium_design__pptx.md`, `credit_risk_model_development_lifecycle__pptx.md`).
- **[MƠ HỒ]** độ dài performance window cụ thể (12/24 tháng) không được các deck thống nhất đặt ra; `pd_workflow__ipynb.md` dùng dữ liệu tổng hợp có nhãn default và tự chọn cut-off minh họa.

### 1.3 PD — Probability of Default
- **PD = P(Default | X)** — xác suất borrower default trong một khoảng thời gian xác định, với thông tin X (`credit_risk_model_development_lifecycle__pptx.md`, `probability_of_default_pd_corporate_training__pptx.md`).
- **PD ≠ Score** (`credit_scorecard_premium_training__pptx.md`, `probability_of_default_pd_corporate_training__pptx.md`):
  - Score là **thang xếp hạng** (ordinal, điểm càng cao càng tốt) — chỉ cần đúng **thứ tự**.
  - PD là **xác suất** — cần **hiệu chuẩn (calibration)** để dùng cho EL/ECL/pricing; score chưa qua calibration không được đọc trực tiếp là % xác suất default.
  - Deck ghi nhận score → odds → PD qua logistic (scorecard thường gắn với `logit(PD)`): mối liên hệ $\mathrm{Score} = A + B \ln(\mathrm{Odds})$ với $\mathrm{Odds} = \mathrm{Good}/\mathrm{Bad} = (1-\mathrm{PD})/\mathrm{PD}$ theo quy ước của deck scorecard (`credit_scorecard_premium_training__pptx.md`).
- Ví dụ PD minh họa (`pd_workflow__ipynb.md`): logistic regression tổng hợp, AUC ≈ 0,894 trên mẫu kiểm định, cắt ngưỡng PD thành nhóm <5% Low, <15% Medium, <30% High, còn lại Very High — **các cut-off này là minh họa**, không phải chuẩn ngành.
- **PD vs LGD vs EAD** (`expected_loss_pd_lgd_ead_el__pptx.md`): PD trả lời "có xảy ra default không", LGD "mất bao nhiêu trên exposure khi default", EAD "exposure lúc default là bao nhiêu".
- **[THIẾU / cần biết]** Không có deck nào trong kho trình bày tường minh **TTC (through-the-cycle) vs PIT (point-in-time)** như hai triết lý xếp hạng; grep `TTC|through-the-cycle|PIT|hybrid` không cho định nghĩa nào trong các deck credit-risk đã đọc (`credit_risk_data_complete_overview__pptx.md` chỉ nhắc "point-in-time" như yêu cầu dữ liệu; `basel_ii_premium_corporate_training_1__pptx.md`/`irb_approach_premium_credit_risk__pptx.md` nói về PD "downturn" nhưng không định nghĩa PIT/TTC). **[CORPORATE-ONLY]** khung IRB/Basel gắn với khái niệm TTC; dữ liệu bán lẻ Home Credit mang tính PIT hành vi — nên ghi rõ khi viết tài liệu nội bộ.

---

## 2. LGD, Recovery Rate và workout period

### 2.1 Công thức gốc
- **LGD = Economic Loss / EAD** (`lgd_corporate_credit_risk__pptx.md`); biến thể phổ biến được deck dùng: **LGD = 1 − Recovery Rate (RR)** (`lgd_corporate_credit_risk__pptx.md`, `lgd_code__docx.md`, `ecl_python_code__ipynb.md`).
  - `LGD`: tỷ lệ tổn thất trên exposure nếu default.
  - `Recovery Rate`: tỷ lệ thu hồi được trên exposure.
  - $\mathrm{Loss} = \mathrm{EAD} - \mathrm{PV}(\mathrm{recoveries}) + \mathrm{costs}$ (`lgd_corporate_credit_risk__pptx.md`).
- **Portfolio LGD (EAD-weighted)**: $\mathrm{LGD\_portfolio} = 1 - \sum _i \mathrm{PV}(\mathrm{recovery}_i) / \sum _i \mathrm{EAD}_i$ — trọng số theo EAD, không phải trung bình cộng đơn giản giữa các khoản (`lgd_code__docx.md`).
  - `lgd_code__docx.md` chia bucket minh họa: <30% Low, 30–60% Medium, >60% High.

### 2.2 Ví dụ minh họa của deck
- `lgd_corporate_credit_risk__pptx.md`: EAD 100, collateral 80, haircut 15% → giá trị hiệu dụng 68; trừ chi phí 5 → 63; **LGD = 37%**.
  - Độ nhạy haircut: 10% → LGD 28%; haircut 50% → LGD 60%.
  - Trường hợp stressed: EAD 120, collateral 90 × 70% = 63, trừ chi phí 7 → 56 → **LGD ≈ 53,3%**.
- `lgd_corporate_credit_risk__pptx.md` **[CORPORATE-ONLY]** dùng collateral, haircut, chi phí xử lý tài sản bảo đảm đặc thù khoản vay doanh nghiệp có TSBĐ.

### 2.3 Workout period & chiết khấu dòng tiền thu hồi
- Công thức trong deck (`recovery_cash_flows_workout_period_discounting__pptx.md`):
  - $\mathrm{PV} = \sum _t (\mathrm{Recovery}_t - \mathrm{Cost}_t) / (1 + r)^t$
  - $\mathrm{LGD} = (\mathrm{EAD} - \mathrm{PV}(\mathrm{net} \mathrm{recoveries})) / \mathrm{EAD}$
  - `t` = thời gian tính từ ngày default (không phải ngày báo cáo); `r` = lãi suất chiết khấu.
- Bài học chính của deck: **cùng một dòng tiền danh nghĩa, thời điểm càng xa càng mất giá trị**:
  - ₹6m thu hồi sau 0,5 năm được PV ₹5,72m; nếu sau 3 năm chỉ còn PV ₹4,51m (minh họa).
  - LGD kinh tế ≈ 52,4% so với LGD danh nghĩa 45,0% trên cùng ví dụ → **bỏ qua chiết khấu sẽ đánh giá thấp LGD**.
- Workout period = thời gian từ default đến khi thu hồi/ kết thúc xử lý (`recovery_cash_flows_workout_period_discounting__pptx.md`).
- Red flags deck nêu: chiết khấu sai mốc (về ngày báo cáo thay vì ngày default); **survivorship bias** do chỉ nhìn các hồ sơ đã đóng (closed cases) và bỏ hồ sơ còn đang xử lý (open cases) (`recovery_cash_flows_workout_period_discounting__pptx.md`).
- **[THIẾU]** Không có deck nào cho **công thức downturn LGD**; `basel_ii_premium_corporate_training_1__pptx.md` và `irb_approach_premium_credit_risk__pptx.md` chỉ nhắc "downturn LGD / downturn effects ignored" như một red flag của IRB. **[CORPORATE-ONLY / Basel IRB]**
- **[MƠ HỒ]** Các deck corporate không thống nhất `r` dùng để chiết khấu (lãi suất hiệu lực/ EIR hay lãi suất chiết khấu nội bộ); `forward_looking_ecl_premium_training__pptx.md` nhắc chiết khấu ECL theo **EIR** (xem mục 4).

---

## 3. EAD và CCF

- **EAD (Exposure at Default)** = exposure ước tính khi borrower default (`ead_exposure_at_default_corporate_training__pptx.md`).
- Công thức deck dùng cho hạn mức/ khoản vay có phần chưa giải ngân (`ead_exposure_at_default_corporate_training__pptx.md`):
  - **$\mathrm{EAD} = \mathrm{Drawn} + \mathrm{Undrawn} \cdot \mathrm{CCF}$**
  - `Drawn`: số dư đã giải ngân; `Undrawn`: phần hạn mức chưa dùng; `CCF` (Credit Conversion Factor): tỷ lệ phần chưa dùng được kỳ vọng chuyển thành dư nợ khi default.
  - `ead_python__ipynb.md` thêm các chỉ tiêu: $\mathrm{Utilization} = \mathrm{Drawn} / \mathrm{Limit}$; $\mathrm{Utilization\_EAD} = \mathrm{EAD} / \mathrm{Limit}$; $\mathrm{Uplift} = \mathrm{EAD} - \mathrm{Drawn}$; tổng EAD danh mục = tổng từng khoản.
- Ví dụ (`ead_exposure_at_default_corporate_training__pptx.md`):
  - Working capital limit 100, drawn 55, undrawn 45, CCF 60% → **EAD = 55 + 0,60×45 = 82**.
  - SME: limit 100, drawn 62, undrawn 38, CCF 68% → **EAD = 62 + 0,68×38 ≈ 87,84 ≈ 88**.
  - Tác động EL: EL = $\mathrm{PD} \mathrm{LGD} \mathrm{EAD}$; 4% × 45% × 88 = 1,584m so với 1,116m nếu chỉ dùng drawn balance → bỏ qua CCF sẽ **đánh giá thấp EL**.
- **[CORPORATE-ONLY]** Khái niệm hạn mức tuần hoàn (working capital facility), undrawn commitment, CCF là trọng tâm của khoản vay doanh nghiệp (`ead_exposure_at_default_corporate_training__pptx.md`, `retail_vs_corporate_lending_corporate_training__pptx.md`, `credit_risk_mitigation_premium_corporate__pptx.md`). Với **bán lẻ Home Credit** (khoản vay trả góp/ tiêu dùng giải ngân trọn gói): phần undrawn thường bằng 0 → **EAD ≈ Drawn**; EAD chủ yếu là dư nợ còn lại + lãi/phí dồn tích, không dùng công thức CCF. **[THIẾU]** không có deck nào nêu cách ước lượng CCF ngoài ví dụ minh họa.

---

## 4. Expected Loss (EL), IFRS 9 ECL, staging, SICR và yếu tố tương lai

### 4.1 EL — công thức nền
- **$\mathrm{EL} = \mathrm{PD} \cdot \mathrm{LGD} \cdot \mathrm{EAD}$** (`expected_loss_pd_lgd_ead_el__pptx.md`, `ecl_python_code__ipynb.md`).
  - $\mathrm{EL\_rate} = \mathrm{PD} \cdot \mathrm{LGD}$ (tỷ lệ tổn thất kỳ vọng trên EAD); ví dụ 2% × 40% × ₹50,00,000 = ₹40.000 (`expected_loss_pd_lgd_ead_el__pptx.md`).
  - $\mathrm{Recovery} = \mathrm{EAD} \cdot (1 - \mathrm{LGD})$ (`ecl_python_code__ipynb.md`); $\mathrm{RR} = 1 - \mathrm{LGD}$.
- Red flag deck nêu: **trộn lẫn horizon** (ví dụ lấy PD 12 tháng nhân vào công thức lifetime) → sai bản chất (`expected_loss_pd_lgd_ead_el__pptx.md`).

### 4.2 IFRS 9 — vì sao có ECL
- IAS 39 dùng **incurred loss** (chỉ ghi nhận khi đã có bằng chứng tổn thất) → trễ, tạo "vụ nổ" dự phòng khi khủng hoảng (`ifrs_9_why_introduced_expected_loss_evolution__pptx.md`).
- IFRS 9 chuyển sang **expected loss** ghi nhận sớm hơn theo 3 tầng (`ifrs_9_why_introduced_expected_loss_evolution__pptx.md`, `sicr_ifrs9_staging_premium_training__pptx.md`):
  - **Stage 1**: chưa có SICR → **12-month ECL**.
  - **Stage 2**: có SICR (tăng rủi ro tín dụng đáng kể so với thời điểm ghi nhận ban đầu) → **lifetime ECL**.
  - **Stage 3**: tài sản đã **credit-impaired** → lifetime ECL; deck ghi nhận lãi tính trên **net carrying amount** (sau trừ dự phòng) (`sicr_ifrs9_staging_premium_training__pptx.md`).

### 4.3 12-month vs lifetime ECL
- 12-month ECL: $\mathrm{ECL}_12M \approx  \mathrm{PD}_12m \cdot \mathrm{LGD} \cdot \mathrm{EAD} (  \mathrm{discount} \mathrm{factor})$ — tổn thất dự kiến của các default xảy ra trong 12 tháng tới, **không phải tổn thất phát sinh trong 12 tháng thu hồi** (`12_month_vs_lifetime_ecl_premium_training__pptx.md`).
- Lifetime ECL: **$\mathrm{ECL\_life} = \sum _t [\mathrm{PD\_marginal}(t) \cdot \mathrm{LGD}_t \cdot \mathrm{EAD}_t \cdot \mathrm{DF}_t]$** (`12_month_vs_lifetime_ecl_premium_training__pptx.md`).
  - `PD_marginal(t)`: xác suất default tại kỳ t (marginal, không phải cumulative); `DF_t`: hệ số chiết khấu; `LGD_t`, `EAD_t`: theo kỳ.
  - Ví dụ 12M: 2% × 40% × ₹10m × 0,98 = ₹78,4k; bảng lifetime Y1–Y4 cộng lại ≈ ₹358,9k (`12_month_vs_lifetime_ecl_premium_training__pptx.md`).
- **[MƠ HỒ]** deck không nêu công thức đầy đủ cho việc chuyển PD cumulative → marginal, chỉ minh họa bằng bảng số.

### 4.4 SICR và ngưỡng 30 DPD
- **SICR** = Significant Increase in Credit Risk: so sánh PD/ rủi ro hiện tại với **PD tại thời điểm ghi nhận ban đầu (origination)** (`sicr_ifrs9_staging_premium_training__pptx.md`).
- Tiêu chí deck nêu:
  - **Tương đối**: PD tăng theo bội số so với origination — ví dụ 4% → 10% = 2,5× so với ngưỡng minh họa 2,0× (`sicr_ifrs9_staging_premium_training__pptx.md`).
  - **Tuyệt đối**: tăng theo điểm phần trăm — ví dụ 2% → 6% (+4pp).
  - **Grade migration**: dịch chuyển 2 bậc xếp hạng.
  - **Chỉ tiêu định tính**: watchlist, forbearance/ restructuring, thay đổi hành vi thanh toán, thông tin bên ngoài.
  - **Backstop 30 DPD**: "30 DPD is a rebuttable presumption / backstop, not a substitute for SICR assessment" — tức quá 30 DPD bị coi là đã SICR (trừ khi có bằng chứng bác bỏ), nhưng không thay thế đánh giá định tính/kỳ vọng (`sicr_ifrs9_staging_premium_training__pptx.md`).
- Ví dụ số staging: Stage 1 ECL 0,16m; Stage 2 ECL 0,40m (minh họa) (`sicr_ifrs9_staging_premium_training__pptx.md`).

### 4.5 Yếu tố tương lai (forward-looking) và kịch bản
- Biến vĩ mô deck nêu: GDP, thất nghiệp, lãi suất, lạm phát, giá tài sản đặc biệt là giá bất động sản, tỷ giá (`forward_looking_ecl_premium_training__pptx.md`).
- **$\mathrm{ECL} = \sum _s P(\mathrm{scenario}_s) \cdot \mathrm{ECL}(\mathrm{scenario}_s)$**, với **$\mathrm{PV} = \mathrm{CF} / (1 + \mathrm{EIR})^t$** (`forward_looking_ecl_premium_training__pptx.md`).
- Ví dụ `forward_looking_ecl_premium_training__pptx.md`:
  - Xác suất kịch bản minh họa: Upside 20% / Base 55% / Downside 25%.
  - Base example: ECL ₹80k/₹110k/₹170k → bình quân gia quyền ₹119.000 (chưa chiết khấu).
  - Ví dụ khoản vay EAD 10m: Upside PD 1,5% × LGD 30% → 45k; Base 2,5% × 40% → 100k; Downside 5% × 55% → 275k; chiết khấu /1,10 → 40.909 / 90.909 / 250.000; bình quân gia quyền ≈ **₹120.682**, tức ECL/EAD ≈ 1,21%.
- Red flags deck nêu: overfitting biến vĩ mô, scenario anchoring (neo vào một kịch bản), **double-counting macro** khi vừa đưa macro vào PD vừa cộng overlay riêng (`forward_looking_ecl_premium_training__pptx.md`).
- **[MƠ HỒ]** Các deck không thống nhất số kịch bản hay xác suất kịch bản chuẩn; con số 20/55/25 chỉ là minh họa. `[MÂU THUẪN nhẹ]` ví dụ 1 ghi ₹119.000 còn ví dụ 2 ghi ₹120.682 — deck giải thích khác biệt do ví dụ đầu chưa chiết khấu, không phải lỗi số liệu, nhưng người đọc dễ nhầm (đã ghi rõ trong `forward_looking_ecl_premium_training__pptx.md`).

---

## 5. Basel, RWA và vốn

### 5.1 Basel I / II / III — khung chung
- **Basel I** (`basel_i_capital_adequacy_premium_presentation__pptx.md`): **$\mathrm{CAR} = \mathrm{Capital} / \mathrm{RWA} \ge  8\%$**; RWA = Exposure × Risk Weight; 5 bucket RW minh họa 0% / 20% / 50% / 100% (khoản nhà ở 50%, corporate 100%). Ví dụ: RWA tổng 680 → vốn tối thiểu 54,4; vốn thực 65 → CAR = 65/680 = 9,56%.
- **Basel II** (`basel_ii_premium_corporate_training_1__pptx.md`): 3 trụ cột (minimum capital, supervisory review, market discipline); hai phương pháp chính: **SA (Standardised Approach)** và **IRB (Internal Ratings-Based)** — IRB chia **F-IRB** (Foundation: PD nội bộ, LGD/EAD theo supervisory) và **A-IRB** (Advanced: tự ước lượng cả PD, LGD, EAD/CCF). Deck nhấn mạnh: **vốn IRB (regulatory capital) không đồng nhất với EL kế toán**; EL = PD×LGD×EAD vẫn là khái niệm kinh tế riêng.
- **Basel III** (`basel_iii_capital_buffers_cet1_tier1_tier2_leverage__pptx.md`):
  - Min **CET1 4,5%**, **Tier 1 6,0%**, **Total capital 8,0%** (trên RWA).
  - **CCB** (Capital Conservation Buffer) **2,5%**; **CCyB** (Countercyclical Buffer) 0–2,5%; thêm buffer cho G-SIBs/ D-SIBs.
  - **$\mathrm{Leverage} \mathrm{Ratio} = \mathrm{Tier} 1 \mathrm{Capital} / \mathrm{Leverage} \mathrm{Exposure} \ge  3{,}0\%$**.
  - Ví dụ số: CET1 8.000, AT1 1.000, T2 1.500, RWA 75.000, leverage exposure 250.000 → CET1 10,67%, Tier1 12,00%, Total 14,00%, leverage 3,60%; cú sốc lỗ 1.500 làm CET1 còn 6.500 → 8,67%.

### 5.2 RWA — công thức các deck
- **SA**: $\mathrm{RWA} = \mathrm{EAD} \cdot \mathrm{Regulatory} \mathrm{RW}$ (`basel_standardized_approach_premium_corporate__pptx.md`, `7_6_rwa_and_capital_premium_corporate_training__pptx.md`).
  - $\mathrm{RWA} \mathrm{density} = \mathrm{RWA} / \mathrm{Exposure}$ (ví dụ minh họa 53,8%).
  - Deck nhấn mạnh: **RW không phải PD** — RW là trọng số rủi ro do quy định gán theo nhóm exposure (sovereign, bank, corporate, retail, bất động sản...), không phải xác suất default.
  - Ví dụ RWA tổng minh họa 88,8m (`basel_standardized_approach_premium_corporate__pptx.md`); ví dụ khác RWA 550m, kịch bản risk migration → CAR 9,18% (`7_6_rwa_and_capital_premium_corporate_training__pptx.md`).
- **IRB** (`irb_approach_premium_credit_risk__pptx.md`, `basel_ii_premium_corporate_training_1__pptx.md`):
  - **$\mathrm{RWA} = K \cdot 12{,}5 \cdot \mathrm{EAD}$** (vì 12,5 = 1/8%); tương đương $\mathrm{RWA} = K \cdot \mathrm{EAD} / 0{,}08$.
  - $K = f(\mathrm{PD}, \mathrm{LGD}, \mathrm{correlation}, \mathrm{maturity})$ — vốn yêu cầu trên một đơn vị EAD; deck chỉ trình bày dạng hàm khái niệm, **không viết công thức đóng** (không có công thức Basel IRB đầy đủ trong kho).
  - Ví dụ minh họa: K = 8,0% × EAD 100cr → vốn 8cr → RWA 100cr; EL = 2%×45%×100cr = 0,90cr (`irb_approach_premium_credit_risk__pptx.md`).
- **[MÂU THUẪN / KHÁC PHIÊN BẢN]** Các deck dùng RW minh họa khác nhau: `basel_i` dùng 50% nhà ở/ 100% corporate; `basel_standardized_approach_premium_corporate__pptx.md` nêu 35% cho residential mortgage đủ điều kiện và 75% cho qualifying retail. Đây là khác biệt giữa các phiên bản Basel / ví dụ minh họa, **không phải chuẩn duy nhất**; không lấy số nào làm chuẩn chung khi chưa đối chiếu quy định hiện hành.
- **[THIẾU]** Không có deck nào viết công thức đầy đủ của hàm K IRB, correlation, maturity adjustment; chỉ có dạng $K = f(...)$.
- **[CORPORATE-ONLY / thị trường Ấn Độ]** `7_6_rwa_and_capital_premium_corporate_training__pptx.md` gắn khung RWA/CAR với RBI; nội dung này không áp dụng trực tiếp cho Home Credit (Việt Nam/ quốc tế tuỳ entity), dù công thức RWA = EAD×RW vẫn đúng về đại số.

---

## 6. Scorecard, WOE, Information Value (IV), thang điểm

### 6.1 Scorecard scaling — công thức deck
- Từ `credit_scorecard_premium_training__pptx.md`:
  - **$\mathrm{Score} = A + B \cdot \ln(\mathrm{Odds})$**, trong đó deck định nghĩa **$\mathrm{Odds} = \mathrm{Good} / \mathrm{Bad}$** (xác suất tốt / xác suất xấu) — chú ý quy ước ngược với một số tài liệu khác hay dùng $\mathrm{Bad}/\mathrm{Good}$.
  - **$B = \mathrm{PDO} / \ln(2)$** (PDO = Points to Double the Odds).
  - **$A = \mathrm{Base} - B \cdot \ln(\mathrm{BaseOdds})$**.
  - Dạng tương đương: $\mathrm{Score} = \mathrm{Base} + B \cdot \ln(\mathrm{Odds} / \mathrm{BaseOdds})$.
- Ví dụ (`credit_scorecard_premium_training__pptx.md`): BaseScore 600, BaseOdds 20:1, PDO 20 → B = 20/ln2 ≈ 28,85; A = 600 − 28,85×ln20 ≈ 513,56.
  - Bảng: odds 5:1 → 560; 10:1 → 580; 20:1 → 600; 40:1 → 620; 80:1 → 640.
  - Điểm cộng dồn minh họa: base 450 + 55 + 70 + 25 = 600.
  - Dải quyết định minh họa: **≥750 Low; 650–749 Good; 550–649 Watch; <550 High** (`credit_scorecard_premium_training__pptx.md`).
- **$\mathrm{PD} = 1 / (1 + \exp(-\mathrm{logit}))$** là mối nối tiêu chuẩn để chuyển score/ odds sang PD, nhưng **[THIẾU]** deck scorecard không viết trực tiếp công thức sigmoid; `pd_workflow__ipynb.md` dùng logistic regression.

### 6.2 WOE và IV — quy ước dấu của deck
- Từ `woe_binning_credit_risk_premium__pptx.md`:
  - **$\mathrm{WOE\_bin} = \ln(\%\mathrm{Good\_bin} / \%\mathrm{Bad\_bin})$** — **dấu dương = nhóm an toàn hơn** (nhiều Good hơn Bad), dấu âm = nhóm rủi ro hơn. Đây là quy ước của deck; một số tài liệu khác dùng $\ln(\%\mathrm{Bad}/\%\mathrm{Good})$ (dấu ngược lại) → phải kiểm tra hệ số hồi quy tương ứng để không lật dấu.
  - Ví dụ (1000 good / 300 bad): bin <40k có 30% good & 40% bad → WOE = ln(0,30/0,40) ≈ −0,288; bin 40–70k (45%/40%) → +0,118; bin >70k (25%/20%) → +0,223.
  - Bin có %Good hoặc %Bad = 0 → WOE = ±∞ → phải **smoothing/ gộp bin**.
  - Cách chia bin deck nêu: supervised, equal-frequency, equal-width.
- Từ `information_value_iv_credit_risk_premium__pptx.md`:
  - **$\mathrm{IV} = \sum _{\mathrm{bin}} (\%\mathrm{Good\_bin} - \%\mathrm{Bad\_bin}) \cdot \mathrm{WOE\_bin}$** (tổng đóng góp từng bin). Ví dụ: 0,0288 + 0,0059 + 0,0112 = 0,0459.
  - Ngưỡng deck nêu: <0,02 rất yếu; 0,02–0,10 yếu; 0,10–0,30 trung bình; 0,30–0,50 mạnh; **>0,50 rất mạnh / đáng nghi (suspicious — có thể leakage)**.
  - Lưu ý về dấu: với quy ước $\mathrm{WOE} = \ln(\%\mathrm{Good}/\%\mathrm{Bad})$ thì IV luôn ≥ 0 (vì (%Good−%Bad) và WOE cùng dấu); nếu đổi quy ước WOE phải đổi dấu hiệu tương ứng, hoặc dùng giá trị tuyệt đối.
- **[MƠ HỒ]** Không có deck nào quy định ngưỡng IV chính thức của ngân hàng; các mức trên chỉ là hướng dẫn học tập. Cũng không có deck nào trình bày chi tiết **scorecard points = WOE × factor + offset** ngoài công thức scaling tổng quát ở trên; deck chỉ minh họa cộng điểm thành phần.

---

## 7. Validation: discrimination, calibration, stability, backtesting

### 7.1 Discrimination (phân biệt)
- **AUC (ROC-AUC)**: xác suất mô hình xếp một bad ngẫu nhiên rủi ro hơn một good ngẫu nhiên; 0,5 = ngẫu nhiên, 1,0 = hoàn hảo (`credit_scorecard_performance_evaluation__pptx.md`, `credit_risk_9_4_backtesting_9_5_stability_9_6_benchmarking__py.md`).
- **$\mathrm{Gini} = 2 \cdot \mathrm{AUC} - 1$** (`credit_risk_model_validation_final_premium_design__pptx.md`, `credit_scorecard_performance_evaluation__pptx.md`, `credit_risk_9_4_...__py.md`: `gini_from_auc(auc) = 2*auc − 1`). Ví dụ AUC 0,78 → Gini 0,56; AUC 0,86 → Gini 0,72.
- **KS (Kolmogorov–Smirnov)**: **$\mathrm{KS}=\max_s\lvert F_{\rm bad}(s)-F_{\rm good}(s)\rvert$** (`credit_risk_model_validation_final_premium_design__pptx.md`; code: `np.max(np.abs(cdf_bad − cdf_good))` trong `credit_risk_9_4_...__py.md`). Ví dụ deck nêu KS 35 điểm (`credit_scorecard_performance_evaluation__pptx.md`).
- **Lift@x%** = (bad rate trong nhóm top x% rủi ro) / (bad rate toàn danh mục) (`credit_scorecard_performance_evaluation__pptx.md`):
  - Ví dụ: baseline 5%, top 5% bắt được 15,5% bads → lift 3,1×.
  - Case minh họa: danh mục default 6%; top-risk 5% chứa 18% bads → lift 3,0×; deck cũng dùng **gains chart** (tỷ lệ bad bắt được theo % dân số).
- Ví dụ minh họa mẫu phát triển vs kiểm định: AUC 0,79 development vs 0,78 trên 12 tháng, predicted 5,2% vs observed 6,4% (`model_validation_discrimination_calibration_stability__pptx.md`).
- **[THIẾU]** Không có deck nào cho ngưỡng AUC/Gini/KS tối thiểu áp dụng chung; mọi ngưỡng đều là ngữ cảnh minh họa.

### 7.2 Calibration (hiệu chuẩn)
- So sánh PD dự báo với tỷ lệ default thực tế theo nhóm/ thời gian (`model_validation_discrimination_calibration_stability__pptx.md`, `credit_risk_model_validation_final_premium_design__pptx.md`).
- Đọc **calibration intercept/ slope** (deck `model_validation_discrimination_calibration_stability__pptx.md`):
  - $\mathrm{intercept} > 0$: observed vượt predicted (mô hình dự báo thấp hơn thực tế).
  - $\mathrm{slope} < 1$: dự báo quá cực đoan (quá cao ở nhóm xấu, quá thấp ở nhóm tốt); $\mathrm{slope} > 1$: dự báo quá nén (too compressed).
  - Ví dụ bảng: expected 655 vs observed 707 → chênh +0,52pp (đơn vị theo thang điểm/ tỷ lệ như deck minh họa).
  - Case: nhóm rủi ro cao nhất dự báo 20%, thực tế 25% (`credit_risk_model_validation_final_premium_design__pptx.md`).
- **Calibration curve** được nhắc như công cụ trong `credit_scorecard_performance_evaluation__pptx.md` và `ai_credit_crisis_final_capstone_risk_ai_2026__pptx.md`.
- **[THIẾU]** Không có công thức **Brier score** trong các deck đã đọc; `credit_scorecard_performance_evaluation__pptx.md` chỉ liệt kê tên "Brier"; `credit_risk_backtesting_premium__pptx.md` nói "Brier-type measures"; `ai_credit_crisis_final_capstone_risk_ai_2026__pptx.md` chỉ nhắc "Brier score" (không kèm công thức). Công thức chuẩn $\mathrm{Brier}=\frac1N\sum_i(p_i-y_i)^2$ **không được trình bày trong deck nào** — nếu dùng phải ghi rõ nguồn ngoài kho.

### 7.3 Stability: PSI, CSI, population drift
- **PSI** (`model_stability_psi_csi_backtesting_premium__pptx.md`, code `credit_risk_9_4_...__py.md`):
  - **$\mathrm{PSI}=\sum_k(A_k-E_k)\ln\frac{A_k}{E_k}$** — `Expected%` = phân phối tham chiếu (reference/ development), `Actual%` = phân phối hiện tại (monitoring). Công thức đối xứng cùng dạng với code `calculate_psi` (bins=10).
  - Ví dụ deck: Low 40%→32% (≈0,017); Medium 40%→42% (≈0,001); High 20%→26% (≈0,016); tổng ≈ 0,034.
  - **Ngưỡng**: deck nhấn mạnh "**compare against the bank's approved threshold**" và "**not a universal threshold**"; code ghi "PSI thresholds are institution-specific". **[THIẾU]** Không có bộ ngưỡng green/ amber/ red thống nhất trong các file đã đọc; `model_validation_discrimination_calibration_stability__pptx.md` chỉ nhắc chung "zones green/ amber/ red".
- **CSI (Characteristic Stability Index)**: áp dụng cùng logic phân phối cho **từng biến** giữa reference và monitoring (`model_stability_psi_csi_backtesting_premium__pptx.md`, `credit_risk_9_4_...__py.md` — hàm `calculate_psi` tái sử dụng cho từng characteristic; code trả về `CSI`). Ví dụ: Income 0,01; DTI 0,08; Utilisation 0,19; Vintage 0,03.
- Phân biệt: **PSI = "something changed" ở cấp tổng thể** (portfolio mix, score band, risk band); **CSI = "what changed" ở cấp biến** (utilisation, DTI...). PSI/CSI **không tự chứng minh mô hình hỏng** — phải đọc cùng discrimination/ calibration (`model_stability_psi_csi_backtesting_premium__pptx.md`, `credit_risk_9_4_...__py.md`).
- **Population drift / vintage**: drift là thay đổi phân phối theo thời gian; trạng thái "ổn định" phải xét cả **cohort/ vintage** để tách portfolio seasoning khỏi thay đổi thật (`vintage_analysis_credit_risk_premium__pptx.md`).

### 7.4 Backtesting
- Định nghĩa: so sánh dự báo (đóng băng tại vintage) với kết quả thực tế đã xảy ra; quy trình: freeze forecast vintage → xác định outcome horizon → quan sát default thực → so sánh → kiểm định thống kê → điều tra ngoại lệ (`credit_risk_backtesting_premium__pptx.md`, `model_stability_psi_csi_backtesting_premium__pptx.md`).
- Phép kiểm định deck nêu (`credit_risk_backtesting_premium__pptx.md`):
  - **Binomial / proportion test**: default thực tế có phù hợp PD dự báo không? Xấp xỉ: $E[D] = n p$; $\mathrm{SD}=\sqrt{np(1-p)}$; $Z=\frac{O-np}{\sqrt{np(1-p)}}$. Ví dụ: p = 5%, n = 10.000 → E = 500, SD ≈ 21,8, observed 580 → **Z ≈ 3,67** → vượt xa mức dự báo, cần điều tra (không vội redevelopment).
  - **Poisson test** (đếm sự kiện hiếm); **Chi-square / goodness-of-fit** (so sánh observed vs expected theo nhóm); **calibration/error metrics** (Brier-type, calibration diagnostics).
  - Case retail PD: 50.000 accounts, forecast PD 4,5% → expected 2.250; actual 2.520 → actual default 5,04%; gap +0,54pp; validator phải kiểm tra vintage & maturity, mix/ macro, significance, implementation (`credit_risk_backtesting_premium__pptx.md`).
  - Backtest theo band: 0–2%: 1,5% vs 1,4%; 2–5%: 3,5% vs 4,0%; 5–10%: 7,5% vs 9,5%; 10–20%: 14% vs 17%; 20%+: 25% vs 30% → actual vượt forecast tăng dần ở band rủi ro cao → nghi calibration/ segmentation.
  - Red flags: forecast using full-sample model, look-ahead, bỏ sót mẫu, thiếu horizon, chỉ nhìn một chỉ số (`credit_risk_backtesting_premium__pptx.md`).
  - Code `credit_risk_9_4_...__py.md` thực hiện backtest theo **pseudo-period / vintage** (hàm/ biểu đồ `backtest_summary` theo `pseudo_period`) — nhưng không có công thức khác ngoài mô tả ở trên.
- **[MƠ HỒ]** Các deck không cho ngưỡng Z-score hay p-value cụ thể để bác bỏ; chỉ nêu bản chất minh họa.

### 7.5 Benchmarking & Challenger models
- Từ `model_benchmarking_challenger_models_premium__pptx.md`:
  - **Benchmark**: baseline đáng tin — logistic đơn giản, mô hình production hiện tại, business-rule score, external score.
  - **Challenger**: mô hình thay thế được so sánh trên **cùng target, cùng population, cùng giai đoạn** (nếu có thể); so sánh discrimination, calibration, stability, operational impact.
  - Câu hỏi quyết định: "mô hình có tạo **giá trị gia tăng đủ** so với baseline để biện minh cho việc dùng/ thay thế không?"
- Code `credit_risk_9_4_...__py.md`: so sánh champion vs challenger qua AUC, KS, Gini (`gini_from_auc`), in chênh lệch AUC/KS; kết luận chỉ mang tính mẫu ("challenger does/does not have higher AUC on this test sample").
- **[THIẾU]** Không có tiêu chí/ ngưỡng cải thiện tối thiểu (ví dụ ΔAUC) trong deck nào.

### 7.6 Vintage analysis
- Từ `vintage_analysis_credit_risk_premium__pptx.md`:
  - **Vintage** = cohort theo kỳ origination (ví dụ Jan-25).
  - **MOB (Month on Book)** = tuổi khoản vay; MOB 0 = tháng origination.
  - Mục đích: tách **seasoning của danh mục** khỏi **thay đổi underwriting/ policy thực sự**; trả lời câu hỏi "khoản vay mới có tốt hơn thật không, hay chỉ vì đang trẻ hơn?"
  - Theo dõi đường delinquency/ default theo MOB cho từng cohort; so sánh cohort-với-cohort.
- **[THIẾU]** Không có công thức định lượng cụ thể cho vintage curve trong deck; chỉ mô tả khung phân tích.

---

## 8. Monitoring, lifecycle, governance

### 8.1 Ongoing monitoring
- `ongoing_model_monitoring_premium_corporate__pptx.md`:
  - Theo dõi: input còn đại diện không; discrimination, calibration, outcome còn trong dải kỳ vọng không.
  - Nguyên nhân suy giảm: population drift, thay đổi chế độ kinh tế (regime), thay đổi policy/ underwriting, pipeline dữ liệu, thay đổi hành vi.
  - Chu trình: **Detect → Diagnose → Escalate → Remediate → Validate**; có ngưỡng cảnh báo (thresholds), performance triggers, model deterioration.
  - Phân loại: monitoring định kỳ + trigger-based.

### 8.2 Lifecycle & implementation
- `credit_risk_model_development_lifecycle__pptx.md`: 5 giai đoạn **Business problem → Data & engineering → Model build → Validation & implementation → Monitor & refresh**; đầu vào (bureau, financials, behavior, transactions, collateral, macro) → đầu ra (PD, score, rating, LGD, EAD, limit, price, approve/decline).
- `model_implementation_credit_risk__pptx.md`: implementation là biến mô hình thành **capability tất định, lặp lại được** — score + policy + affordability + eligibility rules → Approve/Refer/Decline kèm audit trail; thách thức: data mapping, versioning, tính tái lập, tốc độ, kiểm soát thay đổi, fallback.
- `complete_model_lifecycle_premium_corporate__pptx.md`: vòng đời đầy đủ theo quản trị doanh nghiệp (đọc bổ sung khung chiến lược, không có công thức mới).
- Red flags leakage/ implementation mismatch được nêu ở `credit_risk_model_validation_final_premium_design__pptx.md`.

### 8.3 Model risk & governance
- `model_risk_and_governance_premium_corporate__pptx.md`:
  - **Model risk = uncertainty + misuse + weak governance**; mô hình thống kê tốt vẫn có thể gây quyết định xấu.
  - Vòng đời quản trị: **Define → Develop → Validate → Approve → Implement → Monitor**; trách nhiệm: owner, validation độc lập, phê duyệt, monitoring.
  - Nguyên tắc: model output là đầu vào cho con người/ phán quyết; phải có override, bằng chứng, phê duyệt, audit trail.
- `module_5_data_and_ai_model_governance_premium__pptx.md`:
  - **Governance = Decision rights + Evidence + Challenge + Escalation**; quy trình: Inventory → Tier → Develop → Validate → Approve → Monitor → Change.
  - Phân biệt **model risk** (output sai/ không ổn định) vs **data risk** (dữ liệu xấu, thiên lệch, cũ, không có license).
  - Có đề cập **3 lines of defense** (tài liệu nội bộ/ chuẩn mực); grep toàn kho chỉ xác nhận các nhắc đến: AI risk deck (`ai_risk_fairness_governance_credit_risk_clean__pptx.md` — "3 lines of defence"), `basel_ii_premium_corporate_training_1__pptx.md` ("one corporate loan, three lines of defence" ẩn dụ), `credit_risk_mitigation_premium_corporate__pptx.md` ("second line of defence" ẩn dụ về mitigation). **[THIẾU]** Không có deck nào định nghĩa chi tiết vai trò từng line (1st: business/ owner; 2nd: risk/ compliance/ model validation; 3rd: internal audit) — nếu viết vào văn bản nội bộ cần bổ sung nguồn ngoài kho.
- `model_inventory_findings_remediation_premium_corporate__pptx.md`:
  - **Model inventory**: danh mục mọi mô hình kèm owner, purpose, criticality, tier/ tiering, status; không thấy thì không quản trị được.
  - **Tiering** theo materiality/ độ quan trọng → mức kiểm soát tương ứng.
  - **Findings**: cần owner, deadline, bằng chứng, escalation; theo dõi đến khi đóng.
  - **Remediation**: kế hoạch khắc phục, kiểm chứng, xác nhận đóng; hạn chế/ giới hạn mô hình phải phản ánh vào quyết định.
  - Vòng: Inventory → Classify → Tier → Find → Remediate → Monitor.

### 8.4 Data, explainability, fairness / Responsible AI
- **Data governance** (`module_5_data_and_ai_model_governance_premium__pptx.md`): data lineage, quality, point-in-time integrity, access/ privacy, ownership; dữ liệu xấu lan sang cả chuỗi mô hình.
- **Explainability / SHAP** (`explainable_ai_shap_credit_risk_premium__pptx.md`):
  - XAI = cầu nối giữa model output và phán quyết: *What* (dự đoán gì, ví dụ PD 7,8%) → *Why* (yếu tố nào làm thay đổi dự đoán) → *How* (giải thích và kiểm soát) → *So what*.
  - Deck nhấn mạnh: explanation phải **decision-useful**, không chỉ đẹp mắt; phục vụ human review, khiếu nại/ adverse action, kiểm toán.
  - **[THIẾU]** Công thức SHAP (Shapley values từ lý thuyết hợp tác) **không được viết** trong deck đã đọc; chỉ nêu tên SHAP và giá trị khái niệm. Không có công thức nào để trích dẫn.
- **Fairness / AI risk** (`ai_risk_fairness_governance_credit_risk_clean__pptx.md`):
  - AI risk là **danh mục rủi ro**: model, conduct, operational, cyber, strategic; 3 tầng: decision risk, control risk, enterprise risk. Khung tham chiếu: NIST AI RMF, FSB AI & financial stability (được nhắc tên trong deck).
  - **Fairness là lựa chọn chỉ số** — không có một thước đo duy nhất trả lời mọi câu hỏi.
  - **Disparate Impact Ratio (DIR)** = approval rate nhóm B / approval rate nhóm A; ví dụ minh họa 5,0% / 6,0% = 0,833 → tín hiệu sàng lọc (screening flag), **không phải kết luận pháp lý cuối cùng**.
  - Sau DIR phải kiểm tra thêm: **TPR/ FPR**, calibration, economics, legitimate business need, proxy effects, thuộc tính bảo vệ được dùng trực tiếp hay gián tiếp.
  - Không "sửa fairness" bằng cách cào bằng approval rate; phải xem calibration, TPR/FPR, loss economics, adverse-action reasons, proxy effects, policy constraints.
  - **Bias sources**: proxy variables, noisy outcomes, inconsistent definitions (`ai_risk_fairness_governance_credit_risk_clean__pptx.md`).
  - Bằng chứng quản trị: model card, data lineage, validation report, fairness assessment, approvals, monitoring thresholds, incident log; giám sát drift/ fairness/ incidents/ overrides/ complaints.
- **Responsible & ethical AI** (`responsible_and_ethical_ai_corporate_deck__pptx.md`):
  - Ethics là **decision system**: principles + operating controls xuyên suốt data → model → workflow → governance → monitoring.
  - Nguyên tắc: accountability (chịu trách nhiệm), minh bạch, công bằng, an toàn/ privacy/ cybersecurity, human oversight; câu hỏi kiểm thử: nếu khách hàng/ cổ đông/ cơ quan quản lý hỏi "vì sao chuyện này xảy ra?", hệ thống kiểm soát có trả lời được không.
  - **[THIẾU]** Không có bộ chỉ số fairness đầy đủ hay công thức nào ngoài DIR; các số liệu trong deck là minh họa, không phải bằng chứng về danh mục ngân hàng thật (`ai_risk_fairness_governance_credit_risk_clean__pptx.md` ghi rõ).
- **AI/ML case studies** (`module_6_ai_ml_case_studies_practitioner_perspectives__pptx.md`): các case (dự đoán lợi nhuận, default khoản vay, credit scoring, dự báo vĩ mô, rủi ro thị trường, mortgage prepayment, góc nhìn practitioner); thông điệp chung: biến dữ liệu hỗn độn thành quyết định, rồi kiểm soát downside; không có công thức tín dụng mới ngoài các phần trên.
- **Credit risk mitigation** (`credit_risk_mitigation_premium_corporate__pptx.md`) **[CORPORATE-ONLY]**: collateral, guarantee, netting, insurance làm giảm LGD/ chuyển rủi ro, **không thay thế kỷ luật tín dụng**; bước: identify risk → measure exposure ($\mathrm{EAD} \cdot \mathrm{PD} \cdot \mathrm{LGD}$) → add protection → validate enforceability (perfection, priority, documentation, valuation, jurisdiction, exclusions) → monitor. Nguyên tắc: "underwrite repayment first; mitigation is the second line of defence."

---

## 9. Bảng tra công thức nhanh (theo đúng nguồn)

| Chủ đề | Công thức (như deck ghi) | Ý nghĩa | File nguồn |
|---|---|---|---|
| DPD | `DPD = ngày hiện tại − ngày đến hạn` | Số ngày quá hạn; reset khi tất toán | `default_dpd_delinquency_npa_credit_training__pptx.md` |
| PD | $\mathrm{PD}=P(\mathrm{Default}\mid X)$ | Xác suất default trong kỳ với thông tin X | `credit_risk_model_development_lifecycle__pptx.md` |
| LGD | $\mathrm{LGD} = 1 - \mathrm{RR}$; $\mathrm{LGD} = \mathrm{Loss} / \mathrm{EAD}$ | Phần exposure mất khi default | `lgd_corporate_credit_risk__pptx.md`, `lgd_code__docx.md` |
| Portfolio LGD | $1 - \sum _i \mathrm{PV}(\mathrm{recovery}_i)/\sum _i \mathrm{EAD}_i$ | Bình quân gia quyền theo EAD | `lgd_code__docx.md` |
| PV thu hồi | $\sum _i (\mathrm{Recovery}_t - \mathrm{Cost}_t)/(1+r)^t$ | Chiết khấu dòng tiền thu hồi về ngày default | `recovery_cash_flows_workout_period_discounting__pptx.md` |
| EAD | $\mathrm{Drawn} + \mathrm{Undrawn} \cdot \mathrm{CCF}$ | Exposure lúc default gồm phần chuyển đổi | `ead_exposure_at_default_corporate_training__pptx.md` |
| EL | $\mathrm{PD} \cdot \mathrm{LGD} \cdot \mathrm{EAD}$ | Tổn thất kỳ vọng | `expected_loss_pd_lgd_ead_el__pptx.md` |
| Lifetime ECL | $\sum _t \mathrm{PD\_marginal}(t) \cdot \mathrm{LGD}(t) \cdot \mathrm{EAD}(t) \cdot \mathrm{DF}(t)$ | ECL nhiều kỳ | `12_month_vs_lifetime_ecl_premium_training__pptx.md` |
| Forward-looking ECL | $\sum _s P(s) \cdot \mathrm{ECL}(s)$; $\mathrm{PV} = \mathrm{CF}/(1+\mathrm{EIR})^t$ | Bình quân gia quyền kịch bản, chiết khấu EIR | `forward_looking_ecl_premium_training__pptx.md` |
| CAR | $\mathrm{Capital} / \mathrm{RWA} \ge  8\%$ | Tỷ lệ an toàn vốn | `basel_i_capital_adequacy_premium_presentation__pptx.md` |
| RWA (SA) | $\mathrm{EAD} \cdot \mathrm{RW}$ | Tài sản có rủi ro theo trọng số quy định | `basel_standardized_approach_premium_corporate__pptx.md` |
| RWA (IRB) | $K \cdot 12{,}5 \cdot \mathrm{EAD}$ (12,5 = 1/8%) | Tài sản có rủi ro theo vốn yêu cầu K | `irb_approach_premium_credit_risk__pptx.md` |
| Leverage | $\mathrm{Tier}1 / \mathrm{Leverage} \mathrm{Exposure} \ge  3\%$ | Ràng buộc đòn bẩy không theo RWA | `basel_iii_capital_buffers_cet1_tier1_tier2_leverage__pptx.md` |
| Score | $\mathrm{Score} = A + B \ln(\mathrm{Odds})$; $\mathrm{Odds} = \mathrm{Good}/\mathrm{Bad}$; $B = \mathrm{PDO}/\ln2$; $A = \mathrm{Base} - B \ln(\mathrm{BaseOdds})$ | Thang điểm từ odds | `credit_scorecard_premium_training__pptx.md` |
| WOE | $\ln(\%\mathrm{Good}/\%\mathrm{Bad})$ | Sức mạnh phân biệt của bin (dương = an toàn) | `woe_binning_credit_risk_premium__pptx.md` |
| IV | $\sum _i (\%\mathrm{Good} - \%\mathrm{Bad}) \cdot \mathrm{WOE}$ | Tổng sức mạnh dự báo của biến | `information_value_iv_credit_risk_premium__pptx.md` |
| Gini | $2 \mathrm{AUC} - 1$ | Chuẩn hóa discrimination | `credit_risk_model_validation_final_premium_design__pptx.md`, `credit_risk_9_4_...__py.md` |
| KS | $\max_s\lvert F_{\rm bad}(s)-F_{\rm good}(s)\rvert$ | Khoảng cách phân phối tích lũy good/bad | `credit_risk_model_validation_final_premium_design__pptx.md`, `credit_risk_9_4_...__py.md` |
| Lift@x% | `bad rate top x% / bad rate tổng` | Đòn bẩy của nhóm rủi ro cao | `credit_scorecard_performance_evaluation__pptx.md` |
| PSI | $\sum_k(A_k-E_k)\ln\frac{A_k}{E_k}$ | Dịch chuyển phân phối tổng thể | `model_stability_psi_csi_backtesting_premium__pptx.md`, `credit_risk_9_4_...__py.md` |
| CSI | cùng công thức PSI cho từng biến | Dịch chuyển phân phối đặc trưng | `model_stability_psi_csi_backtesting_premium__pptx.md`, `credit_risk_9_4_...__py.md` |
| Binomial backtest | $Z=\frac{O-np}{\sqrt{np(1-p)}}$ | Kiểm tra default thực vs PD dự báo | `credit_risk_backtesting_premium__pptx.md` |
| DIR | $\mathrm{approval} \mathrm{rate} B / \mathrm{approval} \mathrm{rate} A$ | Cờ sàng lọc fairness | `ai_risk_fairness_governance_credit_risk_clean__pptx.md` |

---

## 10. Những chỗ các deck MƠ HỒ / THIẾU / MÂU THUẪN (tổng hợp)

1. **TTC vs PIT**: không deck nào định nghĩa tường minh; chỉ có "downturn" nhắc ở IRB (`irb_approach_premium_credit_risk__pptx.md`) và "point-in-time" ở yêu cầu dữ liệu (`credit_risk_data_complete_overview__pptx.md`) → không được trích deck để khẳng định đã dạy TTC/PIT.
2. **Downturn LGD**: chỉ nhắc tên như red flag, **không có công thức** (`basel_ii_premium_corporate_training_1__pptx.md`, `irb_approach_premium_credit_risk__pptx.md`).
3. **Default IFRS 9 90 DPD**: chỉ có 30 DPD backstop cho SICR (`sicr_ifrs9_staging_premium_training__pptx.md`); 90-day NPA là chuẩn RBI Ấn Độ (`default_dpd_delinquency_npa_credit_training__pptx.md`) — không đồng nhất.
4. **Brier score**: chỉ được nhắc tên, **không có công thức** trong kho (`credit_scorecard_performance_evaluation__pptx.md`, `credit_risk_backtesting_premium__pptx.md`, `ai_credit_crisis_final_capstone_risk_ai_2026__pptx.md`).
5. **Ngưỡng PSI/CSI green–amber–red**: deck nói threshold tuỳ định chế (`model_stability_psi_csi_backtesting_premium__pptx.md`, code `credit_risk_9_4_...__py.md`); không có bảng ngưỡng thống nhất.
6. **Công thức Basel IRB `K`**: chỉ dạng hàm $K = f(\mathrm{PD}, \mathrm{LGD}, \mathrm{correlation}, \mathrm{maturity})$, không có công thức đóng (`irb_approach_premium_credit_risk__pptx.md`).
7. **Risk weights mâu thuẫn giữa deck**: 50% residential (`basel_i_...`) vs 35% mortgage đủ điều kiện / 75% retail (`basel_standardized_...`) — khác phiên bản/ ví dụ minh họa.
8. **SHAP**: chỉ nêu khái niệm, không có công thức Shapley (`explainable_ai_shap_credit_risk_premium__pptx.md`).
9. **PSI/CSI không chứng minh model failure**: cả deck và code đều cảnh báo, nhưng không nối trực tiếp sang ngưỡng hành động cụ thể.
10. **Forecast horizon của backtesting**: deck mô tả "xác định outcome horizon" nhưng không cho quy tắc chọn độ dài (`credit_risk_backtesting_premium__pptx.md`).
11. **Đơn vị/ví dụ khác nhau giữa các deck**: số minh họa dùng ₹ lakh, ₹cr, ₹m, USD triệu, % rời rạc — không so sánh trực tiếp giữa các deck.
12. **Số liệu minh họa**: mọi case số đều được deck dán nhãn illustrative/ synthetic; không được dùng làm benchmark thực tế.
13. **3 lines of defense**: được nhắc tên nhưng không có định nghĩa chi tiết trong các file đã đọc (xem mục 8.3).
14. **Ngưỡng IV, AUC, Gini, KS, cải thiện challenger**: chỉ là hướng dẫn học tập, không phải chuẩn ngân hàng chính thức.
15. **Calibration intercept/slope**: deck nêu hướng diễn giải (`model_validation_discrimination_calibration_stability__pptx.md`) nhưng không viết phương trình hồi quy calibration đầy đủ.

---

## 11. Lưu ý riêng cho dữ liệu bán lẻ Home Credit — không áp dụng nguyên văn nội dung corporate

- **[CORPORATE-ONLY] DPD/NPA 90 ngày theo RBI**: chuẩn Ấn Độ cho khoản vay kỳ hạn (`default_dpd_delinquency_npa_credit_training__pptx.md`); Home Credit dùng chính sách DPD/ default nội bộ và chuẩn IFRS 9 của đơn vị — không trích nguyên văn.
- **[CORPORATE-ONLY] EAD = Drawn + Undrawn × CCF**: hạn mức tuần hoàn/ cam kết chưa giải ngân là cấu trúc doanh nghiệp (`ead_exposure_at_default_corporate_training__pptx.md`); khoản vay tiêu dùng giải ngân trọn gói của Home Credit có **undrawn ≈ 0 → EAD ≈ dư nợ còn lại (drawn + lãi/ phí dồn tích nếu chính sách tính)**; CCF gần như không áp dụng. **[THIẾU]** không có deck nào hướng dẫn EAD cho sản phẩm trả góp bán lẻ.
- **[CORPORATE-ONLY] LGD với collateral/ haircut/ workout costs**: ví dụ TSBĐ, haircut 15%/ 50%, chi phí xử lý (`lgd_corporate_credit_risk__pptx.md`, `recovery_cash_flows_workout_period_discounting__pptx.md`). Danh mục Home Credit phần lớn **unsecured/ tài sản nhỏ** (xe máy, điện thoại, xe hơi tuỳ sản phẩm): cần LGD riêng theo sản phẩm, recovery từ nỗ lực thu hồi/ bán tài sản, chi phí thu hồi nội bộ; **không bê nguyên** ví dụ haircut doanh nghiệp. Tuy vậy nguyên tắc **LGD = 1 − PV(recovery)/EAD**, chiết khấu về ngày default, và **portfolio LGD trọng số theo EAD** vẫn dùng được (`recovery_cash_flows_workout_period_discounting__pptx.md`, `lgd_code__docx.md`).
- **[CORPORATE-ONLY] Credit risk mitigation (guarantee, netting, insurance, collateral legal perfection)**: (`credit_risk_mitigation_premium_corporate__pptx.md`) — hạn chế áp dụng cho thẻ/ khoản vay tiêu dùng; chỉ một phần (bảo hiểm tín dụng, bán tài sản thu hồi) có thể liên quan.
- **[CORPORATE-ONLY] Financial statement analysis, DSCR/ EBITDA/ leverage, debt servicing capacity, 5Cs, working capital, covenant**: các deck corporate (`corporate_credit_analysis_3_1_financial_statement_analysis__pptx.md`, `debt_servicing_capacity_corporate_training__pptx.md`, `financial_leverage_premium_corporate_training__pptx.md`, `5cs_of_credit_corporate_training__pptx.md`) — không dùng làm feature cho mô hình bán lẻ Home Credit (khách hàng cá nhân không có báo cáo tài chính doanh nghiệp).
- **[CORPORATE-ONLY] Basel IRB/ F-IRB/ A-IRB, downturn LGD, PD downturn, RWA density corporate**: (`irb_approach_premium_credit_risk__pptx.md`, `basel_standardized_approach_premium_corporate__pptx.md`, `7_6_rwa_and_capital_premium_corporate_training__pptx.md`) — Home Credit có thể là pháp nhân ngân hàng/ công ty tài chính áp dụng khung khác; chỉ dùng làm bối cảnh khái niệm.
- **[CORPORATE-ONLY] NPA/ provisioning Ấn Độ, RBI** (`default_dpd_delinquency_npa_credit_training__pptx.md`, `7_6_rwa_and_capital_premium_corporate_training__pptx.md`) — không áp dụng nguyên trạng.
- **Vẫn áp dụng tốt cho bán lẻ Home Credit**: chuỗi `PD→LGD→EAD→EL/ECL`, IFRS 9 3-stage, SICR (relative/ absolute/ qualitative, 30 DPD backstop), forward-looking scenarios + EIR discounting, scorecard scaling + WOE/IV (chú ý dấu), logistic PD, discrimination (AUC/Gini/KS/Lift), calibration, PSI/CSI, backtesting binomial/Poisson/ chi-square, vintage/ MOB, benchmark/ challenger, monitoring triggers, inventory/ findings/ remediation, fairness/ explainability. **Lưu ý**: ví dụ số trong các phần này cũng là minh họa, phải thay bằng dữ liệu và chính sách thực tế của Home Credit.

---

## 12. Checklist thực hành nhanh (rút gọn từ các deck)

1. **Target rõ ràng**: định nghĩa default (DPD/ unlikely-to-pay/ trigger), observation point, performance window, loại trừ mẫu — chống leakage (`target_variable_good_bad_observation_performance_window__pptx.md`, `credit_risk_model_validation_final_premium_design__pptx.md`).
2. **Feature & binning**: WOE/ IV với smoothing, kiểm tra dấu quy ước, tránh IV > 0,50 nghi leakage (`woe_binning_credit_risk_premium__pptx.md`, `information_value_iv_credit_risk_premium__pptx.md`).
3. **Model**: logistic → score/ odds/ PD; giữ khả năng giải thích; calibration sau khi fit (`credit_scorecard_premium_training__pptx.md`, `pd_workflow__ipynb.md`).
4. **Validation độc lập**: out-of-time/ out-of-sample; AUC/Gini/KS/Lift + calibration curve + PSI/CSI + backtest (`model_validation_discrimination_calibration_stability__pptx.md`, `credit_risk_model_validation_final_premium_design__pptx.md`).
5. **ECL**: staging SICR, 12M vs lifetime, kịch bản vĩ mô có xác suất, chiết khấu EIR (`sicr_ifrs9_staging_premium_training__pptx.md`, `12_month_vs_lifetime_ecl_premium_training__pptx.md`, `forward_looking_ecl_premium_training__pptx.md`).
6. **Implementation**: score + policy + affordability + eligibility; audit trail; kiểm thử tái lập (`model_implementation_credit_risk__pptx.md`).
7. **Monitoring**: PSI/ CSI, discrimination/ calibration định kỳ, trigger, vintage/ MOB, escalation & remediation (`ongoing_model_monitoring_premium_corporate__pptx.md`, `model_inventory_findings_remediation_premium_corporate__pptx.md`).
8. **Governance & fairness**: model inventory/ tiering, independent validation, model card, fairness assessment (DIR + TPR/FPR + calibration + proxy), explainability decision-useful (`module_5_data_and_ai_model_governance_premium__pptx.md`, `ai_risk_fairness_governance_credit_risk_clean__pptx.md`, `explainable_ai_shap_credit_risk_premium__pptx.md`).

> Hết. Mọi công thức/ khái niệm ở trên đều truy được về file nguồn đã nêu trong kho `research/notes/`; các ô **[THIẾU]**, **[MƠ HỒ]**, **[MÂU THUẪN]** là những điểm deck không cung cấp hoặc không thống nhất, cần bổ sung nguồn ngoài kho nếu dùng cho văn bản chính thức.




