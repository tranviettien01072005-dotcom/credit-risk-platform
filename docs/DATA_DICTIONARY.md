# Từ điển dữ liệu (Data Dictionary)

Tài liệu mô tả lược đồ 8 bảng Home Credit–style, khóa, cột bắt buộc theo `src/crip/data/schema.py`, giá trị đặc biệt, target, toàn bộ feature kỹ thuật, aggregate quan hệ, cột bị loại và các lưu ý point-in-time / leakage.

> **Cảnh báo:** mặc định dự án chạy trên dữ liệu **tổng hợp (synthetic)** sinh cục bộ, không phải dữ liệu Home Credit thật. Số liệu trên synthetic không phải kết quả tín dụng thực. Schema mô phỏng theo Home Credit; file CSV thật (nếu người dùng tự tải từ Kaggle) phải đặt trong `data/raw/`.

## 1. Quy ước chung

- **Đơn vị khách hàng:** `SK_ID_CURR` (khóa chính của `application_train` / `application_test`, khóa ngoại ở các bảng con).
- **Khóa hợp đồng/khoản:** `SK_ID_BUREAU` (bureau), `SK_ID_PREV` (previous_application và các bảng trả góp/thẻ/POS).
- **Thời gian:** các cột `DAYS_*` trong Home Credit thường là số ngày **trước** thời điểm nộp hồ sơ (giá trị âm = quá khứ, gần 0 = gần hiện tại). Riêng `MONTHS_BALANCE` là tháng tương đối so với hồ sơ: `0` = tháng hiện tại, âm = quá khứ, dương = tương lai (sau hồ sơ).
- **Cột bắt buộc trong schema:** `TABLE_SPECS` chỉ liệt kê các cột tối thiểu mà loader/audit yêu cầu; dữ liệu thật/synthetic có thêm các cột Home Credit khác được dùng cho feature engineering (ghi chú ở từng bảng).
- **Tên bảng trong code:** `application_train`, `application_test`, `bureau`, `bureau_balance`, `previous_application`, `POS_CASH_balance`, `credit_card_balance`, `installments_payments`.

## 2. Tám bảng dữ liệu

| Bảng | Grain (1 dòng = ?) | PK / khóa | Cột bắt buộc theo `schema.py` | Ghi chú cột dùng thêm |
|---|---|---|---|---|
| `application_train` | 1 hồ sơ vay (khách hàng) có nhãn | PK: `SK_ID_CURR` | `SK_ID_CURR`, `TARGET`, `NAME_CONTRACT_TYPE`, `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `DAYS_BIRTH`, `CODE_GENDER`, `EXT_SOURCE_2`, `EXT_SOURCE_3` | Cột hồ sơ khác như `CNT_CHILDREN`, `CNT_FAM_MEMBERS`, `DAYS_EMPLOYED`, `DAYS_REGISTRATION`, `DAYS_ID_PUBLISH`, `AMT_GOODS_PRICE`, `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS`, `NAME_HOUSING_TYPE`, `OCCUPATION_TYPE`, `REGION_RATING_CLIENT`, `REGION_RATING_CLIENT_W_CITY`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `EXT_SOURCE_1`, `EXT_SOURCE_3`, `FLAG_DOCUMENT_*`, `AMT_REQ_CREDIT_BUREAU_*`; synthetic có thêm `APP_MONTH` |
| `application_test` | 1 hồ sơ vay không nhãn | PK: `SK_ID_CURR` | `SK_ID_CURR`, `NAME_CONTRACT_TYPE`, `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `DAYS_BIRTH`, `CODE_GENDER`, `EXT_SOURCE_2`, `EXT_SOURCE_3` | Cùng cấu trúc hồ sơ như `application_train` nhưng không có `TARGET` |
| `bureau` | 1 khoản tín dụng đã/đang có tại tổ chức tín dụng khác (credit bureau) của khách hàng | PK: `SK_ID_BUREAU`; FK: `SK_ID_CURR → application_train` | `SK_ID_BUREAU`, `SK_ID_CURR`, `CREDIT_ACTIVE`, `CREDIT_TYPE`, `DAYS_CREDIT`, `CNT_CREDIT_SUM`, `CNT_CREDIT_SUM_DEBT`, `CREDIT_DAY_OVERDUE`, `AMT_CREDIT_MAX_OVERDUE` | Dùng thêm `CNT_CREDIT_SUM_OVERDUE`, `AMT_ANNUITY`, `DAYS_CREDIT_UPDATE` |
| `bureau_balance` | 1 dòng trạng thái tháng của 1 khoản bureau | Không có PK duy nhất; khóa nghiệp vụ `(SK_ID_BUREAU, MONTHS_BALANCE)` (bảng snapshot tháng) | `SK_ID_BUREAU`, `MONTHS_BALANCE`, `STATUS` | FK: `SK_ID_BUREAU → bureau`; `STATUS` thuộc `{"0","1","2","3","4","5","C","X"}` |
| `previous_application` | 1 đơn vay trước đây của khách hàng tại tổ chức hiện tại | PK: `SK_ID_PREV`; FK: `SK_ID_CURR → application_train` | `SK_ID_PREV`, `SK_ID_CURR`, `NAME_CONTRACT_STATUS`, `AMT_APPLICATION`, `AMT_CREDIT`, `DAYS_DECISION`, `NAME_CONTRACT_TYPE`, `CNT_PAYMENT` | Dùng thêm `AMT_ANNUITY`, `NFLAG_INSURED_ON_APPROVAL`, `NAME_CLIENT_TYPE`, và các cột ngày `DAYS_FIRST_DRAWING`, `DAYS_FIRST_DUE`, `DAYS_LAST_DUE_1ST_VERSION`, `DAYS_LAST_DUE`, `DAYS_TERMINATION` (có sentinel `365243`) |
| `POS_CASH_balance` | 1 dòng snapshot tháng của 1 hợp đồng POS/cash trả góp | Không có PK duy nhất; khóa nghiệp vụ `(SK_ID_PREV, MONTHS_BALANCE)` (snapshot tháng) | `SK_ID_PREV`, `SK_ID_CURR`, `MONTHS_BALANCE`, `CNT_INSTALMENT`, `CNT_INSTALMENT_FUTURE`, `NAME_CONTRACT_STATUS`, `SK_DPD`, `SK_DPD_DEF` | FK: `SK_ID_PREV → previous_application`, `SK_ID_CURR → application_train` |
| `credit_card_balance` | 1 dòng snapshot tháng của 1 thẻ tín dụng/khoản revolving | Không có PK duy nhất; khóa nghiệp vụ `(SK_ID_PREV, MONTHS_BALANCE)` (snapshot tháng) | `SK_ID_PREV`, `SK_ID_CURR`, `MONTHS_BALANCE`, `AMT_BALANCE`, `AMT_CREDIT_LIMIT_ACTUAL`, `AMT_DRAWINGS_CURRENT`, `SK_DPD`, `NAME_CONTRACT_STATUS` | Dùng thêm `AMT_INST_MIN_REGULARITY`, `AMT_PAYMENT_CURRENT`, `AMT_DRAWINGS_ATM_CURRENT`; FK như `POS_CASH_balance` |
| `installments_payments` | 1 kỳ trả góp (installment) của 1 khoản vay trước | Không có PK duy nhất; khóa nghiệp vụ `(SK_ID_PREV, NUM_INSTALMENT_NUMBER)` (không phải bảng tháng) | `SK_ID_PREV`, `SK_ID_CURR`, `NUM_INSTALMENT_NUMBER`, `DAYS_INSTALMENT`, `DAYS_ENTRY_PAYMENT`, `AMT_INSTALMENT`, `AMT_PAYMENT` | FK: `SK_ID_PREV → previous_application`, `SK_ID_CURR → application_train` |

**Quan hệ:** `application_train` (1) → (N) `bureau` → (N) `bureau_balance`; `application_train` (1) → (N) `previous_application` → (N) `POS_CASH_balance`, `credit_card_balance`, `installments_payments`. `application_test` không có bảng con trong bộ dữ liệu Kaggle gốc.

## 3. Target và giá trị đặc biệt

### 3.1 Target
- `TARGET` chỉ có trong `application_train`: nhị phân, `1` = khách hàng **bad/default** (gặp khó khăn thanh toán theo định nghĩa của bộ dữ liệu Home Credit gốc), `0` = good/không default.
- Dự án **không tự định nghĩa lại** cửa sổ quan sát (performance window) hay ngưỡng DPD của target; target lấy nguyên từ dữ liệu. `application_test` không có target nên không dùng để fit/evaluate.
- Audit kiểm tra target nhị phân, tỷ lệ bad và cảnh báo mất cân bằng nếu tỷ lệ good:bad > 5:1.

### 3.2 Sentinel và giá trị đặc biệt (`schema.py`)

| Giá trị / cột | Ý nghĩa | Xử lý trong code |
|---|---|---|
| `SPECIAL_DAYS = 365243` | Home Credit dùng cho ngày "không áp dụng / vô hạn" (ví dụ chưa từng đi làm) | `clean_application`: `DAYS_EMPLOYED == 365243` → `NaN`; tạo cột `DAYS_EMPLOYED_SPECIAL_FLAG` (1 tại dòng sentinel, 0 tại dòng khác, chỉ tạo khi có ít nhất một sentinel); audit cảnh báo sentinel còn lại |
| `365243` ở `previous_application` | Cùng sentinel cho `DAYS_FIRST_DRAWING`, `DAYS_FIRST_DUE`, `DAYS_LAST_DUE_1ST_VERSION`, `DAYS_LAST_DUE`, `DAYS_TERMINATION` | Được khai báo trong `SPECIAL_DAYS_COLUMNS`; audit kiểm tra; không dùng trực tiếp trong aggregate hiện tại |
| `CODE_GENDER = "XNA"` | Giá trị sentinel/không rõ giới tính | `clean_application`: chuyển thành `NaN` trước khi encode; audit đếm và cảnh báo |
| $\mathrm{DAYS\_BIRTH} > 0$ | Bất thường (tuổi âm) | Audit kiểm tra cảnh báo |
| $\mathrm{AMT\_INCOME\_TOTAL} \le  0$ | Thu nhập 0/âm bất thường | Audit kiểm tra cảnh báo |
| $\mathrm{MONTHS\_BALANCE} > 0$ | Tháng sau thời điểm nộp hồ sơ (tương lai) | Audit đếm cảnh báo; khi `pit_strict=True` bị loại khỏi aggregate |
| `STATUS` trong `bureau_balance` | `0..5`, `C` (closed), `X` (unknown) | Map số: `0→0, 1→1, 2→2, 3→3, 4→4, 5→5, C→0, X→0`; giá trị khác → 0 |
| Giá trị thiếu | `NaN`/rỗng | Numeric: impute median (trong pipeline train-only); categorical: bin `MISSING` / category riêng; cột count-like của aggregate điền `0` |

## 4. Feature kỹ thuật từ bảng application

Hàm `clean_application` và `add_application_features` (`src/crip/features/engineering.py`):

| Feature | Công thức / quy tắc |
|---|---|
| `DAYS_EMPLOYED_SPECIAL_FLAG` | `1` nếu `DAYS_EMPLOYED == 365243` (khi đó `DAYS_EMPLOYED = NaN`), ngược lại không tạo/không có giá trị 1 |
| `AGE_YEARS` | $-\frac{\mathrm{DAYS\_BIRTH}}{\mathrm{365.25}}$ |
| `EMPLOYED_YEARS` | $-\frac{\mathrm{DAYS\_EMPLOYED}}{\mathrm{365.25}}$ (sau khi đổi sentinel thành NaN) |
| `EMPLOYMENT_TO_AGE` | $\frac{\mathrm{EMPLOYED\_YEARS}}{\mathrm{AGE\_YEARS}}$ |
| `INCOME_PER_FAMILY_MEMBER` | $\frac{\mathrm{AMT\_INCOME\_TOTAL}}{\mathrm{CNT\_FAM\_MEMBERS}}$ (mẫu số 0 → NaN) |
| `CHILDREN_RATIO` | $\frac{\mathrm{CNT\_CHILDREN}}{\mathrm{CNT\_FAM\_MEMBERS}}$ (mẫu số 0 → NaN) |
| `CREDIT_TO_INCOME` | $\frac{\mathrm{AMT\_CREDIT}}{\mathrm{AMT\_INCOME\_TOTAL}}$ (mẫu số 0 → NaN) |
| `ANNUITY_TO_INCOME` | $\frac{\mathrm{AMT\_ANNUITY}}{\mathrm{AMT\_INCOME\_TOTAL}}$ (mẫu số 0 → NaN) |
| `GOODS_TO_INCOME` | $\frac{\mathrm{AMT\_GOODS\_PRICE}}{\mathrm{AMT\_INCOME\_TOTAL}}$ (mẫu số 0 → NaN) |
| `CREDIT_TO_ANNUITY` | $\frac{\mathrm{AMT\_CREDIT}}{\mathrm{AMT\_ANNUITY}}$ (mẫu số 0 → NaN) |
| `CREDIT_TO_GOODS` | $\frac{\mathrm{AMT\_CREDIT}}{\mathrm{AMT\_GOODS\_PRICE}}$ (mẫu số 0 → NaN) |
| `ANNUITY_TO_CREDIT` | $\frac{\mathrm{AMT\_ANNUITY}}{\mathrm{AMT\_CREDIT}}$ (mẫu số 0 → NaN) |
| `EXT_MEAN` | Trung bình các cột `EXT_SOURCE_1/2/3` hiện có (bỏ qua NaN từng dòng) |
| `EXT_MIN` | Giá trị nhỏ nhất trong các `EXT_SOURCE_*` hiện có |
| `EXT_MAX` | Giá trị lớn nhất trong các `EXT_SOURCE_*` hiện có |
| `EXT_STD` | Độ lệch chuẩn (pandas `std`, ddof=1) của các `EXT_SOURCE_*` hiện có |
| `EXT_AVAILABLE_COUNT` | Số lượng `EXT_SOURCE_1/2/3` không thiếu |
| `EXT_2_X_3` | `EXT_SOURCE_2 * EXT_SOURCE_3` |
| `EXT_1_X_2` | `EXT_SOURCE_1 * EXT_SOURCE_2` |
| `EXT_1_X_3` | `EXT_SOURCE_1 * EXT_SOURCE_3` |
| `DOCS_PROVIDED_COUNT` | Tổng các cột `FLAG_DOCUMENT_*` |
| `BUREAU_ENQUIRIES_SUM` | Tổng các cột `AMT_REQ_CREDIT_BUREAU_*` với `min_count=1` (toàn NaN → NaN) |
| `BUREAU_ENQUIRIES_MAX` | Giá trị lớn nhất các cột `AMT_REQ_CREDIT_BUREAU_*` |

Ngoài ra toàn bộ cột gốc của application (trừ cột bị loại) được giữ làm feature.

## 5. Aggregate quan hệ (một dòng / `SK_ID_CURR`)

Tất cả aggregate được ghép trái (left join) vào feature frame theo `SK_ID_CURR`. Với bảng snapshot tháng, nếu `CRIP_PIT_STRICT=true` (mặc định), chỉ dùng các dòng $\mathrm{MONTHS\_BALANCE} \le  0$. Tỷ lệ dùng mẫu số khác 0 (ngưỡng $\lvert d\rvert>10^{-9}$), nếu không → NaN. Các cột có hậu tố `_count`, `_months`, `_sum` hoặc tên `has_overdue` được điền `0` khi khách hàng không có dữ liệu bảng con.

### 5.1 Nhóm `bureau_*` (từ `bureau`)

| Feature | Công thức |
|---|---|
| `bureau_count` | Số khoản bureau của khách |
| `bureau_active_count` | Số khoản có `CREDIT_ACTIVE == "Active"` |
| `bureau_active_ratio` | $\frac{\mathrm{bureau\_active\_count}}{\mathrm{bureau\_count}}$ |
| `bureau_types_nunique` | Số `CREDIT_TYPE` khác nhau |
| `bureau_cc_count` | Số khoản `CREDIT_TYPE == "Credit card"` |
| `bureau_credit_sum` / `_mean` | Tổng / trung bình `CNT_CREDIT_SUM` |
| `bureau_debt_sum` / `_mean` / `_max` | Tổng / trung bình / lớn nhất `CNT_CREDIT_SUM_DEBT` |
| `bureau_debt_to_credit` | $\frac{\mathrm{bureau\_debt\_sum}}{\mathrm{bureau\_credit\_sum}}$ |
| `bureau_overdue_count` | Tổng `CNT_CREDIT_SUM_OVERDUE` |
| `bureau_overdue_max_days` | Max `CREDIT_DAY_OVERDUE` |
| `bureau_overdue_max_amt` | Max `AMT_CREDIT_MAX_OVERDUE` |
| `bureau_annuity_sum` | Tổng `AMT_ANNUITY` |
| `bureau_days_credit_mean` / `_min` | Trung bình / nhỏ nhất `DAYS_CREDIT` |
| `bureau_days_update_mean` | Trung bình `DAYS_CREDIT_UPDATE` |
| `bureau_has_overdue` | `1` nếu $\mathrm{bureau\_overdue\_max\_days} > 0$, ngược lại `0` (sau fillna count-like) |
| `bureau_overdue_ratio` | $\frac{\mathrm{bureau\_overdue\_count}}{\mathrm{bureau\_credit\_sum}}$ |

### 5.2 Nhóm `bb_*` (từ `bureau_balance`, nối `bureau`)

| Feature | Công thức |
|---|---|
| `bb_months` | Số dòng trạng thái tháng |
| `bb_late_months` | Số tháng có `STATUS` map > 0 |
| `bb_late_ratio` | $\frac{\mathrm{bb\_late\_months}}{\mathrm{bb\_months}}$ |
| `bb_max_status` | Trạng thái số lớn nhất |
| `bb_max_status5_months` | Số tháng có trạng thái map >= 4 |
| `bb_mean_status` | Trung bình trạng thái số |
| `bb_credit_count` | Số `SK_ID_BUREAU` khác nhau |

### 5.3 Nhóm `prev_*` (từ `previous_application`)

| Feature | Công thức |
|---|---|
| `prev_count` | Số đơn vay trước |
| `prev_approved_count`, `prev_refused_count`, `prev_canceled_count`, `prev_unused_count` | Đếm theo `NAME_CONTRACT_STATUS` tương ứng `Approved`, `Refused`, `Canceled`, `Unused offer` |
| `prev_refused_ratio` | $\frac{\mathrm{prev\_refused\_count}}{\mathrm{prev\_count}}$ |
| `prev_approval_rate` | $\frac{\mathrm{prev\_approved\_count}}{\mathrm{prev\_count}}$ |
| `prev_credit_sum` / `_mean` / `_max` | Tổng (`min_count=1`) / trung bình / max `AMT_CREDIT` |
| `prev_app_mean` | Trung bình `AMT_APPLICATION` |
| `prev_annuity_mean` | Trung bình `AMT_ANNUITY` |
| `prev_days_decision_mean` | Trung bình `DAYS_DECISION` |
| `prev_days_since_last` | Max `DAYS_DECISION` (đơn gần nhất) |
| `prev_cnt_payment_mean` | Trung bình `CNT_PAYMENT` |
| `prev_cash_count` | Số đơn `NAME_CONTRACT_TYPE == "Cash loans"` |
| `prev_revolving_count` | Số đơn `NAME_CONTRACT_TYPE == "Revolving loans"` |
| `prev_credit_to_app_mean` | Trung bình $\frac{\mathrm{AMT\_CREDIT}}{\mathrm{AMT\_APPLICATION}}$ |
| `prev_insured_ratio` | Trung bình `NFLAG_INSURED_ON_APPROVAL` |
| `prev_repeater_ratio` | Tỷ lệ đơn có `NAME_CLIENT_TYPE == "Repeater"` |

### 5.4 Nhóm `pos_*` (từ `POS_CASH_balance`, PIT lọc tháng)

| Feature | Công thức |
|---|---|
| `pos_months` | Số dòng snapshot |
| `pos_prev_count` | Số `SK_ID_PREV` khác nhau |
| `pos_dpd_max` / `pos_dpd_mean` | Max / trung bình `SK_DPD` |
| `pos_dpd_rate` | Tỷ lệ dòng có $\mathrm{SK\_DPD} > 0$ |
| `pos_dpd_def_max` | Max `SK_DPD_DEF` |
| `pos_future_mean` | Trung bình `CNT_INSTALMENT_FUTURE` |
| `pos_future_ratio_mean` | Trung bình $\frac{\mathrm{CNT\_INSTALMENT\_FUTURE}}{\mathrm{CNT\_INSTALMENT}}$ |
| `pos_completed_ratio` | Tỷ lệ dòng `NAME_CONTRACT_STATUS == "Completed"` |
| `pos_active_ratio` | Tỷ lệ dòng `NAME_CONTRACT_STATUS == "Active"` |

### 5.5 Nhóm `cc_*` (từ `credit_card_balance`, PIT lọc tháng)

| Feature | Công thức |
|---|---|
| `cc_months` | Số dòng snapshot |
| `cc_prev_count` | Số `SK_ID_PREV` khác nhau |
| `cc_balance_mean` / `cc_balance_max` | Trung bình / max `AMT_BALANCE` |
| `cc_limit_mean` | Trung bình `AMT_CREDIT_LIMIT_ACTUAL` |
| `cc_util_mean` / `cc_util_max` | Trung bình / max của $\frac{\mathrm{AMT\_BALANCE}}{\mathrm{AMT\_CREDIT\_LIMIT\_ACTUAL}}$ |
| `cc_dpd_max` | Max `SK_DPD` |
| `cc_dpd_rate` | Tỷ lệ dòng $\mathrm{SK\_DPD} > 0$ |
| `cc_min_payment_ratio` | Trung bình $\frac{\mathrm{AMT\_INST\_MIN\_REGULARITY}}{\mathrm{AMT\_BALANCE}}$ |
| `cc_payment_ratio` | Trung bình $\frac{\mathrm{AMT\_PAYMENT\_CURRENT}}{\mathrm{AMT\_BALANCE}}$ |
| `cc_drawings_sum` | Tổng `AMT_DRAWINGS_CURRENT` |
| `cc_atm_drawings_ratio` | Trung bình $\frac{\mathrm{AMT\_DRAWINGS\_ATM\_CURRENT}}{\mathrm{AMT\_DRAWINGS\_CURRENT}}$ |

### 5.6 Nhóm `inst_*` (từ `installments_payments`)

| Feature | Công thức |
|---|---|
| `inst_count` | Số kỳ trả góp |
| `inst_prev_count` | Số `SK_ID_PREV` khác nhau |
| `inst_late_rate` | Trong các kỳ đã biết ngày trả (`DAYS_ENTRY_PAYMENT` không NaN): tỷ lệ $\mathrm{DAYS\_ENTRY\_PAYMENT} - \mathrm{DAYS\_INSTALMENT} > 0$ |
| `inst_days_late_max` / `inst_days_late_mean` | Max / trung bình $\mathrm{DAYS\_ENTRY\_PAYMENT} - \mathrm{DAYS\_INSTALMENT}$ |
| `inst_shortfall_rate` | Trong các kỳ đã biết ngày trả: tỷ lệ $\mathrm{shortfall} > 1$, với $\max(\mathrm{AMT\_INSTALMENT}-\mathrm{AMT\_PAYMENT},0)$ |
| `inst_shortfall_sum` | Tổng shortfall |
| `inst_payment_ratio_mean` | Trung bình $\frac{\mathrm{AMT\_PAYMENT}}{\mathrm{AMT\_INSTALMENT}}$ |
| `inst_early_rate` | Trong các kỳ đã biết ngày trả: tỷ lệ $\mathrm{late} < 0$ |

## 6. Cột bị loại khỏi feature (`X`)

`NON_FEATURE_COLUMNS` trong `engineering.py`: `SK_ID_CURR`, `TARGET`, `APP_MONTH`.

- `SK_ID_CURR`: chỉ dùng để join/định danh, không dự đoán.
- `TARGET`: nhãn, tuyệt đối không vào `X`; test `test_target_and_month_never_in_features` bảo vệ điều này.
- `APP_MONTH`: cột **chỉ có ở synthetic** dùng cho minh họa out-of-time/vintage; không có trong dữ liệu thật và không được dùng làm feature.
- Ngoài ra `feature_columns` tự tách numeric/categorical và loại các cột trên nếu còn sót.

## 7. Point-in-time (PIT), sentinel và cảnh báo leakage

- **PIT filter:** khi `pit_strict=True` (mặc định), `bureau_balance`, `POS_CASH_balance`, `credit_card_balance` chỉ giữ $\mathrm{MONTHS\_BALANCE} \le  0$. Các bảng `bureau`, `previous_application`, `installments_payments` được coi là lịch sử tại thời điểm nộp hồ sơ.
- **Không có application date thật:** Home Credit gốc không có ngày nộp hồ sơ, nên không thể split out-of-time thật hay backtest theo vintage trên dữ liệu thật. `APP_MONTH` của synthetic (0..19) chỉ để minh họa; monitoring báo `available: false` nếu không có cột này.
- **Sentinel phải xử lý trước khi tính toán:** `365243` ở `DAYS_EMPLOYED` biến thành NaN + cờ; `XNA` ở giới tính thành NaN. Không được để `365243` lọt vào ratio/trung bình.
- **Leakage đã biết từ upstream:** audit mã nguồn tham khảo (bản kiểm tra mã nguồn tham khảo (không kèm theo)) ghi nhận F-03: `bureau_data_python_code` tạo `default_flag = where(default_count > 0, 1, 0)` từ chính target rồi giữ `default_flag`, `default_count`, `bureau_risk_points`, `bureau_risk_band` trong `X` → leakage trực tiếp. Bản clean-room này **không** tạo các cột đó; aggregate chỉ dùng thông tin hành vi bureau có sẵn.
- **Các bẫy leakage khác cần tránh:** fit binning/WoE/imputer/scaler trên toàn bộ dữ liệu trước khi split (F-02, F-01 upstream); chọn feature trên toàn bộ dữ liệu; dùng `TARGET` để định nghĩa cờ/aggregate; dùng $\mathrm{MONTHS\_BALANCE} > 0$ (tương lai); tính threshold/calibration trên test.
- **Thiếu dữ liệu bảng con:** khách không có bản ghi bureau/POS/thẻ/installments nhận giá trị NaN cho tỷ lệ/trung bình và `0` cho cột count-like; điều này phản ánh "không có lịch sử", không phải lỗi join.
- **Tên cột động:** file báo cáo `reports/dataset_info.json`, `reports/data_audit.json` ghi số dòng/cột thực tế của từng bảng sau khi chạy; tài liệu này không cố định số dòng.
- **Ghi chú dịch nghĩa:** “bad” = $\mathrm{TARGET}=1$; “good” = $\mathrm{TARGET}=0$; “default” trong tài liệu là nhãn quan sát của bộ dữ liệu, không phải tuyên bố pháp lý về default.
