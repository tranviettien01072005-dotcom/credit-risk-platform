# Thuật ngữ (Glossary VI)

> **Ký hiệu.** $p$ là xác suất xảy ra biến cố. $B_b$ và $G_b$ là số hồ sơ xấu và tốt trong nhóm $b$, với tổng tương ứng $B$ và $G$. Thang điểm dùng hệ số $F$, độ lệch $O$, điểm gốc $S_0$ và tỷ lệ tốt trên xấu ban đầu $o_0$. Thời hạn $T$ tính bằng năm, thời điểm tổn thất $\tau$ tính bằng tháng.

Bảng thuật ngữ rủi ro tín dụng và mô hình hóa dùng trong dự án. Công thức phản ánh đúng quy ước code; các tham số cụ thể (LGD, EIR, ngưỡng...) là **giả định minh họa**, không phải chuẩn pháp lý.

## A. Rủi ro tín dụng và vốn

| Thuật ngữ | Giải thích tiếng Việt | Công thức / ghi chú |
|---|---|---|
| Default / Bad | Khách hàng vỡ nợ theo định nghĩa của bộ dữ liệu; trong Home Credit là `TARGET = 1` | Nhãn nhị phân quan sát; cửa sổ hiệu lực do bộ dữ liệu gốc quy định, dự án không tự định nghĩa lại |
| PD (Probability of Default) | Xác suất khách hàng vỡ nợ trong một khoảng thời gian (thường 12 tháng) | Xác suất trong `[0,1]`; đầu ra của mô hình phân loại; là xác suất có điều kiện theo thời hạn |
| LGD (Loss Given Default) | Tỷ lệ tổn thất trên dư nợ khi vỡ nợ | $\mathrm{LGD} = 1 - \mathrm{PV}(\mathrm{recoveries})/\mathrm{EAD}$, kẹp `[0,1]`; dự án dùng giả định theo loại hợp đồng (Cash 0.65, Revolving 0.75, mặc định 0.70) |
| Recovery rate | Tỷ lệ thu hồi được trên EAD | $1 - \mathrm{LGD}$; phụ thuộc thời gian thu hồi và chiết khấu dòng tiền thu hồi |
| EAD (Exposure at Default) | Dư nợ ước tính tại thời điểm vỡ nợ | $\mathrm{EAD} = \mathrm{drawn} + \mathrm{CCF} \cdot \mathrm{undrawn}$; trong báo cáo danh mục minh họa $\mathrm{EAD} = \max(\mathrm{AMT\_CREDIT}, 0)$ |
| CCF (Credit Conversion Factor) | Hệ số chuyển đổi hạn mức chưa dùng thành dư nợ khi vỡ nợ | $\mathrm{CCF} = (\mathrm{Drawn\_default} - \mathrm{Drawn\_before})/\mathrm{Undrawn\_before}$, kẹp `[0,1]`; giả định mặc định 0.40 |
| EL (Expected Loss) | Tổn thất kỳ vọng trong một khoảng thời gian | $\mathrm{EL} = \mathrm{PD} \cdot \mathrm{LGD} \cdot \mathrm{EAD}$ |
| ECL (Expected Credit Loss) | Dự phòng tổn thất tín dụng kỳ vọng theo hướng IFRS 9 | 12 tháng: $p\,\mathrm{LGD}\,\mathrm{EAD}\,(1+\mathrm{EIR})^{-\tau/12}$; lifetime theo hazard tháng và chiết khấu |
| IFRS 9 | Chuẩn mực kế toán về phân loại/đo lường tổn thất tín dụng kỳ vọng | Dự án chỉ mô phỏng rút gọn: staging, 12-month/lifetime ECL, không có forward-looking đầy đủ |
| Stage 1 / 2 / 3 | Ba giai đoạn IFRS 9 theo mức tăng rủi ro tín dụng | Stage 1: 12 tháng ECL; Stage 2 (SICR): lifetime ECL; Stage 3 (default/DPD > 90): $\mathrm{PD}=100\%$ ($\mathrm{LGD}\cdot\mathrm{EAD}$) |
| SICR (Significant Increase in Credit Risk) | Sự gia tăng đáng kể rủi ro tín dụng kể từ khi cấp khoản vay | Trong dự án: PD tăng tuyệt đối ≥ 0.05 hoặc tỷ lệ ≥ 2.0, hoặc DPD > 30 → Stage 2 (giả định minh họa) |
| DPD (Days Past Due) | Số ngày quá hạn trả nợ | DPD > 30 thường gắn với SICR; DPD > 90 thường gắn với default; dự án dùng ngưỡng 30/90 trong staging |
| Forward-looking | Yếu tố dự báo tương lai (vĩ mô, chu kỳ) đưa vào ECL/PD | Dự án **chưa** có kịch bản vĩ mô thật; stress odds multiplier chỉ là minh họa giả định |
| Hazard rate & discounting | Tỷ lệ vỡ nợ biên theo thời gian và chiết khấu dòng tiền | $h=1-(1-p_{12})^{1/12}$; xác suất default tháng `t` là $(1-h)^{t-1}h$; chiết khấu $(1+\mathrm{EIR})^{-t/12}$; $p_{\mathrm{life}}=1-(1-h)^{12T}$ |
| RWA (Risk-Weighted Assets) | Tài sản tính theo rủi ro | Standardised: $\mathrm{RWA} = \mathrm{risk\_weight} \cdot \mathrm{EAD}$; IRB: $\mathrm{RWA}/\mathrm{EAD} = 12.5 K$ |
| Capital requirement (K) | Tỷ lệ vốn tối thiểu cho rủi ro tín dụng | IRB retail-other rút gọn: $K = \max(\mathrm{LGD} \Phi (z) - \mathrm{PD} \mathrm{LGD}, 0)$, $z=\frac{\Phi^{-1}(p)+\sqrt R\,\Phi^{-1}(0.999)}{\sqrt{1-R}}$, $R = 0.03 k + 0.16 (1-k)$, $k=\frac{1-e^{-35p}}{1-e^{-35}}$, PD floor 0.0003 |
| IRB retail-other | Phương pháp nội bộ (Internal Ratings-Based) cho danh mục bán lẻ khác, bản rút gọn | Công thức correlation/risk weight rút gọn ở trên; không đầy đủ theo Basel |
| Standardised approach (SA) | Phương pháp chuẩn cho RWA, bản rút gọn theo grade | Risk weight A 0.50, B 0.75, C 1.00, D 1.00, E 1.50, F 1.50 (lựa chọn minh họa) |

## B. Scorecard và feature engineering

| Thuật ngữ | Giải thích tiếng Việt | Công thức / ghi chú |
|---|---|---|
| Scorecard | Thẻ điểm chấm điểm hồ sơ từ WoE và hồi quy logistic | $S=O+F\ln\frac{1-p}{p}$; $F=\mathrm{PDO}/\ln 2$; $O=S_0-F\ln o_0$ (Base 600, BaseOdds 50, PDO 20) |
| PDO (Points to Double the Odds) | Số điểm tăng thêm khi tỷ lệ odds tốt/xấu tăng gấp đôi | $F=\mathrm{PDO}/\ln 2$; PDO mặc định 20 |
| Binning | Chia biến liên tục thành các khoảng có ý nghĩa | Equal-width, equal-frequency, decision-tree, optimal (quy hoạch động tối đa IV, mặc định ≤ 8 bin, min share 0.05, monotonic) |
| WoE (Weight of Evidence) | Mức độ phân biệt good/bad của một bin | Quy ước dự án (risk-positive): $\mathrm{WoE}_b=\ln\frac{B_b/B}{G_b/G}$; smoothing 0.5 cho ô 0; bin lạ → 0.0 |
| IV (Information Value) | Tổng sức mạnh dự báo của một biến sau khi bin | $\mathrm{IV}=\sum_b (B_b/B-G_b/G)\,\mathrm{WoE}_b$; IV càng cao tín hiệu càng mạnh (không có ngưỡng cố định trong code) |
| Missing / RARE bin | Bin riêng cho giá trị thiếu và nhóm hiếm | CategoricalBinner gom category có tần suất < 0.01 vào `RARE`, thiếu vào `MISSING` |
| Reason code | Lý do chính làm giảm điểm/xác suất của một hồ sơ | Với scorecard: $\Delta P_{jb}=\max_k P_{jk}-P_{jb}$; với mô hình khác: top đóng góp SHAP dương |

## C. Đánh giá phân biệt, hiệu chuẩn và ổn định

| Thuật ngữ | Giải thích tiếng Việt | Công thức / ghi chú |
|---|---|---|
| ROC-AUC | Diện tích dưới đường cong ROC; xác suất xếp một bad rủi ro hơn một good chọn ngẫu nhiên | 0.5 = ngẫu nhiên, 1.0 = phân biệt hoàn hảo; dùng để chọn champion (trên validation) |
| PR-AUC | Diện tích dưới đường Precision–Recall; phù hợp dữ liệu mất cân bằng | Code dùng `average_precision` (scikit-learn) |
| Gini | Hệ số phân biệt chuẩn hóa từ AUC | $\mathrm{Gini} = 2 \mathrm{AUC} - 1$ |
| KS (Kolmogorov–Smirnov) | Khoảng cách lớn nhất giữa phân phối tích lũy bad và good | $\mathrm{KS}=\max_s\lvert F_{\rm bad}(s)-F_{\rm good}(s)\rvert$ (two-sample KS cho biến feature) |
| Lift / Gain / Decile | Đo hiệu quả xếp hạng theo decile hoặc top x% rủi ro | Decile 1 rủi ro nhất; `Lift = bad_rate_decile / bad_rate_tổng`; $\mathrm{Gain}(x)=B_{\mathrm{top}\,x}/B$ |
| Brier score | Sai số bình phương trung bình giữa xác suất dự báo và nhãn | $\mathrm{Brier}=\frac1N\sum_i(p_i-y_i)^2$; càng nhỏ càng tốt; đánh giá cả discrimination lẫn calibration |
| Log-loss | Entropy chéo / negative log-likelihood của xác suất dự báo | $-\mathrm{mean}(y \ln p + (1-y) \ln(1-p))$; xác suất được kẹp $[1e-6, 1-1e-6]$ |
| ECE (Expected Calibration Error) | Sai lệch hiệu chuẩn trung bình có trọng số theo bin | $\mathrm{ECE}=\sum_b\frac{n_b}{N}\lvert\bar y_b-\bar p_b\rvert$; 10 bin phân vị |
| Calibration curve | Đường cong so sánh xác suất dự báo trung bình với tỷ lệ bad thực tế theo bin | 10 bin phân vị; đường chéo = hiệu chuẩn hoàn hảo |
| Calibration intercept / slope | Độ lệch hệ thống và độ dốc hiệu chuẩn | Hồi quy logistic $\operatorname{logit}P(Y=1\mid p)=a + b \mathrm{logit}(p)$; lý tưởng $a = 0, b = 1$ |
| CITL (Calibration-in-the-large) | Độ lệch giữa tỷ lệ bad quan sát và dự báo trung bình | $\mathrm{logit}(\mathrm{mean} y) - \mathrm{logit}(\mathrm{mean} p)$; lý tưởng = 0 |
| Sigmoid / Isotonic calibration | Hiệu chỉnh xác suất sau mô hình | Sigmoid (Platt) logistic trên `logit(p)` (`alpha=1e-6`); isotonic regression clipping `[0,1]`; học trên phần train dành riêng cho hiệu chuẩn |
| PSI (Population Stability Index) | Mức dịch chuyển phân phối giữa tập tham chiếu và tập so sánh | Bin theo phân vị expected, eps 1e-6; band tham khảo: $< 0.10$ ổn định, $< 0.25$ theo dõi, còn lại "shift" (quy tắc kinh nghiệm, không phải quy định) |
| CSI (Characteristic Stability Index) | PSI áp dụng cho từng feature | Tính PSI cho từng feature giữa train và test/monitoring |
| KS drift | Mức thay đổi phân phối feature qua kiểm định KS | Dùng trong monitoring cùng PSI/CSI |
| Bootstrap CI | Khoảng tin cậy bằng cách lấy mẫu lại có hoàn lại | Percentile CI (mặc định 1000 lần, seed 42); paired bootstrap cho khác biệt AUC, p hai phía |
| DeLong test | Kiểm định so sánh hai ROC-AUC trên cùng mẫu, không giả định phân phối | Implement midrank (Sun & Xu 2014), z hai phía |
| McNemar test | Kiểm định khác biệt giữa hai mô hình trên cùng mẫu tại một ngưỡng | Mặc định hiệu chỉnh liên tục: $\frac{(\lvert b-c\rvert-1)^2}{b+c}$ cho bảng đối xứng |
| Wilson score interval | Khoảng tin cậy cho tỷ lệ nhị phân, ổn định hơn Wald khi mẫu nhỏ | 95%, $z = 1.95996\ldots$; khi $k=0$ cận dưới ép về 0 |
| VIF (Variance Inflation Factor) | Mức phóng đại phương sai do đa cộng tuyến | Hồi quy từng feature theo các feature khác **có intercept**; $\mathrm{VIF}_j=\frac{1}{1-R_j^2}$; lọc ngưỡng 10 (loại lặp) |
| BH-FDR (Benjamini–Hochberg) | Kiểm soát tỷ lệ phát hiện sai khi kiểm định nhiều giả thuyết | `q_(i) = min_{k≥i}(p_(k)·m/k)`; cờ ý nghĩa khi $q < 0.05$; NaN giữ NaN |
| Mann-Whitney U / Chi-square | Kiểm định đơn biến cho biến liên tục (U, rank-biserial) và biến phân loại (chi-square không hiệu chỉnh, Cramér's V) | Dùng trong `univariate_screen`; missing là category riêng cho biến phân loại |

## D. Giải thích mô hình và công bằng

| Thuật ngữ | Giải thích tiếng Việt | Công thức / ghi chú |
|---|---|---|
| SHAP (SHapley Additive exPlanations) | Phân bổ đóng góp của từng feature vào dự đoán của mô hình theo lý thuyết Shapley | TreeExplainer cho mô hình cây/CatBoost; LinearExplainer cho logreg/woe_logreg; đơn vị log-odds lớp dương; không phải quan hệ nhân quả |
| PDP (Partial Dependence Plot) | Đồ thị ảnh hưởng biên của một feature lên dự đoán trung bình | Lưới 20 phân vị; thay giá trị feature, giữ nguyên feature khác; bỏ qua tương quan giữa các feature |
| Permutation importance | Mức giảm hiệu năng khi xáo trộn ngẫu nhiên một feature | Scoring ROC-AUC, mặc định 5 lần lặp; analyze dùng 3 lần trên 600 dòng test đầu; có thể đánh lừa khi feature tương quan |
| Fairness / Disparate impact | Đánh giá chênh lệch kết quả giữa các nhóm thuộc tính bảo vệ | Code đo theo `CODE_GENDER` và `AGE_BAND`; $\mathrm{DI}_g=a_g/\max_h a_h$, cảnh báo nếu $< 0.8$ (four-fifths rule of thumb) |
| Human-in-the-loop | Con người rà soát/phê duyệt trước khi quyết định thực tế | Bắt buộc với quyết định tín dụng; model/SHAP/scorecard chỉ hỗ trợ, không thay thế trách nhiệm con người |
| Champion / Challenger | Mô hình đang phục vụ so với mô hình ứng viên mới | Registry lưu role; champion chọn theo validation ROC-AUC; `promote` so AUC với champion hiện tại và ghi audit log |
