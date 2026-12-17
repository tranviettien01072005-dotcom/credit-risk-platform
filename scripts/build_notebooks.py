"""Tạo 6 notebook học tập (tiếng Việt) cho Credit Risk Intelligence Platform.

Chạy:  python scripts/build_notebooks.py
Sau đó thực thi: python scripts/build_notebooks.py --execute
Notebook dùng dữ liệu synthetic nhỏ (1.200 dòng train / 300 dòng test) trong `.nb_work/` để chạy nhanh,
không ghi đè `reports/` của pipeline chính.
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = '''from pathlib import Path
import os
os.environ['OMP_NUM_THREADS'] = '1'
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams.update({"figure.figsize": (8, 3.6), "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlelocation": "left",
                     "axes.titleweight": "bold", "axes.titlepad": 14})
pd.set_option("display.max_columns", 40)
pd.set_option("display.width", 180)

from crip.config import Settings, RunConfig

ID = "{nb_id}"
NB = Path(".nb_work") / ID
settings = Settings(
    data_source="synthetic", seed=42, synthetic_rows=1200, synthetic_test_rows=300,
    raw_dir=NB / "raw", processed_dir=NB / "processed",
    artifacts_dir=NB / ("artifacts_" + ID), reports_dir=NB / ("reports_" + ID),
    n_splits=3, n_jobs=2, optuna_trials=1, optuna_timeout=2,
)
print("data dir:", settings.processed_dir, "| reports:", settings.reports_dir)
'''


def nb(nb_id: str, cells: list[tuple[str, str]]) -> nbf.NotebookNode:
    out = nbf.v4.new_notebook()
    meta = {"kernelspec": {"display_name": "crip (.venv)", "language": "python", "name": "python3"},
            "language_info": {"name": "python"}}
    out.metadata.update(meta)
    first = True
    for kind, src in cells:
        src = src.strip("\n")
        if kind == "md":
            out.cells.append(nbf.v4.new_markdown_cell(src))
        else:
            if first:
                src = SETUP.replace("{nb_id}", nb_id) + "\n" + src
                first = False
            out.cells.append(nbf.v4.new_code_cell(src))
    return out


GENERAL_FOOTER = """
> **Lưu ý dữ liệu:** mọi con số trong notebook này đến từ dữ liệu **synthetic** (mô phỏng theo schema Home Credit),
> không phải kết quả tín dụng thực tế. Chúng chỉ kiểm chứng công thức và pipeline.
"""

# ---------------------------------------------------------------------------------------------
NB1 = [
("md", """
# 01 · Data Quality, Làm sạch & Thống kê mô tả (EDA)

**Mục tiêu:** hiểu 8 bảng Home Credit, kiểm tra PIT (point-in-time), xử lý giá trị đặc biệt,
trạm kiểm định chất lượng dữ liệu (`run_audit`), và các kiểm định thống kê đơn biến
(Mann–Whitney U, KS, chi-square, BH-FDR).

**Ký hiệu:** $y \\in \\{0,1\\}$ với $y=1$ là trường hợp có khó khăn thanh toán trong mô phỏng (`TARGET`). Với mỗi biến số $X$:
- Mann–Whitney U kiểm định $H_0$: phân phối của nhóm bad và good giống nhau (xếp hạng).
- Effect size rank-biserial: $r = \\frac{2U}{n_1 n_0} - 1$ (dấu cho biết hướng).
- KS: $D = \\sup_x |F_1(x) - F_0(x)|$ — khoảng cách lớn nhất giữa hai CDF.
- BH-FDR: sắp xếp $p_{(1)} \\le \\dots \\le p_{(m)}$, ngưỡng $\\frac{k}{m}\\alpha$; trả về $q$-value.
"""),
("code", """
from crip.data.io import get_dataset
from crip.data import schema as S

tables, info = get_dataset(settings)
print("source:", info.source, "| synthetic:", info.synthetic, "| fingerprint:", info.fingerprint)
pd.DataFrame(info.tables).T.rename(columns={"rows": "rows", "cols": "cols"})
"""),
("md", """
## 1.1. 8 bảng và grain của chúng

| Bảng | Grain (1 dòng) | Khóa |
|---|---|---|
| `application_train` | 1 hồ sơ vay | `SK_ID_CURR` |
| `application_test` | 1 hồ sơ vay | `SK_ID_CURR` |
| `bureau` | 1 khoản tín dụng tại tổ chức khác | `SK_ID_BUREAU` |
| `bureau_balance` | 1 tháng của khoản bureau | `SK_ID_BUREAU` + `MONTHS_BALANCE` |
| `previous_application` | 1 đơn vay cũ tại Home Credit | `SK_ID_PREV` |
| `POS_CASH_balance` | 1 tháng của hợp đồng POS/Cash | `SK_ID_PREV` + `MONTHS_BALANCE` |
| `credit_card_balance` | 1 tháng của thẻ tín dụng | `SK_ID_PREV` + `MONTHS_BALANCE` |
| `installments_payments` | 1 kỳ thanh toán | `SK_ID_PREV` + `NUM_INSTALMENT_NUMBER` |
"""),
("code", """
for name, df in tables.items():
    print(f"{name:22s} shape={df.shape}")
app = tables[S.APPLICATION_TRAIN]
print("\\nTỷ lệ vỡ nợ (TARGET=1):", round(float(app[S.TARGET].mean()), 4))
print("Số dòng test:", len(tables[S.APPLICATION_TEST]))
"""),
("md", """
## 1.2. Giá trị đặc biệt (sentinel) & missing

- `DAYS_EMPLOYED == 365243` là sentinel "không rõ/nghỉ hưu" → thay bằng `NaN` và thêm cờ nhị phân.
- `CODE_GENDER == "XNA"` → `NaN`.
- `DAYS_BIRTH` âm → đổi thành `AGE_YEARS = -DAYS_BIRTH / 365.25`.

Kiểm tra trên bảng gốc:
"""),
("code", """
print("DAYS_EMPLOYED == 365243:", int((app["DAYS_EMPLOYED"] == 365243).sum()), "dòng")
print("CODE_GENDER == 'XNA':", int((app["CODE_GENDER"] == "XNA").sum()), "dòng")
print("\\nTop 12 cột thiếu dữ liệu (application_train):")
miss = app.isna().mean().sort_values(ascending=False).head(12)
display(pd.DataFrame({"missing_rate": miss.round(4)}))
miss[miss > 0].sort_values().plot.barh(color="#156f78", title="Tỷ lệ thiếu theo biến", xlabel="Tỷ lệ")
plt.show()
"""),
("md", """
## 1.3. Point-in-time (PIT) nghiêm ngặt

Home Credit **không có ngày nộp đơn**. Với `pit_strict=True`, các bảng theo tháng chỉ giữ
`MONTHS_BALANCE <= 0` (tại hoặc trước thời điểm chấm điểm), tránh dùng thông tin tương lai.
Với dữ liệu tổng hợp, `APP_MONTH` (0..19) được thêm để mô phỏng kiểm định out-of-time.
"""),
("code", """
from crip.data.aggregate import build_aggregates
bb = tables["bureau_balance"]
print("bureau_balance tổng:", len(bb), "| MONTHS_BALANCE<=0:", int((bb["MONTHS_BALANCE"] <= 0).sum()))
print("bureau_balance >0 (bị loại):", int((bb["MONTHS_BALANCE"] > 0).sum()))
print("APP_MONTH có trong application_train (chỉ synthetic):", "APP_MONTH" in app.columns)
"""),
("code", """
agg = build_aggregates(tables, settings)
print("Bảng aggregate:", agg.shape)
print("Nhóm cột:", sorted({c.split("_")[0] for c in agg.columns if "_" in c})[:15])
print("Ví dụ cột:", [c for c in agg.columns if c.startswith("bureau_")][:8], "...")
print("Mỗi SK_ID_CURR có đúng 1 dòng:", agg.index.is_unique)
"""),
("md", """
## 1.4. Data audit tự động

`run_audit` kiểm tra: khóa duy nhất, tỷ lệ thiếu, miền giá trị, quan hệ khóa ngoại,
sentinel, target 0/1, PIT. Kết quả gồm PASS / WARN / FAIL.
"""),
("code", """
from crip.data.validate import run_audit

audit = run_audit(tables, settings, source=info.source)
print("Tóm tắt:", audit["summary"])
print("Target:", audit["target"])
checks = pd.DataFrame(audit["checks"])
display(checks[["id", "table", "check", "status", "detail"]].head(15))
"""),
("code", """
# Có bao nhiêu check FAIL? (synthetic có thể có WARN do cấu trúc mô phỏng)
print(checks["status"].value_counts().to_dict())
"""),
("md", """
## 1.5. EDA: phân phối và tỷ lệ bad theo nhóm

Ta dùng `prepare(settings)` để có ma trận đặc trưng đã kỹ nghệ hóa + split stratified.
Với mỗi bin (chia theo decile), so sánh tỷ lệ bad của nhóm.
"""),
("code", """
from crip.pipelines.prepare import prepare

data = prepare(settings)
sp = data.split
print(data.info.source, "| X:", data.X.shape, "| numeric:", len(data.numeric), "| categorical:", len(data.categorical))
print(sp.summary(data.y))
"""),
("code", """
Xtr, ytr = data.X.iloc[sp.train_idx].reset_index(drop=True), data.y[sp.train_idx]

def bad_rate_by_bin(x, y, q=10):
    edges = np.unique(np.quantile(x[np.isfinite(x)], np.linspace(0, 1, q + 1)))
    idx = np.clip(np.searchsorted(edges[1:-1], x, side="right"), 0, len(edges) - 2)
    t = pd.DataFrame({"bin": idx[np.isfinite(x)], "y": y[np.isfinite(x)]}).groupby("bin")["y"].agg(n="size", bad="sum")
    t["bad_rate"] = (t["bad"] / t["n"]).round(4)
    return t

for col in ["EXT_SOURCE_2", "EXT_MEAN", "CREDIT_TO_INCOME" if "CREDIT_TO_INCOME" in Xtr else "AMT_CREDIT"]:
    print(f"\\n--- {col} ---")
    display(bad_rate_by_bin(Xtr[col].to_numpy(float), ytr))
"""),
("code", """
rate = pd.DataFrame({"y": ytr, "education": Xtr["NAME_EDUCATION_TYPE"].astype("string").fillna("MISSING")})
display(rate.groupby("education")["y"].agg(n="size", bad="sum", bad_rate="mean").sort_values("bad_rate", ascending=False).round(4))
"""),
("md", """
## 1.6. Kiểm định thống kê đơn biến

Ví dụ với `EXT_SOURCE_2` (số) và `CODE_GENDER` (phân loại):
"""),
("code", """
from crip.features import stats_tests as st

s = pd.to_numeric(Xtr["EXT_SOURCE_2"], errors="coerce")
mw = st.mann_whitney(s, ytr); ks = st.ks_two_sample(s, ytr)
print("Mann-Whitney:", {k: round(v, 4) if isinstance(v, float) else v for k, v in mw.items()})
print("KS          :", {k: round(v, 4) if isinstance(v, float) else v for k, v in ks.items()})
print("Chi-square CODE_GENDER:", {k: round(v, 4) if isinstance(v, float) else v for k, v in st.chi2_test(Xtr["CODE_GENDER"], ytr).items()})
"""),
("md", """
### Công thức kiểm chứng tay (worked example)

Giả sử bin có 100 hồ sơ: 20 bad, 80 good; toàn bộ mẫu có 1.000 bad / 9.000 good.
$$WoE = \\ln\\frac{20/1000}{80/9000} = \\ln\\frac{0.02}{0.00889} = \\ln(2.25) \\approx 0.8109$$
$$IV_{bin} = \\left(\\frac{20}{1000} - \\frac{80}{9000}\\right) WoE \\approx (0.01111)(0.8109) \\approx 0.00901$$
WoE dương ⇒ bin rủi ro **cao hơn** trung bình. Ta sẽ kiểm chứng bằng code ở notebook 02.
"""),
("md", """
## 1.7. Bài kiểm tra phỏng vấn

1. **Vì sao PIT quan trọng?** Dùng thông tin sau thời điểm cấp khoản (vd `MONTHS_BALANCE > 0`) là leakage → AUC đẹp giả tạo, sụp khi vận hành.
2. **Vì sao dùng Mann–Whitney thay vì t-test?** TARGET nhị phân + nhiều biến lệch mạnh/outlier; MWU không giả định phân phối chuẩn.
3. **KS nói gì?** Khoảng cách lớn nhất giữa CDF good và bad; thường dùng KS ≥ 0.3 là tín hiệu phân biệt tốt (rule of thumb).
4. **Vì sao BH-FDR thay vì lọc từng p-value?** Kiểm định 150+ biến → nhiều dương tính giả; BH kiểm soát tỷ lệ phát hiện sai kỳ vọng.
5. **Sentinel `DAYS_EMPLOYED=365243` xử lý sao?** Chuyển `NaN` + thêm cờ `DAYS_EMPLOYED_SPECIAL_FLAG` (giữ thông tin "nghỉ hưu/không rõ").
"""),
]

# ---------------------------------------------------------------------------------------------
NB2 = [
("md", """
# 02 · Feature Engineering, Binning tối ưu & WoE/IV

**Mục tiêu:** tạo đặc trưng từ bảng hồ sơ + bảng quan hệ, chia bin số, tính WoE/IV,
và trực quan hóa quan hệ phi tuyến giữa biến và rủi ro.

**Quy ước WoE "rủi ro dương"** (dùng xuyên suốt dự án):
$$WoE_b = \\ln\\frac{Bad_b/Bad_T}{Good_b/Good_T}, \\qquad IV = \\sum_b \\left(\\frac{Bad_b}{Bad_T} - \\frac{Good_b}{Good_T}\\right) WoE_b \\ge 0$$
$\\Rightarrow$ WoE tăng nghĩa là rủi ro tăng; hệ số logistic dương làm tăng PD.
Ô bằng 0 được làm trơn bằng `smoothing = 0.5` để tránh $\\ln 0$.
"""),
("md", "## 2.1. Đặc trưng kỹ nghệ hóa từ bảng hồ sơ"),
("code", """
from crip.data.io import get_dataset
from crip.data import schema as S
from crip.features import engineering as fe

tables, info = get_dataset(settings)
app = tables[S.APPLICATION_TRAIN]
eng = fe.add_application_features(fe.clean_application(app))
new_cols = [c for c in eng.columns if c not in app.columns]
print("Số đặc trưng mới:", len(new_cols))
eng[["SK_ID_CURR", "AGE_YEARS", "EMPLOYED_YEARS", "EXT_MEAN", "EXT_AVAILABLE_COUNT", "DAYS_EMPLOYED_SPECIAL_FLAG"]].head()
"""),
("md", """
Các nhóm đặc trưng chính:
- **Tuổi/kinh nghiệm làm việc:** `AGE_YEARS = -DAYS_BIRTH/365.25`, `EMPLOYED_YEARS = -DAYS_EMPLOYED/365.25`, `EMPLOYMENT_TO_AGE`.
- **Thu nhập & quy mô hộ:** `INCOME_PER_FAMILY_MEMBER`, `CHILDREN_RATIO`, `CREDIT_TO_INCOME`, `ANNUITY_TO_INCOME`, `CREDIT_TERM = AMT_CREDIT / AMT_ANNUITY`.
- **Điểm ngoài (external scores):** `EXT_MEAN`, `EXT_MIN`, `EXT_MAX`, `EXT_STD`, `EXT_AVAILABLE_COUNT`, tích cặp `EXT_i_X_j`.
- **Giấy tờ & tra cứu:** `DOCS_PROVIDED_COUNT`, `BUREAU_ENQUIRIES_SUM/MAX`.
- **Từ bảng quan hệ:** `bureau_*`, `bb_*`, `prev_*`, `pos_*`, `cc_*`, `inst_*` (tổng/hợp đồng/tháng).

> **Chống leakage:** binner/WoE và mọi tham số chuẩn hóa **chỉ fit trên train** (hoặc fold train khi CV).
"""),
("md", """
## 2.2. So sánh các phương pháp chia bin

Với `EXT_SOURCE_2` (bỏ NaN), so sánh:
- Equal-width: chia đều khoảng giá trị.
- Equal-frequency: chia đều số quan sát theo phân vị.
- Decision tree (cây độ sâu giới hạn trên biến để dự đoán target).
- **Optimal binning (DP):** chọn ranh giới tối đa hóa tổng IV của bin, kèm ràng buộc
  đơn điệu (`monotonic="auto"`), tỷ lệ bin tối thiểu `min_bin_share`.
"""),
("code", """
from crip.pipelines.prepare import prepare
from crip.features import binning

data = prepare(settings)
sp = data.split
Xtr, ytr = data.X.iloc[sp.train_idx].reset_index(drop=True), data.y[sp.train_idx]
x = pd.to_numeric(Xtr["EXT_SOURCE_2"], errors="coerce")
y = np.asarray(ytr)

rows = []
for name, b in [
    ("equal_width", binning.EqualWidthBinner(n_bins=8)),
    ("equal_freq", binning.EqualFrequencyBinner(n_bins=8)),
    ("tree", binning.DecisionTreeBinner(max_bins=8, seed=42)),
    ("optimal", binning.OptimalBinner(max_bins=8, min_bin_share=0.05)),
]:
    b = b.fit(x, y)
    labels = b.transform(x)
    from crip.features.woe import woe_table
    tbl, iv = woe_table(labels, y, smoothing=0.5)
    rows.append({"method": name, "n_bins": len(tbl), "iv": iv})
display(pd.DataFrame(rows).round(4).sort_values("iv", ascending=False))
"""),
("code", """
ob = binning.OptimalBinner(max_bins=8, min_bin_share=0.05, monotonic="auto")
ob = ob.fit(x, y)
res = ob.result_
print("Biên bin (edges):", np.round(ob.edges_, 3))
print("Đơn điệu thực thi:", res.monotonic_enforced, "| hướng:", res.monotonic, "| IV =", round(res.iv, 4))
display(res.bin_stats.round(4))
bins, _ = woe_table(ob.transform(x), y)
bins.sort_values("bin").plot.bar(x="bin", y="woe", color="#156f78", legend=False,
                                 title="WoE theo nhóm điểm EXT_SOURCE_2", rot=0)
plt.axhline(0, color="#465061", linewidth=1)
plt.show()
"""),
("md", """
**Giải thích bảng bin tối ưu:** mỗi dòng là một khoảng giá trị `EXT_SOURCE_2`; `bad_rate` giảm dần khi điểm ngoài tăng
(rủi ro giảm) ⇒ WoE giảm dần. Ràng buộc đơn điệu giúp scorecard có ý nghĩa kinh doanh và ổn định khi gán điểm.

### Kiểm chứng công thức WoE/IV bằng tay
"""),
("code", """
from crip.features.woe import woe_table

# Ví dụ nhỏ: bin A có 8 good/2 bad; bin B có 2 good/8 bad (tổng 10 good, 10 bad)
labels = pd.Series(["A"] * 10 + ["B"] * 10)
y_toy = np.array([0] * 8 + [1] * 2 + [0] * 2 + [1] * 8)
tbl, iv = woe_table(labels, y_toy, smoothing=0.5)
print(tbl.round(4))
print("IV tổng =", round(iv, 4))
# kiểm tra tay: bin A WoE = ln((2/10)/(8/10)) = ln(0.25) = -1.3863
#               bin B WoE = ln((8/10)/(2/10)) = ln(4) = +1.3863
#               IV = (0.2-0.8)*(-1.3863) + (0.8-0.2)*(1.3863) = 1.6636
assert np.isclose(tbl.loc[tbl["bin"] == "B", "woe"].iloc[0], np.log(4), atol=1e-6)
assert np.isclose(iv, 2 * 0.6 * np.log(4), atol=1e-6)
print("✓ khớp công thức tay:", round(2 * 0.6 * np.log(4), 4))
"""),
("md", """
## 2.3. WoEEncoder trên nhiều biến (fit train → transform validation/test)

Thuộc tính sau khi fit: `iv()` (Series IV giảm dần), `tables_` (bảng bin/WoE/IV từng biến),
`binners_`, `maps_`. Bin không thấy khi fit hoặc giá trị thiếu mới → WoE = 0.0 (trung tính).
"""),
("code", """
from crip.features.woe import WoEEncoder

feat_cols = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3", "EXT_MEAN", "AMT_CREDIT", "AGE_YEARS"]
Xva = data.X.iloc[sp.val_idx].reset_index(drop=True)
enc = WoEEncoder(binner="optimal", max_bins=8, min_share=0.05, smoothing=0.5, seed=42, columns=feat_cols)
enc.fit(Xtr[feat_cols], ytr)
iv_series = enc.iv()
print(iv_series.round(4))
W_tr, W_va = enc.transform(Xtr[feat_cols]), enc.transform(Xva[feat_cols])
print("WoE train shape:", W_tr.shape, "| WoE val shape:", W_va.shape, "| NaN?", int(W_va.isna().sum().sum()))
display(enc.tables_["EXT_SOURCE_2"].round(4))

# Giá trị mới (unseen) → 0.0
unseen = pd.DataFrame([{c: np.nan for c in feat_cols}])
print("Unseen/missing → WoE:", enc.transform(unseen).to_dict(orient="records"))
"""),
("md", """
### Diễn giải IV (rule of thumb — Siddiqi)

| IV | Ý nghĩa |
|---|---|
| < 0.02 | gần như không có sức phân biệt |
| 0.02 – 0.1 | yếu |
| 0.1 – 0.3 | trung bình |
| 0.3 – 0.5 | mạnh |
| > 0.5 | rất mạnh — **cần kiểm tra leakage/overfit** |

IV cao bất thường trên biến dẫn xuất từ target là dấu hiệu leakage, không phải "phát hiện vàng".
"""),
("md", """
## 2.4. Sàng lọc đặc trưng đa phương pháp

- **Mutual information** (bắt phi tuyến), **L1 logistic** (nén hệ số về 0), **VIF** (đa cộng tuyến),
  **correlation filter** (|r| > 0.9), **univariate screen** (MWU/KS/chi² + BH-FDR).
"""),
("code", """
from crip.features import selection

from crip.features import stats_tests as st
screen = st.univariate_screen(Xtr, ytr)
mi = selection.mutual_information(Xtr, ytr, seed=42)
l1 = selection.l1_selection(Xtr, ytr, alpha=0.02, seed=42)
# Giới hạn VIF ở 20 biến số có q-value thấp nhất để minh họa.
subset = screen.loc[screen.kind == "numeric", "feature"].head(20)
vif = st.vif_table(Xtr[subset])

top = screen.head(10)[["feature", "kind", "test", "p_value", "q_value_bh", "effect_size", "significant_5pct"]].copy()
top["mi"] = top["feature"].map(mi).round(5)
top["l1"] = top["feature"].map(l1).round(4)
top["vif"] = top["feature"].map(vif.set_index("feature")["vif"]).round(2)
display(top.round(4))
print("Bị loại do |r|>0.9 (tham khảo):", selection.correlation_filter(Xtr, threshold=0.9)[:10], "...")
"""),
("md", """
## 2.5. Bài kiểm tra phỏng vấn

1. **Vì sao IV luôn ≥ 0?** Với mỗi bin, $(p_b - q_b)$ và $\\ln(p_b/q_b)$ cùng dấu (p, q là tỷ trọng bad/good), nên tổng không âm.
2. **Vì sao chọn WoE thay vì raw feature trong scorecard?** WoE biến quan hệ phi tuyến thành tuyến tính theo log-odds; mỗi bin có điểm số rõ ràng, dễ giải thích, xử lý missing như một bin.
3. **Rủi ro của optimal binning?** Overfit ranh giới trên mẫu nhỏ → luôn fit trên train, kiểm tra trên validation, giới hạn số bin, ràng buộc đơn điệu, `min_bin_share`.
4. **IV > 0.5 có tốt không?** Không hẳn — thường là dấu hiệu biến "ăn" target hoặc phân phối quá mịn/overfit; kiểm tra stability (PSI) giữa train/val.
5. **Vì sao cần cả L1/MI bên cạnh IV?** IV đánh giá từng biến với binning; MI đo phụ thuộc từng biến, L1 ước lượng đồng thời nhiều hệ số; VIF xử lý đa cộng tuyến; BH-FDR xử lý so sánh bội.
"""),
]

# ---------------------------------------------------------------------------------------------
NB3 = [
("md", """
# 03 · Chọn lọc biến, Kiểm định leakage & Ablation theo nhóm bảng

**Mục tiêu:** chia train/validation/test stratified đúng chuẩn, sàng lọc biến **chỉ trên train**,
cảnh báo leakage bằng thí nghiệm có kiểm soát, và đo đóng góp của từng bảng quan hệ qua ablation.

**Giao thức split:**
1. Tách **test** (20%) đầu tiên — chỉ dùng ở bước xác nhận cuối, không fit gì.
2. Tách **validation** (20% phần còn lại) — chọn mô hình, threshold, calibration, ablation.
3. **Train** (~64%) — fit model; CV K-fold chỉ lồng bên trong train.
"""),
("code", """
from crip.pipelines.prepare import prepare

data = prepare(settings)
sp = data.split
print("split:", sp.summary(data.y))
print("train:", len(sp.train_idx), "| val:", len(sp.val_idx), "| test:", len(sp.test_idx), "| folds:", len(sp.folds))
# Kiểm tra rò rỉ chỉ số: ba tập rời nhau
assert len(set(sp.train_idx) & set(sp.val_idx)) == 0
assert len(set(sp.train_idx) & set(sp.test_idx)) == 0
assert len(set(sp.val_idx) & set(sp.test_idx)) == 0
print("✓ train/val/test rời nhau")
"""),
("md", """
## 3.1. Sàng lọc đơn biến trên TRAIN

Mỗi biến nhận: p-value, q-value BH, effect size, KS, tương quan Pearson, MI, |hệ số L1|, VIF.
Sắp xếp theo `q_value_bh` tăng dần (p-value đã hiệu chỉnh so sánh bội).
"""),
("code", """
from crip.features import stats_tests as st, selection

Xtr, ytr = data.X.iloc[sp.train_idx].reset_index(drop=True), data.y[sp.train_idx]
Xva, yva = data.X.iloc[sp.val_idx].reset_index(drop=True), data.y[sp.val_idx]
Xte, yte = data.X.iloc[sp.test_idx].reset_index(drop=True), data.y[sp.test_idx]

screen = st.univariate_screen(Xtr, ytr)
screen["mi"] = screen["feature"].map(selection.mutual_information(Xtr, ytr, seed=42))
screen["l1"] = screen["feature"].map(selection.l1_selection(Xtr, ytr, alpha=0.02, seed=42))
# Giới hạn VIF ở 20 biến số có q-value thấp nhất để minh họa.
subset = screen.loc[screen.kind == "numeric", "feature"].head(20)
vif = st.vif_table(Xtr[subset])
screen["vif"] = screen["feature"].map(vif.set_index("feature")["vif"])
print("Tổng biến:", len(screen), "| significant BH 5%:", int(screen["significant_5pct"].sum()))
display(screen.head(12)[["feature", "kind", "test", "p_value", "q_value_bh", "effect_size", "ks_stat", "mi", "l1", "vif", "missing_rate"]].round(4))
"""),
("code", """
# Đa cộng tuyến: các cặp có VIF cao (nếu có)
hi = vif[vif["vif"] > 10].sort_values("vif", ascending=False)
print("Số biến VIF > 10:", len(hi))
display(hi.head(8).round(2))
"""),
("md", """
## 3.2. Thí nghiệm cảnh báo leakage (giáo dục)

Giả sử ai đó thêm cột `LEAK = y` (target) vào X. Mô hình sẽ đạt AUC ≈ 1 trên mọi tập.
Loại cột TARGET theo tên chưa đủ để phát hiện bản sao đổi tên. Cần kiểm tra nguồn gốc và thời điểm ghi nhận từng biến.
"""),
("code", """
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def _auc(cols_tr, cols_va, add_leak=False):
    A = Xtr[cols_tr].copy(); B = Xva[cols_va].copy()
    if add_leak:
        A["LEAK"] = ytr; B["LEAK"] = yva
    imp = SimpleImputer(strategy="median"); sc = StandardScaler()
    clf = LogisticRegression(max_iter=2000, alpha=1e-4)
    clf.fit(sc.fit_transform(imp.fit_transform(A)), ytr)
    return roc_auc_score(yva, clf.predict_proba(sc.transform(imp.transform(B)))[:, 1])

clean_cols = ["EXT_SOURCE_2", "EXT_SOURCE_3", "AMT_CREDIT", "AGE_YEARS"]
print("AUC validation (đặc trưng sạch):", round(_auc(clean_cols, clean_cols, add_leak=False), 4))
print("AUC validation (thêm cột LEAK=y):", round(_auc(clean_cols, clean_cols, add_leak=True), 4))
print("→ AUC ~1.0 là cờ đỏ leakage; tuyệt đối không đưa biến dẫn xuất từ TARGET vào mô hình.")
"""),
("md", """
## 3.3. Ablation: đóng góp của từng bảng quan hệ

Quy trình: bắt đầu từ nhóm `application`, lần lượt cộng thêm từng bảng
(`bureau` → `bureau_balance` → `previous` → `POS_CASH` → `credit_card` → `installments`),
fit **logreg** (tuyến tính) và **LightGBM** (phi tuyến) với siêu tham số cố định,
đánh giá **ROC-AUC trên validation** sau mỗi bước.

$$\\Delta AUC_{g} = AUC(S_{g}) - AUC(S_{g-1})$$
"""),
("code", """
from crip.pipelines.analyze import ablation_study, _group_ablation_columns

groups = _group_ablation_columns(list(data.X.columns))
print({k: len(v) for k, v in groups.items()})
"""),
("code", """
from pathlib import Path

rep = Path(settings.reports_dir); rep.mkdir(parents=True, exist_ok=True)
abl = ablation_study(data, settings, rep)
piv = abl.pivot_table(index=["step", "group_added", "n_features"], columns="model", values="val_roc_auc").reset_index()
piv["delta_logreg"] = piv["logreg"].diff().round(4)
piv["delta_lightgbm"] = piv["lightgbm"].diff().round(4)
display(piv.round(4))
piv.plot(x="group_added", y=["logreg", "lightgbm"], marker="o", rot=30,
         title="AUC trên tập xác thực khi bổ sung từng bảng", xlabel="", ylabel="ROC-AUC")
plt.show()
"""),
("md", """
**Cách đọc:** nếu bước thêm một bảng có $\\Delta AUC \\approx 0$ (hoặc âm nhẹ), bảng đó có thể không đáng
chi phí tính toán/độ phức tạp trên dữ liệu này — đặc biệt với logreg tuyến tính khi thêm nhiều cột tổng hợp nhiễu.
Lưu ý: ablation ở đây chạy 1 lần, không CV → chỉ là chẩn đoán, không phải kiểm định ý nghĩa thống kê.

## 3.4. Bài kiểm tra phỏng vấn

1. **Vì sao tách test trước khi tách validation?** Test phải hoàn toàn "chưa từng bị nhìn"; tách trước tránh mọi rò rỉ quota.
2. **Có được chọn biến trên toàn bộ dữ liệu rồi mới split không?** Không — selection kiểu đó làm AUC test lạc quan; mọi fit (imputer, scaler, binner, WoE, selection) chỉ trên train.
3. **Ablation có phải causal không?** Không — nó đo đóng góp dự báo trong điều kiện huấn luyện cố định, không nói bảng nào "quan trọng nhân quả".
4. **Stratified split cần thiết vì sao?** Dữ liệu mất cân bằng (~8% bad thật); stratify giữ tỷ lệ bad tương đương ở 3 tập và fold.
5. **Nếu bước thêm bảng làm AUC giảm?** Nhiều đặc trưng nhiễu/tương quan tăng phương sai (với logreg) hoặc overfit nếu mẫu nhỏ; xem xét feature selection, regularization, hoặc bỏ bảng.
"""),
]

# ---------------------------------------------------------------------------------------------
NB4 = [
("md", """
# 04 · Mô hình PD, Calibration & Scorecard

**Mục tiêu:** huấn luyện các mô hình PD, kiểm tra calibration, và hiện thực scorecard
(điểm cá nhân, xếp hạng tín dụng, lý do từ chối).

**Scorecard scaling** (chỉ là lựa chọn chính sách):
$$\\text{Factor} = \\frac{PDO}{\\ln 2}, \\qquad \\text{Offset} = \\text{Base} - \\text{Factor}\\cdot \\ln(\\text{BaseOdds})$$
$$\\text{Score} = \\text{Offset} + \\text{Factor}\\cdot \\ln\\frac{1-PD}{PD}, \\qquad PD = \\frac{1}{1 + \\exp((\\text{Score}-\\text{Offset})/\\text{Factor})}$$
Với mô hình WoE: $\\text{log-odds} = \\beta_0 + \\sum_j \\beta_j WoE_j$; điểm mỗi bin
$= -\\text{Factor}\\cdot\\beta_j\\cdot WoE_{jb}$; **base points** $= \\text{Offset} - \\text{Factor}\\cdot\\beta_0$.
"""),
("code", """
from crip.models.zoo import build_model, fit_model
from crip.pipelines.evaluate import full_metrics
from crip.pipelines.prepare import prepare

data = prepare(settings)
sp = data.split
Xtr, ytr = data.X.iloc[sp.train_idx].reset_index(drop=True), data.y[sp.train_idx]
Xva, yva = data.X.iloc[sp.val_idx].reset_index(drop=True), data.y[sp.val_idx]
Xte, yte = data.X.iloc[sp.test_idx].reset_index(drop=True), data.y[sp.test_idx]

models = {}
for name, params in [("dummy", None), ("logreg", None), ("woe_logreg", None), ("tree", {"max_depth": 4}),
                     ("lightgbm", {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 15})]:
    m = build_model(name, params, numeric=data.numeric, categorical=data.categorical, seed=42,
                    imbalance_balanced=True, n_jobs=2)
    models[name] = fit_model(m, Xtr, ytr, name, imbalance_balanced=True)

rows = []
for name, m in models.items():
    out = {"model": name}
    for split, Xs, ys in (("val", Xva, yva), ("test", Xte, yte)):
        met = full_metrics(ys, m.predict_proba(Xs)[:, 1], threshold=0.5)
        out[f"{split}_auc"] = met["roc_auc"]; out[f"{split}_brier"] = met["brier"]; out[f"{split}_ece"] = met["ece"]
    rows.append(out)
display(pd.DataFrame(rows).round(4))
"""),
("md", """
## 4.1. Calibration: Platt (sigmoid) vs Isotonic

Mô hình cây (LightGBM) thường cho xác suất không "hiệu chuẩn" (lệch so với tần suất bad thực).
- **Platt scaling:** fit logistic $y \\sim a + b\\,\\text{logit}(p)$ (2 tham số).
- **Isotonic:** hàm bậc thang đơn điệu không giảm (linh hoạt hơn, dễ overfit hơn).
- **Fit calibration trên validation**, đánh giá trên test.
"""),
("code", """
from crip.models.calibration import Calibrator

for name in ("logreg", "lightgbm"):
    m = models[name]
    pv, pt = m.predict_proba(Xva)[:, 1], m.predict_proba(Xte)[:, 1]
    for method in ("none", "sigmoid", "isotonic"):
        if method == "none":
            ptc = pt
        else:
            ptc = Calibrator(method).fit(pv, yva).transform(pt)
        met = full_metrics(yte, ptc, threshold=0.5)
        print(f"{name:9s} {method:9s} test Brier={met['brier']:.4f} ECE={met['ece']:.4f} intercept={met['cal_intercept']:+.3f} slope={met['cal_slope']:.3f}")
"""),
("code", """
from crip.models.calibration import calibration_curve_data
p_test = models["lightgbm"].predict_proba(Xte)[:, 1]
curve = calibration_curve_data(yte, p_test, n_bins=10)
display(curve.round(4))
plt.plot([0, 1], [0, 1], "--", color="#7a8590", label="Hiệu chuẩn lý tưởng")
plt.plot(curve.mean_predicted, curve.observed, "o-", color="#156f78", label="LightGBM")
plt.xlabel("PD dự báo trung bình")
plt.ylabel("Tỷ lệ quan sát")
plt.legend()
plt.show()
# Đọc: mean_predicted ≈ observed ⇒ hiệu chuẩn tốt; gap = observed - mean_predicted
"""),
("md", """
## 4.2. Scorecard WoE: bảng điểm, xếp hạng, lý do

Với `woe_logreg`, mỗi bin có điểm cố định. Bảng điểm được lưu ở `scorecard.csv`;
lý do từ chối = các bin mà hồ sơ **mất điểm nhiều nhất** so với bin tốt nhất của cùng biến.
"""),
("code", """
from crip.config import ScorecardConfig
from crip.models.scorecard import pd_to_score, score_to_pd, grade_from_pd, scorecard_table, reason_codes

cfg = ScorecardConfig(base_score=600, base_odds=50, pdo=20)
print("Factor =", round(cfg.factor, 4), "| Offset =", round(cfg.offset, 4))
wm = models["woe_logreg"]
print("IV các biến (top 10):")
iv = wm.encoder_.iv().head(10)
display(iv.round(4).to_frame())

p_va = wm.predict_proba(Xva)[:, 1]
score_va = pd_to_score(p_va, cfg)
back = score_to_pd(score_va, cfg)
print("Khứ hồi score→PD tối đa lệch:", float(np.max(np.abs(back - p_va))))
print("Grade từ PD:", pd.Series(grade_from_pd(p_va)).value_counts().sort_index().to_dict())
"""),
("code", """
sct = scorecard_table(wm, cfg)
settings.reports_dir.mkdir(exist_ok=True, parents=True)
sct.to_csv(settings.reports_dir / "scorecard.csv", index=False)
print("base_points =", round(float(sct.attrs["base_points"]), 2), "| số dòng bin =", len(sct))
top_feat = iv.index[0]
display(sct[sct["feature"] == top_feat].round(3))
# Kiểm tra điểm 1 hồ sơ = base_points + tổng points của các bin
row0 = Xva.iloc[[0]]
rc = reason_codes(wm, row0, top_k=3, cfg=cfg)
points = sct.set_index(["feature", "bin"])["points"]
rebuilt = sct.attrs["base_points"]
for feature, binner in wm.encoder_.binners_.items():
    label = binner.transform(row0[feature]).iloc[0]
    rebuilt += points.get((feature, label), 0.0)
np.testing.assert_allclose(rebuilt, score_va[0], atol=1e-6)
print("Điểm cộng từ từng bin:", round(rebuilt, 2))
p0 = wm.predict_proba(row0)[:, 1][0]
print("PD mô hình:", round(float(p0), 4), "| score:", round(float(pd_to_score([p0], cfg)[0]), 2),
      "| grade:", grade_from_pd([p0])[0])
display(rc)
"""),
("code", """
# Xếp hạng theo decile điểm số (validation): bad rate giảm dần khi điểm tăng
q = pd.qcut(score_va, 10, labels=False, duplicates="drop")
rank = pd.DataFrame({"decile_score": q + 1, "y": yva, "score": score_va})
display(rank.groupby("decile_score").agg(n=("y", "size"), bad_rate=("y", "mean"), score_min=("score", "min"), score_max=("score", "max")).round(4))
"""),
("md", """
## 4.3. Threshold theo chi phí (cost-sensitive)

$$\\text{Expected Profit}(t) = (\\text{interest} - \\text{funding}) \\cdot (1-PD) - LGD \\cdot PD$$
(với khoản vay được duyệt; $t$ quyết định duyệt nếu $PD < t$). `optimal_threshold` quét các phân vị của PD
trên **validation**, chọn $t$ tối đa hóa tổng lợi nhuận kỳ vọng trên mỗi hồ sơ.
"""),
("code", """
from crip.config import CostConfig
from crip.evaluation.business import expected_profit_per_applicant, strategy_table, optimal_threshold

cost = CostConfig()
p_val = models["woe_logreg"].predict_proba(Xva)[:, 1]
best = optimal_threshold(yva, p_val, cost)
print("Threshold tối ưu (validation):", {k: round(v, 4) if isinstance(v, float) else v for k, v in best.items()})
display(strategy_table(yva, p_val, cost).round(4).iloc[::4])
"""),
("md", """
## 4.4. Bài kiểm tra phỏng vấn

1. **Vì sao cần calibration nếu đã có ROC-AUC cao?** AUC chỉ đo thứ hạng (ranking); PD dùng cho ECL/pricing cần mức xác suất đúng (Brier, ECE, calibration slope ≈ 1, intercept ≈ 0).
2. **Dùng tập nào để hiệu chỉnh?** Thí nghiệm này dùng validation. Pipeline huấn luyện chính tách riêng 20% tập train để hiệu chỉnh và giữ validation cho việc chọn mô hình và ngưỡng.
3. **PDO là gì?** Points to Double the Odds: số điểm cần tăng để odds good:bad nhân đôi; $\\text{Factor} = PDO/\\ln 2$.
4. **Base points trong scorecard tính sao?** $\\text{Offset} - \\text{Factor}\\cdot\\beta_0$; cộng điểm từng bin $(-\\text{Factor}\\cdot\\beta_j WoE_{jb})$ cho tổng điểm.
5. **Vì sao dùng `alpha=1/C` trong code?** sklearn 1.10 deprecate tham số `C` của LogisticRegression; `alpha=1/C` tương đương về regularization.
6. **Reason codes nên dùng gì?** Với scorecard: điểm mất so với bin tốt nhất (dễ giải thích cho khách hàng); với mô hình cây: SHAP (notebook 06). Luôn lưu ý lý do mô hình ≠ nguyên nhân nhân quả.
"""),
]

# ---------------------------------------------------------------------------------------------
NB5 = [
("md", """
# 05 · Benchmark & Kiểm định thống kê

**Mục tiêu:** chạy benchmark nhiều mô hình qua CLI (đã có `run_benchmark`), rồi kiểm định
khác biệt giữa các mô hình bằng **bootstrap CI, DeLong, McNemar, Wilson**, đồng thời đánh giá
**PSI/KS drift, stress, backtest (synthetic APP_MONTH)** và **lợi nhuận kỳ vọng**.

- $\\text{Gini} = 2\\cdot AUC - 1$
- DeLong (Sun & Xu 2014): so sánh AUC của 2 mô hình trên **cùng mẫu** (paired).
- McNemar: so sánh ma trận nhầm lẫn ở ngưỡng $t$ (paired): $\\chi^2 = (|b-c|-1)^2/(b+c)$.
- Wilson CI cho tỷ lệ: khoảng tin cậy của approval rate / bad rate.
- $PSI = \\sum_b (p_b - q_b)\\ln(p_b/q_b)$: <0.10 ổn định, 0.10–0.25 theo dõi, >0.25 dịch chuyển.
"""),
("code", """
from crip.config import RunConfig
from crip.pipelines.train import run_benchmark

cfg = RunConfig(models=["dummy", "logreg", "woe_logreg", "tree", "lightgbm"], tune=False, cv_folds=3,
                calibration="none", imbalance="balanced")
bench = run_benchmark(settings, cfg)
print("Champion (chọn trên validation ROC-AUC):", bench["champion"])
rows = [{k: r.get(k) for k in ("model", "role", "cv_auc_mean", "val_roc_auc", "test_roc_auc", "test_gini",
                                "test_ks", "test_brier", "test_ece", "threshold", "test_expected_profit")}
        for r in bench["results"]]
display(pd.DataFrame(rows).sort_values("val_roc_auc", ascending=False).round(4))
"""),
("code", """
from crip.pipelines.prepare import prepare

data = prepare(settings)
sp = data.split
Xva, yva = data.X.iloc[sp.val_idx].reset_index(drop=True), data.y[sp.val_idx]
Xte, yte = data.X.iloc[sp.test_idx].reset_index(drop=True), data.y[sp.test_idx]
va = pd.read_parquet(Path(settings.reports_dir) / "predictions_val.parquet")
te = pd.read_parquet(Path(settings.reports_dir) / "predictions_test.parquet")
print("Cột dự đoán:", list(te.columns))
"""),
("md", "## 5.1. Bootstrap CI & so sánh cặp (DeLong, McNemar, paired bootstrap)"),
("code", """
from crip.evaluation.statistical import (bootstrap_ci, delong_roc_test, mcnemar_test,
                                         paired_bootstrap_diff, wilson_ci)

champ = bench["champion"]
print("Bootstrap 95% CI AUC (champion, test):", bootstrap_ci(yte, te[champ].to_numpy(), "roc_auc", n_boot=500, seed=42))
pa, pb = te["logreg"].to_numpy(float), te["lightgbm"].to_numpy(float)
print("DeLong logreg vs lightgbm:", delong_roc_test(yte, pa, pb))
print("Paired bootstrap ΔAUC :", paired_bootstrap_diff(yte, pa, pb, "roc_auc", n_boot=500, seed=42))
mcn = mcnemar_test(yte, (pa >= 0.5).astype(int), (pb >= 0.5).astype(int))
print("McNemar (threshold 0.5):", mcn)
k, n = int(yte.sum()), len(yte)
print("Wilson CI bad rate:", wilson_ci(k, n))
"""),
("md", """
## 5.2. Decile / Gains & Lợi nhuận kỳ vọng

- Bảng decile (theo PD giảm dần): top 10% rủi ro cao nhất bắt được bao nhiêu % bad (capture rate).
- `gains_table`: cumulative bad capture tại các ngưỡng 5%, 10%, 20%, 30%, 50% hồ sơ rủi ro nhất.
"""),
("code", """
from crip.config import CostConfig
from crip.evaluation.discrimination import decile_analysis, gains_table
from crip.evaluation.business import strategy_table

p_te = te[champ].to_numpy(float)
display(decile_analysis(yte, p_te, n_deciles=10).round(4))
display(gains_table(yte, p_te).round(4))
from sklearn.metrics import RocCurveDisplay
RocCurveDisplay.from_predictions(yte, p_te, name=champ, plot_chance_level=True)
plt.show()
display(strategy_table(yte, p_te, CostConfig()).round(3).iloc[::5])
"""),
("md", """
## 5.3. Stability: PSI, KS drift, stress & backtest

PSI so sánh phân phối **điểm/dự báo** giữa tập tham chiếu (validation) và tập hiện tại (test),
hoặc giữa hai phân phối điểm thô của biến (CSI). Ta mô phỏng một "tháng xấu":
nhân odds rủi ro lên 1.4× rồi tính lại PSI/KS drift để thấy cảnh báo.
"""),
("code", """
from crip.evaluation.stability import psi, psi_band, ks_drift, stress_scenarios

p_ref, p_cur = va[champ].to_numpy(float), te[champ].to_numpy(float)
print("PSI (val → test):", round(psi(p_ref, p_cur), 4), psi_band(psi(p_ref, p_cur)))
# Mô phỏng tháng xấu: nhân odds lên 1.4
odds = p_cur / (1 - p_cur) * 1.4
p_shift = odds / (1 + odds)
v = psi(p_ref, p_shift)
print("PSI (val → tháng xấu odds×1.4):", round(v, 4), psi_band(v), "| KS drift:", ks_drift(p_ref, p_shift))
display(stress_scenarios(yte, p_cur, odds_multipliers=(1.0, 1.25, 1.5, 2.0)).round(4))
"""),
("code", """
from crip.pipelines.monitor import run_monitoring

mon = run_monitoring(settings)
print("monitoring keys:", list(mon.keys()))
print("score PSI:", round(mon["score_psi"], 4), mon["score_psi_band"])
print("vintage available:", mon["vintage"].get("available"), "| reason:", mon["vintage"].get("reason"))
pd.DataFrame(mon["psi_bands"]).sort_values("csi", ascending=False).head(8)
"""),
("md", """
`monitor` chỉ chạy **backtest/vintage** khi dữ liệu có cột thời gian (`APP_MONTH`, chỉ có ở bản synthetic).
Với dữ liệu Home Credit thật (không có ngày nộp đơn), phần này trả về `available=False` kèm lý do.

## 5.4. Bài kiểm tra phỏng vấn

1. **DeLong khác bootstrap thế nào?** DeLong cho p-value giải tích (nhanh, giả định tiệm cận) dựa trên covariance của AUC; bootstrap không tham số, linh hoạt cho mọi metric nhưng tốn thời gian và phụ thuộc seed.
2. **Vì sao cần paired test?** So sánh AUC trên cùng test set → sai số tương quan; paired test (DeLong/paired bootstrap) chính xác hơn so sánh 2 CI rời.
3. **PSI > 0.25 nghĩa là gì?** Phân phối điểm thay đổi đáng kể → điều tra nguyên nhân (data drift, thay đổi chính sách, kinh tế vĩ mô) trước khi dùng mô hình.
4. **Champion chọn trên validation hay test?** Validation; test chỉ xác nhận. Chọn trên test = overfit test.
5. **Stress test ở đây làm gì?** Nhân odds PD (hoặc tăng LGD trong risk report) theo kịch bản, xem ECL/bad rate tăng ra sao; không phải mô hình vĩ mô thật.
"""),
]

# ---------------------------------------------------------------------------------------------
NB6 = [
("md", """
# 06 · XAI, Fairness, Risk Engine & Governance

**Mục tiêu:** giải thích mô hình bằng SHAP/PDP/permutation importance, kiểm tra công bằng theo
nhóm nhân khẩu, tính toán rủi ro danh mục (PD → LGD → EAD → ECL → RWA), và thao tác registry.

> **Ranh giới dữ liệu vs giả định:** chỉ **PD** được ước lượng từ dữ liệu. LGD, CCF, EAD, EIR,
> staging, risk weights, policy thresholds là **giả định** (Assumptions) → không phải IFRS 9/Basel thật.
"""),
("md", """
## 6.1. SHAP: toàn cục, cục bộ, PDP và permutation importance

- $\\phi_j = \\sum_{S \\subseteq F\\setminus\\{j\\}} \\frac{|S|!(|F|-|S|-1)!}{|F|!}\\left[v(S\\cup\\{j\\}) - v(S)\\right]$ (Shapley value).
- `TreeExplainer` cho mô hình cây; `LinearExplainer` cho logistic/WoE; SHAP giải thích xác suất gốc với cây quyết định và Random Forest, log-odds với hồi quy logistic.
- Dấu dương ⇒ đẩy PD tăng. SHAP mô tả mô hình, **không phải quan hệ nhân quả**.
"""),
("code", """
from crip.pipelines.prepare import prepare
from crip.models.zoo import build_model, fit_model

data = prepare(settings)
sp = data.split
Xtr, ytr = data.X.iloc[sp.train_idx].reset_index(drop=True), data.y[sp.train_idx]
Xte, yte = data.X.iloc[sp.test_idx].reset_index(drop=True), data.y[sp.test_idx]

lgbm = build_model("lightgbm", {"n_estimators": 150, "learning_rate": 0.05, "num_leaves": 15},
                   numeric=data.numeric, categorical=data.categorical, seed=42, imbalance_balanced=True, n_jobs=2)
lgbm = fit_model(lgbm, Xtr, ytr, "lightgbm", imbalance_balanced=True)
"""),
("code", """
from crip.explain import xai

expl = xai.shap_explain(lgbm, Xte, "lightgbm", sample=120, seed=42)
glob = xai.global_importance(expl, top_k=15)
display(glob.round(4))
glob.iloc[:10].iloc[::-1].plot.barh(x="feature", y="mean_abs_shap", legend=False,
                                    color="#156f78", title="Mức đóng góp SHAP tuyệt đối trung bình")
plt.show()
# Cục bộ: hồ sơ rủi ro cao nhất trong mẫu được giải thích
i_max = int(np.argmax(lgbm.predict_proba(Xte.iloc[expl["rows"]])[:, 1]))
display(xai.local_contributions(expl, Xte, row=i_max, top_k=8).round(4))
# Cộng kiểm tra: base_value + sum(SHAP) ≈ logit(PD)
row_pos = int(expl["rows"][i_max])
pd_i = float(lgbm.predict_proba(Xte.iloc[[row_pos]])[:, 1][0])
logit_i = float(np.log(pd_i / (1 - pd_i)))
np.testing.assert_allclose(expl["base_value"] + expl["values"][i_max].sum(), logit_i, atol=1e-5)
print("base_value + Σ SHAP =", round(expl["base_value"] + float(expl["values"][i_max].sum()), 4), "| logit(PD) =", round(logit_i, 4))
"""),
("code", """
from crip.explain.xai import explain_single, permutation_importance_table, pdp_1d

top_feat = glob["feature"].iloc[0]
pdp = pdp_1d(lgbm, Xte.head(100), top_feat, grid_resolution=10)
print("PDP feature:", top_feat)
display(pdp.round(4))
perm = permutation_importance_table(lgbm, Xte.head(200), yte[:200], n_repeats=2, seed=42, top_k=10)
display(perm.round(4))
# Lý do từ chối cho 1 hồ sơ (trước hiệu chỉnh, chỉ contribution > 0)
print("explain_single:", explain_single(lgbm, "lightgbm", Xte.iloc[[row_pos]], top_k=3))
"""),
("md", """
## 6.2. Fairness (chẩn đoán, không phải chứng minh công bằng)

Home Credit chỉ có giới tính (`CODE_GENDER`) và tuổi (`AGE_YEARS`) làm thuộc tính nhân khẩu rõ ràng.
Ta tính approval rate (PD < threshold) theo nhóm và **disparate impact ratio**:
$$DI = \\frac{\\min_g \\text{approval}_g}{\\max_g \\text{approval}_g} \\quad \\text{(so với nhóm tham chiếu có tỷ lệ duyệt cao nhất)}$$
Quy tắc "four-fifths": nhóm có tỷ lệ so với nhóm tham chiếu < 0.80 bị gắn cờ **để điều tra**, không kết luận phân biệt đối xử.
"""),
("code", """
from crip.explain import fairness

p_te = lgbm.predict_proba(Xte)[:, 1]
meta_te = data.meta.iloc[sp.test_idx].reset_index(drop=True)
frame = pd.DataFrame({"y": yte, "p": p_te,
                      "CODE_GENDER": meta_te["CODE_GENDER"].astype("string").fillna("MISSING").to_numpy(),
                      "AGE_BAND": pd.cut(pd.to_numeric(meta_te["AGE_YEARS"], errors="coerce"),
                                         [-np.inf, 30, 40, 50, np.inf], right=False, labels=["<30", "30-39", "40-49", "50+"])
                                     .astype("string").fillna("MISSING").to_numpy()})
for col in ("CODE_GENDER", "AGE_BAND"):
    tbl = fairness.group_metrics(frame, col, "y", "p", threshold=0.5)
    di = fairness.disparate_impact(tbl)
    print(f"--- {col} --- reference={di['reference_group']} min_ratio={di['min_approval_rate_ratio']:.3f} flagged={di['flagged_groups']}")
    display(tbl.round(4))
"""),
("md", """
## 6.3. Risk Engine: PD/LGD/EAD → ECL → staging → RWA

**Công thức (12 tháng):** $ECL_{12m} = PD_{12m} \\cdot LGD \\cdot EAD \\cdot (1+EIR)^{-t}$,
với $t = 0.5$ năm cho giả định tổn thất vào giữa năm (mặc định trong code).
**Lifetime (3 năm, hazard đều):** $h = 1 - (1-PD_{12m})^{1/12}$, $PD_{life} = 1 - (1-h)^{12\\cdot Y}$,
mỗi tháng $t$ có marginal $PD_t = h(1-h)^{t-1}$, chiết khấu $(1+EIR)^{-t/12}$.
**EAD** = drawn + CCF·undrawn. **Staging** (mô phỏng IFRS9): Stage 3 nếu DPD>90 hoặc default; Stage 2 nếu DPD>30 hoặc PD tăng ≥0.05 tuyệt đối hoặc tỷ số ≥ 2.0 so với cấp vốn gốc; còn lại Stage 1. Stage 1 ghi nhận ECL 12m, Stage 2/3 ghi nhận lifetime.
"""),
("code", """
from crip.risk import engine
from crip.risk.engine import Assumptions

a = Assumptions()
# (a) Workout LGD từ dòng tiền thu hồi ở tháng 0, 6 và 12. Hàm nhận thời gian theo năm.
rec = {0: 100.0, 0.5: 150.0, 1: 120.0}
wl = engine.workout_lgd(rec, ead=1000.0, eir=a.eir)
print("Workout LGD:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in wl.items()})
print("CCF từ thay đổi hạn mức:", round(engine.ccf_from_changes(drawn_before=[0.0], drawn_default=[120.0], undrawn_before=[500.0]), 3))
print("EAD(drawn=0, undrawn=500, CCF=0.4) =", engine.ead(0.0, 500.0, a.ccf))

pd12 = np.array([0.05, 0.15]); lgd = np.array([0.65, 0.65]); ead_row = np.array([200_000.0, 300_000.0])
print("ECL 12m:", np.round(engine.ecl_12m(pd12, lgd, ead_row, a.eir), 2))
life = engine.ecl_lifetime(pd12, lgd, ead_row, a.eir, years=a.lifetime_years)
print("ECL lifetime keys:", list(life.keys()))
print("ECL lifetime:", {k: np.round(v, 2).tolist() if isinstance(v, np.ndarray) else round(v, 2) for k, v in life.items()})
"""),
("md", """
### Staging minh họa
"""),
("code", """
for args in [
    dict(pd_now=0.04, pd_origination=0.04, days_past_due=0),
    dict(pd_now=0.04, pd_origination=0.04, days_past_due=35),
    dict(pd_now=0.10, pd_origination=0.04, days_past_due=0),
    dict(pd_now=0.04, pd_origination=0.015, days_past_due=0),
    dict(pd_now=0.30, pd_origination=0.04, days_past_due=95),
    dict(pd_now=0.02, pd_origination=0.04, days_past_due=0, default_flag=True),
]:
    print(args, "→", engine.ifrs9_stage(assumptions=a, **{k: [v] for k, v in args.items()})[0])
print("Ngưỡng SICR:", {"ratio": a.sicr_pd_ratio, "abs_inc": a.sicr_pd_abs_increase})
"""),
("md", """
### Bảng ECL danh mục & RWA minh họa
"""),
("code", """
port = pd.DataFrame({"pd": [0.02, 0.08, 0.25, 0.6], "lgd": [0.65, 0.65, 0.75, 0.75],
                     "ead": [300_000, 250_000, 180_000, 120_000], "stage": [1, 1, 2, 3]})
out = engine.portfolio_ecl(port, a, lgd_col="lgd")
print("Tổng ECL ghi nhận:", round(float(out["ecl_recognised"].sum()), 2), "| tổng EAD:", int(out["ead"].sum()))
display(out.round(2))
"""),
("code", """
grades = np.array(["A", "C", "E"])
print("RWA chuẩn hóa (SA) theo hạng:", engine.rwa_standardized(np.array([100.0, 200.0, 300.0]), grades))
irb = engine.irb_retail_other_capital(np.array([0.01, 0.05, 0.20]), np.array([0.45, 0.45, 0.45]))
print("IRB retail-other (PD, LGD=0.45):", {k: np.round(v, 4).tolist() for k, v in irb.items()})
print("Policy decisions:", engine.credit_policy(np.array([0.02, 0.08, 0.30, 0.05]),
      np.array([640, 590, 520, 610]), np.array([0.2, 0.4, 0.6, 0.55]), np.array([1.5, 2.5, 5.0, 3.0]))["decision"].tolist())
"""),
("md", """
## 6.4. Governance: Registry, Audit log & Model Card

`ModelRegistry` lưu index JSON, model joblib, audit log JSONL; hỗ trợ champion/challenger
(`register`, `promote`, `set_champion`, `load`). `cards` sinh Model Card / Data Card từ metadata thật.
"""),
("code", """
from crip.governance.registry import ModelRegistry
from crip.governance.cards import model_card
from sklearn.metrics import roc_auc_score

reg = ModelRegistry(Path(settings.artifacts_dir))
e = reg.register("lightgbm_demo", lgbm, metrics={"roc_auc": float(roc_auc_score(yte, p_te)), "note": "demo notebook"},
                 hyperparams={"n_estimators": 150}, data_fingerprint=data.info.fingerprint,
                 synthetic=data.info.synthetic, data_source=data.info.source, seed=42)
reg.set_champion("lightgbm_demo", e.version)
loaded, meta = reg.load("lightgbm_demo")
print("Đã nạp lại:", type(loaded).__name__, "| champion:", reg.champion()["name"], reg.champion()["version"])
print("Audit log tail:", reg.audit_log()[-2:])
print("\\n—— Model Card (trích) ——\\n")
print(model_card(reg.champion(), intended_use="Học tập/demo notebook", limitations=[
    "Chỉ là demo trên dữ liệu synthetic nhỏ; không dùng ra quyết định tín dụng.",
    "PD duy nhất ước lượng từ dữ liệu; LGD/CCF/EAD/EIR/staging là giả định.",
    "SHAP không phải nhân quả; fairness chỉ kiểm tra được giới tính và tuổi.",
])[:900])
"""),
("md", """
## 6.5. Bài kiểm tra phỏng vấn

1. **SHAP khác permutation importance thế nào?** SHAP phân rã từng dự báo (cộng tính, nhất quán theo lý thuyết Shapley); permutation importance đo mức giảm metric khi xáo trộn một biến toàn cục, tốn kém hơn và có thể bị đánh lừa bởi biến tương quan.
2. **Vì sao SHAP ≠ nhân quả?** Mô hình học tương quan; SHAP chỉ phân rã dự báo của mô hình, không can thiệp (intervention) như causal effect.
3. **Vì sao LGD/EAD không ước lượng được ở đây?** Home Credit không có dữ liệu thu hồi, dư nợ tại thời điểm vỡ nợ, hay lịch sử SICR → các tham số này là giả định, phải tách bạch với PD.
4. **DI ratio < 0.80 có nghĩa mô hình vi phạm pháp luật?** Không — đây chỉ là chẩn đoán/rule of thumb để điều tra; kết luận phân biệt đối xử cần phân tích pháp lý, dữ liệu đầy đủ thuộc tính bảo vệ và ngữ cảnh.
5. **Vì sao `ecl_12m` chiết khấu với $(1+EIR)^{-0.5}$?** Tổn thất tín dụng kỳ vọng phát sinh rải đều trong năm, xấp xỉ xảy ra ở giữa kỳ (6 tháng); chiết khấu đưa về giá trị hiện tại.
6. **Risk weight SA vs IRB khác gì?** SA dùng trọng số theo hạng tài sản (ở đây giả định theo grade A–F), IRB dùng công thức nội bộ Basel (correlation $R$, hàm phân phối chuẩn $\\Phi$, $\\Phi^{-1}(0.999)$) trên PD, LGD ước lượng. Cả hai ở đây chỉ minh họa, không phải tính toán tuân thủ.
"""),
]

NOTEBOOKS = {
    "01_data_quality_eda.ipynb": ("01", NB1),
    "02_feature_engineering_woe.ipynb": ("02", NB2),
    "03_feature_selection.ipynb": ("03", NB3),
    "04_models_scorecard.ipynb": ("04", NB4),
    "05_benchmark_validation.ipynb": ("05", NB5),
    "06_xai_risk_governance.ipynb": ("06", NB6),
}


def build(fname: str, execute: bool) -> None:
    nb_id, cells = NOTEBOOKS[fname]
    cells = list(cells)
    cells.append(("md", GENERAL_FOOTER))
    root = nb(nb_id, cells)
    # thêm ô đầu tiên dạng markdown: nhắc chạy từ thư mục gốc dự án
    root.cells.insert(0, nbf.v4.new_markdown_cell(
        "> **Cách chạy:** mở notebook từ thư mục gốc dự án (nơi có `pyproject.toml`) với kernel của `.venv`; "
        "hoặc chạy `python scripts/build_notebooks.py --execute`."))
    if execute:
        from nbclient import NotebookClient
        NotebookClient(root, timeout=600, kernel_name="python3", record_timing=False).execute(cwd=str(NB_DIR))
    nbf.validate(root)
    nbf.write(root, NB_DIR / fname)
    print("wrote", NB_DIR / fname, f"({len(root.cells)} cells)", flush=True)


def main() -> None:
    import argparse
    from concurrent.futures import ThreadPoolExecutor
    from itertools import repeat

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--only", choices=NOTEBOOKS)
    args = parser.parse_args()
    NB_DIR.mkdir(parents=True, exist_ok=True)
    names = [args.only] if args.only else NOTEBOOKS
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(build, names, repeat(args.execute)))


if __name__ == "__main__":
    main()
