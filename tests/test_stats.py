"""Statistical tests: BH FDR, bootstrap, DeLong, McNemar, Wilson, PSI, VIF, screening."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from crip.evaluation import discrimination as disc
from crip.evaluation import stability, statistical
from crip.features import stats_tests as st


def test_benjamini_hochberg_hand_check():
    p = np.array([0.01, 0.04, 0.03, 0.20, np.nan])
    q = st.benjamini_hochberg(p)
    m = 4
    # sorted: 0.01, 0.03, 0.04, 0.20 -> p*m/rank: 0.04, 0.06, 0.0533, 0.20 -> monotone from top: 0.04, 0.0533, 0.0533, 0.20
    expected = np.array([0.04, 0.0533333, 0.0533333, 0.20, np.nan])
    np.testing.assert_allclose(q, expected, atol=1e-6)
    assert np.isnan(q[-1])


def test_mann_whitney_and_ks_detect_shift_with_effect_size():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0, 1, 500), rng.normal(2, 1, 500)])
    y = np.array([0] * 500 + [1] * 500)
    mw = st.mann_whitney(pd.Series(x), y)
    ks = st.ks_two_sample(pd.Series(x), y)
    assert mw["p_value"] < 0.01 and ks["p_value"] < 0.01
    assert mw["effect_size"] > 0.3  # bad group tends to have larger x
    assert 0.3 < ks["effect_size"] < 1.0


def test_chi_square_effect_size():
    x = pd.Series(["a"] * 500 + ["b"] * 500)
    y = np.array([0] * 450 + [1] * 50 + [0] * 50 + [1] * 450)
    res = st.chi2_test(x, y)
    assert res["p_value"] < 1e-9 and res["effect_size"] > 0.5
    # independent -> small statistic
    y2 = np.tile([0, 1], 500)
    res2 = st.chi2_test(x, y2)
    assert res2["p_value"] > 0.05


def test_vif_flags_collinear_feature():
    rng = np.random.default_rng(1)
    a = rng.normal(size=1000)
    b = a + rng.normal(scale=0.01, size=1000)
    c = rng.normal(size=1000)
    tbl = st.vif_table(pd.DataFrame({"a": a, "b": b, "c": c})).set_index("feature")
    assert tbl.loc["a", "vif"] > 20 and tbl.loc["c", "vif"] < 1.5
    # Exact collinearity (VIF = inf) must be dropped by select_by_vif, not ignored
    df_exact = pd.DataFrame({"a": a, "a_exact": -2.0 * a, "c": c})
    kept, hist = st.select_by_vif(df_exact, threshold=10.0)
    assert len(kept) == 2 and "c" in kept and len(hist) == 1


def test_wilson_ci():
    lo, hi = statistical.wilson_ci(5, 100)
    assert 0 <= lo < 0.05 < hi <= 1
    assert lo > 0  # unlike the normal approximation
    lo0, hi0 = statistical.wilson_ci(0, 50)
    assert lo0 == 0 and 0 < hi0 < 0.1


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 1000)
    p = np.clip(0.2 + 0.5 * y + rng.normal(scale=0.2, size=1000), 0, 1)
    ci = statistical.bootstrap_ci(y, p, "roc_auc", n_boot=150, seed=0)
    assert ci["ci_low"] < ci["estimate"] < ci["ci_high"]
    assert ci["estimate"] == pytest.approx(roc_auc_score(y, p))


def test_delong_matches_sklearn_and_detects_difference():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 2000)
    good = 0.9 * y + rng.normal(scale=0.6, size=2000)
    weak = 0.3 * y + rng.normal(scale=1.0, size=2000)
    aucs, _ = statistical._delong_cov(y, np.vstack([good, weak]))
    assert aucs[0] == pytest.approx(roc_auc_score(y, good), abs=1e-6)
    assert aucs[1] == pytest.approx(roc_auc_score(y, weak), abs=1e-6)
    same = statistical.delong_roc_test(y, good, good.copy())
    assert same["p_value"] == pytest.approx(1.0)
    diff = statistical.delong_roc_test(y, good, weak)
    assert diff["p_value"] < 1e-6 and diff["delta"] > 0


def test_mcnemar_counts():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    a = np.array([1, 1, 1, 1, 0, 0, 0, 1])  # correct on 0..6, wrong on 7
    b = np.array([0, 0, 1, 1, 0, 0, 0, 0])  # correct on 2..7, wrong on 0..1
    res = statistical.mcnemar_test(y, a, b)
    assert res["b"] == 2 and res["c"] == 1
    assert res["p_value"] == pytest.approx(1.0)  # |b-c|-1 = 0 with continuity correction
    assert statistical.mcnemar_test(y, a, b, continuity=False)["p_value"] == pytest.approx(0.5637, abs=1e-3)


def test_psi_behaviour_and_bands():
    rng = np.random.default_rng(4)
    x = rng.normal(size=5000)
    assert stability.psi(x, rng.normal(size=5000)) < 0.05
    shifted = stability.psi(x, rng.normal(1.0, 1.0, 5000))
    assert shifted > 0.25
    assert stability.psi_band(0.01) == "stable" and stability.psi_band(0.15) == "monitor" and stability.psi_band(0.4) == "shift"
    assert stability.psi_categorical(["a", "b"] * 100, ["a", "b"] * 100) == pytest.approx(0.0)


def test_stress_scenarios_scale_probabilities():
    rng = np.random.default_rng(5)
    y = rng.integers(0, 2, 1000)
    p = np.clip(0.1 + 0.2 * y, 0, 1)
    tbl = stability.stress_scenarios(y, p, (1.0, 2.0))
    assert tbl["mean_pd"].iloc[1] > tbl["mean_pd"].iloc[0]
    assert tbl["roc_auc"].iloc[1] == pytest.approx(disc.roc_auc(y, 2 * p / (1 - p + 2 * p)))


def test_univariate_screen_returns_bh_and_ranking(small_data):
    sp = small_data.split
    X = small_data.X.iloc[sp.train_idx].reset_index(drop=True)
    y = small_data.y[sp.train_idx]
    tbl = st.univariate_screen(X[["EXT_SOURCE_2", "EXT_MEAN", "NAME_CONTRACT_TYPE"]], y)
    assert {"feature", "p_value", "q_value_bh", "effect_size", "ks_stat"} <= set(tbl.columns)
    assert tbl["q_value_bh"].notna().all()
    assert (tbl["q_value_bh"] >= tbl["p_value"] - 1e-12).all()
    assert tbl.iloc[0]["feature"] in ("EXT_SOURCE_2", "EXT_MEAN")
