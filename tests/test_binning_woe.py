"""Binning and WoE/IV correctness on small hand-checkable inputs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from crip.features.binning import (CategoricalBinner, DecisionTreeBinner, EqualFrequencyBinner, EqualWidthBinner,
                                   MISSING, OptimalBinner, fit_binner)
from crip.features.woe import WoEEncoder, woe_table


def test_woe_iv_hand_computed():
    # two bins: bin A has 10 bad / 90 good, bin B has 90 bad / 10 good -> strong signal
    labels = pd.Series(["A"] * 100 + ["B"] * 100)
    y = np.array([1] * 10 + [0] * 90 + [1] * 90 + [0] * 10)
    tbl, iv = woe_table(labels, y, smoothing=0.5)
    bad_total, good_total = 100.0, 100.0
    woe_a = np.log((10 / bad_total) / (90 / good_total))
    woe_b = np.log((90 / bad_total) / (10 / good_total))
    assert tbl.loc[tbl["bin"] == "A", "woe"].iloc[0] == pytest.approx(woe_a)
    assert tbl.loc[tbl["bin"] == "B", "woe"].iloc[0] == pytest.approx(woe_b)
    expected_iv = (10 / 100 - 90 / 100) * woe_a + (90 / 100 - 10 / 100) * woe_b
    assert iv == pytest.approx(expected_iv)
    assert iv >= 0
    assert woe_b > 0 > woe_a  # risk-positive convention


def test_iv_zero_for_useless_feature_and_positive_for_signal():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    noise = rng.normal(size=2000)
    signal = y + rng.normal(scale=0.3, size=2000)
    enc = WoEEncoder(columns=["noise", "signal"], max_bins=6, min_share=0.05).fit(pd.DataFrame({"noise": noise, "signal": signal}), y)
    iv = enc.iv()
    assert iv["signal"] > 0.3 and iv["noise"] < 0.05


def test_zero_counts_are_smoothed_not_infinite():
    labels = pd.Series(["A"] * 50 + ["B"] * 50)
    y = np.array([0] * 50 + [1] * 50)  # bin B has zero goods
    tbl, iv = woe_table(labels, y, smoothing=0.5)
    assert np.isfinite(tbl["woe"]).all()
    assert np.isfinite(iv) and iv > 0


def test_equal_width_and_frequency_edges():
    x = pd.Series(np.arange(0, 101, dtype=float))
    ew = EqualWidthBinner(n_bins=4).fit(x)
    assert len(ew.edges_) == 3
    np.testing.assert_allclose(ew.edges_, [25, 50, 75])
    ef = EqualFrequencyBinner(n_bins=4).fit(x)
    assert len(ef.edges_) == 3
    labels = ef.transform(x)
    counts = labels.value_counts()
    assert counts.sum() == len(x) and len(counts) == 4 and counts.max() - counts.min() <= 1


def test_missing_values_get_their_own_bin():
    x = pd.Series([1.0, 2.0, np.nan, 4.0, 5.0, np.nan])
    for b in [EqualWidthBinner(3).fit(x), EqualFrequencyBinner(3).fit(x)]:
        out = b.transform(x)
        assert (out == MISSING).sum() == 2
    dt = DecisionTreeBinner(max_bins=3).fit(x, np.array([0, 0, 1, 0, 1, 1]))
    assert (dt.transform(x) == MISSING).sum() == 2


def test_decision_tree_binner_respects_max_bins():
    rng = np.random.default_rng(1)
    x = pd.Series(rng.normal(size=1000))
    y = (x > 0.5).astype(int).to_numpy()
    b = DecisionTreeBinner(max_bins=4).fit(x, y)
    assert len(b.edges_) <= 3
    assert len(b.transform(x).unique()) <= 4
    assert b.transform(x).nunique() >= 2


def test_optimal_binner_monotonic_and_iv_optimal_vs_equal_width():
    rng = np.random.default_rng(2)
    x = pd.Series(rng.normal(size=4000))
    p = 1 / (1 + np.exp(-(1.5 * x - 1.5)))
    y = (rng.random(4000) < p).astype(int)
    opt = OptimalBinner(max_bins=6, min_bin_share=0.05, monotonic="auto", smoothing=0.0).fit(x, y)
    stats = opt.result_.bin_stats
    # bin labels are ordered by value: b0 < b1 < ...; event rate must be monotone
    rates = stats.sort_values("bin")["bad_rate"].to_numpy()
    assert np.all(np.diff(rates) >= 0)
    assert opt.result_.iv > 0.3
    assert len(opt.edges_) <= 5
    ew = fit_binner("equal_width", x, y, n_bins=6)
    _, iv_ew = woe_table(ew.transform(x), y.to_numpy(), smoothing=0.5)
    assert opt.result_.iv >= iv_ew - 1e-9


def test_optimal_binner_decreasing_direction():
    rng = np.random.default_rng(3)
    x = pd.Series(rng.normal(size=3000))
    y = (rng.random(3000) < 1 / (1 + np.exp(1.2 * x - 1.0))).astype(int)
    opt = OptimalBinner(max_bins=5, monotonic="auto").fit(x, y)
    rates = opt.result_.bin_stats.sort_values("bin")["bad_rate"].to_numpy()
    assert np.all(np.diff(rates) <= 0)
    assert opt.direction_ == "decreasing"


def test_transform_never_sees_test_data():
    train = pd.Series(np.random.default_rng(4).normal(size=500))
    y = np.random.default_rng(5).integers(0, 2, 500)
    b = OptimalBinner(max_bins=5).fit(train, y)
    edges_before = b.edges_.copy()
    unseen = pd.Series([-100.0, 100.0, np.nan])
    out = b.transform(unseen)
    assert len(out) == 3 and out.iloc[2] == MISSING
    assert np.array_equal(b.edges_, edges_before)


def test_categorical_binner_rare_and_missing():
    x = pd.Series(["a"] * 100 + ["b"] * 50 + [f"rare{i}" for i in range(20)] + [None] * 10)
    b = CategoricalBinner(min_share=0.05).fit(x)
    out = b.transform(x)
    assert "a" in set(out) and "b" in set(out)
    assert (out == "RARE").sum() == 20 and (out == MISSING).sum() == 10


def test_woe_encoder_unknown_bins_map_to_zero():
    enc = WoEEncoder(columns=["x"], max_bins=4, min_share=0.05).fit(pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0] * 25}),
                                                                    np.array([0, 0, 1, 1] * 25))
    out = enc.transform(pd.DataFrame({"x": [999.0, np.nan]}))
    assert out.shape == (2, 1) and np.isfinite(out.to_numpy()).all()


def test_optimal_binner_heavy_ties_monotonic_and_intervals():
    rng = np.random.default_rng(7)
    # 70% zeros, 15% ones, 15% twos with strictly increasing bad rate
    x = pd.Series(np.concatenate([np.zeros(700), np.ones(150), np.full(150, 2.0)]))
    y = np.concatenate([
        (rng.random(700) < 0.05).astype(int),
        (rng.random(150) < 0.25).astype(int),
        (rng.random(150) < 0.60).astype(int),
    ])
    opt = OptimalBinner(max_bins=6, min_bin_share=0.05, monotonic="auto").fit(x, y)
    tbl = opt.result_.bin_stats.sort_values("bin")
    assert np.all(np.diff(tbl["bad_rate"].to_numpy()) >= 0)
    assert (tbl["count"] / tbl["count"].sum() >= 0.05).all()
    intervals = opt.bin_intervals()
    assert set(tbl["bin"]) <= set(intervals)
    assert any("<=" in v or ">" in v for v in intervals.values())


def test_woe_scorecard_enforces_positive_coefs_and_intervals():
    from crip.config import ScorecardConfig
    from crip.models.scorecard import scorecard_table
    from crip.models.woe_model import WoEScorecardModel

    rng = np.random.default_rng(11)
    n = 1200
    z = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(1.2 * z - 1.5)))).astype(int)
    X = pd.DataFrame({
        "f1": z + rng.normal(scale=0.3, size=n),
        "f1_dup": z + rng.normal(scale=0.3, size=n),
        "f1_neg": -z,
        "f2": z * 0.6 + rng.normal(scale=0.7, size=n),
        "f3": rng.normal(size=n),
        "f4": -z * 0.5 + rng.normal(scale=0.8, size=n),
        "f5": rng.normal(size=n),
    })
    m = WoEScorecardModel(max_bins=5, seed=42).fit(X, y)
    assert (m.coef_table_["coefficient"] >= 0).all()
    tbl = scorecard_table(m, ScorecardConfig())
    assert "interval" in tbl.columns and tbl["interval"].notna().all()
    pts = m.score_points(X.head(5))
    expected_scores = pd.Series(
        ScorecardConfig().offset + ScorecardConfig().factor * np.log((1 - m.predict_proba(X.head(5))[:, 1]) / m.predict_proba(X.head(5))[:, 1]),
        index=X.head(5).index,
    )
    np.testing.assert_allclose(pts.sum(axis=1), expected_scores, rtol=1e-5)
