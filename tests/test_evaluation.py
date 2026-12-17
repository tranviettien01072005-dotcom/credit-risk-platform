"""Evaluation, calibration, scorecard scaling and risk-engine formulas."""
from __future__ import annotations

import numpy as np
import pytest

from crip.config import Assumptions, CostConfig, ScorecardConfig
from crip.evaluation import discrimination as disc
from crip.evaluation import business
from crip.models import calibration as cal
from crip.models.scorecard import grade_from_pd, pd_to_score, score_to_pd
from crip.risk import engine


def test_discrimination_identities():
    y = np.array([0, 0, 1, 1, 0, 1, 0, 1])
    p = np.array([0.1, 0.2, 0.9, 0.8, 0.3, 0.7, 0.4, 0.6])
    rep = disc.discrimination_report(y, p, threshold=0.5)
    assert rep["gini"] == pytest.approx(2 * rep["roc_auc"] - 1)
    assert 0 <= rep["ks"] <= 1
    perfect = disc.discrimination_report(y, y * 1.0, threshold=0.5)
    assert perfect["roc_auc"] == 1 and perfect["ks"] == 1 and perfect["gini"] == 1
    assert perfect["precision"] == 1 and perfect["recall"] == 1 and perfect["mcc"] == 1


def test_decile_and_gains_monotone():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(0.3 * y + rng.uniform(0, 0.7, 2000), 0, 1)
    dec = disc.decile_analysis(y, p, 10)
    assert len(dec) == 10
    assert dec["bad_rate"].iloc[0] > dec["bad_rate"].iloc[-1]
    assert dec["cum_bad_capture"].iloc[-1] == pytest.approx(1.0)
    assert np.all(np.diff(dec["cum_bad_capture"]) >= 0)
    g = disc.gains_table(y, p)
    assert g["bad_capture"].is_monotonic_increasing


def test_calibration_perfect_scores():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.99, 20000)
    y = (rng.random(20000) < p).astype(int)
    cs = cal.calibration_intercept_slope(y, p)
    assert abs(cs["intercept"]) < 0.1 and abs(cs["slope"] - 1) < 0.1
    assert cal.expected_calibration_error(y, p) < 0.02
    # for perfectly calibrated binary data E[(y-p)^2] = E[p(1-p)] = 1/6 for uniform p
    assert cal.brier(y, p) == pytest.approx(1 / 6, abs=0.02)


def test_overconfident_scores_have_slope_below_one():
    rng = np.random.default_rng(2)
    p = rng.uniform(0.02, 0.98, 20000)
    true_p = 0.1 + 0.8 * p  # predictions are too extreme
    y = (rng.random(20000) < true_p).astype(int)
    cs = cal.calibration_intercept_slope(y, p)
    assert cs["slope"] < 0.9


def test_platt_and_isotonic_improve_brier_on_miscalibrated():
    rng = np.random.default_rng(3)
    z = rng.normal(size=4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-(z - 1.0)))).astype(int)
    p_raw = 1 / (1 + np.exp(-z))  # under-confident, shifted
    p_fit, y_fit = p_raw[:2000], y[:2000]
    p_test, y_test = p_raw[2000:], y[2000:]
    for method in ("sigmoid", "isotonic"):
        c = cal.Calibrator(method).fit(p_fit, y_fit)
        assert cal.brier(y_test, c.transform(p_test)) < cal.brier(y_test, p_test)
        assert c.transform(p_test).min() >= 0 and c.transform(p_test).max() <= 1


def test_scorecard_scaling_pdo_and_inverse():
    cfg = ScorecardConfig(base_score=600, base_odds=50, pdo=20)
    # at odds_good = base_odds, PD = 1/(1+50)
    p_at_base = 1 / (1 + cfg.base_odds)
    assert pd_to_score([p_at_base], cfg)[0] == pytest.approx(600)
    # doubling the good:bad odds adds exactly PDO points
    p1 = 1 / (1 + 50)
    p2 = 1 / (1 + 100)
    assert pd_to_score([p2], cfg)[0] - pd_to_score([p1], cfg)[0] == pytest.approx(20)
    # factor and offset closed forms
    assert cfg.factor == pytest.approx(20 / np.log(2))
    assert cfg.offset == pytest.approx(600 - cfg.factor * np.log(50))
    grid = np.array([1e-4, 0.01, 0.1, 0.5, 0.9])
    np.testing.assert_allclose(score_to_pd(pd_to_score(grid, cfg), cfg), grid, rtol=1e-6)


def test_grade_monotone_in_pd():
    p = np.array([0.001, 0.005, 0.02, 0.04, 0.08, 0.15, 0.5])
    grades = grade_from_pd(p)
    assert list(grades) == ["A", "A", "B", "C", "D", "E", "F"]


def test_expected_loss_and_profit_identity():
    el = business.expected_loss([0.1, 0.2], 0.5, [1000, 2000])
    np.testing.assert_allclose(el, [50, 200])
    cfg = CostConfig(interest_margin=0.2, funding_cost=0.0, lgd=0.5, horizon_years=1.0)
    prof = business.expected_profit_per_applicant([0.1], [True], cfg, ead=1000.0)
    assert prof[0] == pytest.approx((1 - 0.1) * 0.2 * 1000 - 0.1 * 0.5 * 1000)
    rej = business.expected_profit_per_applicant([0.1], [False], cfg, ead=1000.0)
    assert rej[0] == 0.0


def test_optimal_threshold_picks_best_expected_profit():
    rng = np.random.default_rng(4)
    n = 5000
    p = rng.uniform(0.01, 0.8, n)
    y = (rng.random(n) < p).astype(int)
    cfg = CostConfig()
    best = business.optimal_threshold(y, p, cfg)
    tbl = business.strategy_table(y, p, cfg)
    assert best["expected_profit_per_applicant"] == pytest.approx(tbl["expected_profit_per_applicant"].max())
    assert 0 < best["approval_rate"] < 1


def test_ccf_ead_and_workout_lgd():
    assert engine.ccf_from_changes([100], [160], [200]) == pytest.approx(0.30)
    assert engine.ccf_from_changes([100], [300], [200]) == pytest.approx(1.0)  # clipped
    np.testing.assert_allclose(engine.ead(100, 50, 0.4), [120.0])
    # recovery 60 in year 1 with 10% discount on EAD 100 -> PV 54.545 -> LGD 0.4545
    res = engine.workout_lgd({1.0: 60.0}, ead=100.0, eir=0.10)
    assert res["lgd"] == pytest.approx(1 - 60 / 1.1 / 100)


def test_ecl_12m_and_lifetime_relations():
    e12 = engine.ecl_12m([0.05], [0.6], [1000.0], eir=0.12, timing_months=6.0)
    assert e12[0] == pytest.approx(0.05 * 0.6 * 1000 * (1.12 ** -0.5))
    life = engine.ecl_lifetime([0.05], [0.6], [1000.0], eir=0.12, years=3)
    assert life["ecl_lifetime"][0] > e12[0]
    assert 0.05 < life["lifetime_pd"][0] < 1
    # constant hazard: lifetime PD over 12 months equals the 12m PD by construction
    one_year = engine.ecl_lifetime([0.05], [0.6], [1000.0], eir=0.12, years=1)
    assert one_year["lifetime_pd"][0] == pytest.approx(0.05, rel=1e-6)


def test_ifrs9_staging_rules_and_portfolio_ecl():
    a = Assumptions()
    stage = engine.ifrs9_stage([0.02, 0.10, 0.02, 0.2, 0.05], [0.02, 0.02, 0.01, 0.05, 0.05],
                               [0, 0, 45, 0, 0], [False, False, False, True, False], a)
    assert list(stage) == [1, 2, 2, 3, 1]
    import pandas as pd
    df = pd.DataFrame({"pd": [0.01, 0.10, 0.5], "ead": [1000.0, 1000.0, 1000.0], "stage": [1, 2, 3]})
    out = engine.portfolio_ecl(df, a)
    assert out.loc[0, "ecl_recognised"] == pytest.approx(out.loc[0, "ecl_12m"])
    assert out.loc[1, "ecl_recognised"] == pytest.approx(out.loc[1, "ecl_lifetime"])
    # Stage 3 = defaulted (PD = 100%) -> LGD * EAD
    assert out.loc[2, "ecl_recognised"] == pytest.approx(a.default_lgd * 1000.0)
    assert out.loc[2, "ecl_recognised"] > out.loc[2, "ecl_lifetime"] > out.loc[1, "ecl_lifetime"]
    assert out.attrs["total_ecl"] == pytest.approx(out["ecl_recognised"].sum())
    # Custom column names must work without KeyError
    custom = pd.DataFrame({"my_pd": [0.05, 0.15], "my_ead": [500.0, 1500.0], "my_stage": [1, 3]})
    out_c = engine.portfolio_ecl(custom, a, pd_col="my_pd", ead_col="my_ead", stage_col="my_stage")
    assert out_c.loc[1, "ecl_recognised"] == pytest.approx(a.default_lgd * 1500.0)
    assert len(out_c.attrs["summary"]) == 2


def test_rwa_standardized_and_irb_formula_properties():
    rwa = engine.rwa_standardized([1000, 1000, 1000], ["A", "C", "F"])
    np.testing.assert_allclose(rwa, [500, 1000, 1500])
    pds = np.array([0.001, 0.01, 0.05, 0.2])
    irb = engine.irb_retail_other_capital(pds, 0.45)
    assert np.all(irb["capital_requirement_rate"] > 0)
    assert np.all(np.diff(irb["capital_requirement_rate"]) > 0)
    assert np.all(irb["correlation"] > 0.03) and np.all(irb["correlation"] < 0.16)
    np.testing.assert_allclose(irb["rwa_per_ead"], irb["capital_requirement_rate"] * 12.5)


def test_credit_policy_decisions():
    out = engine.credit_policy([0.02, 0.08, 0.30, 0.01], [680, 580, 450, 500],
                               [0.2, 0.3, 0.2, 0.7], [2.0, 2.0, 2.0, 2.0])
    assert list(out["decision"]) == ["APPROVE", "REFER", "DECLINE", "DECLINE"]
    assert "DTI" in out.iloc[3]["reason"] or "score" in out.iloc[3]["reason"]
