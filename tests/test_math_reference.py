"""Mathematical correctness & library-equivalence tests for first-principles reference implementations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from sklearn.metrics import auc as sk_auc
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

from credit_scorecard.math_reference import (
    calibration_metrics_reference,
    delong_paired_auc_test,
    expected_loss_profit_reference,
    logistic_regression_mle_reference,
    paired_bootstrap_diff_reference,
    pd_prior_correction_reference,
    pdo_scaling_reference,
    psi_reference,
    roc_auc_gini_ks_reference,
    stable_sigmoid,
    vif_reference,
    woe_iv_reference,
)


def test_woe_and_iv_ground_truth_and_sign_invariance():
    """Verify exact WoE/IV values on analytical ground truth and confirm IV is sign-invariant."""
    bins = np.array(["A"] * 60 + ["B"] * 40)
    # Total Bad = 50 (40 in A, 10 in B); Total Good = 50 (20 in A, 30 in B)
    y = np.array([1] * 40 + [0] * 20 + [1] * 10 + [0] * 30)

    tbl_bg, iv_bg = woe_iv_reference(bins, y, smoothing=0.0, sign_convention="bad_over_good")
    tbl_gb, iv_gb = woe_iv_reference(bins, y, smoothing=0.0, sign_convention="good_over_bad")

    # Analytical: A -> p_b=0.8, p_g=0.4 -> ln(2); B -> p_b=0.2, p_g=0.6 -> ln(1/3)
    expected_iv = (0.8 - 0.4) * np.log(2.0) + (0.2 - 0.6) * np.log(1.0 / 3.0)
    assert np.isclose(iv_bg, expected_iv, atol=1e-10)
    assert np.isclose(iv_bg, iv_gb, atol=1e-12)
    assert np.isclose(tbl_bg.loc[tbl_bg["bin"] == "A", "woe"].iloc[0], np.log(2.0), atol=1e-10)
    assert np.isclose(tbl_gb.loc[tbl_gb["bin"] == "A", "woe"].iloc[0], -np.log(2.0), atol=1e-10)

    # Zero-event bin raises when smoothing=0, succeeds with Laplace smoothing > 0
    y_pure = np.array([1] * 10 + [0] * 10)
    b_pure = np.array(["pure_bad"] * 10 + ["pure_good"] * 10)
    with pytest.raises(ZeroDivisionError):
        woe_iv_reference(b_pure, y_pure, smoothing=0.0)
    _, iv_smooth = woe_iv_reference(b_pure, y_pure, smoothing=0.5)
    assert iv_smooth > 0.0


def test_logistic_mle_matches_statsmodels_exact():
    """Verify Newton-Raphson MLE coefficients, SEs, z-stats, p-values, and log-likelihood match statsmodels."""
    rng = np.random.default_rng(7)
    X = rng.normal(size=(800, 3))
    true_beta = np.array([-0.4, 1.1, -0.8, 0.5])
    probs = stable_sigmoid(np.column_stack([np.ones(800), X]) @ true_beta)
    y = rng.binomial(1, probs)

    ref = logistic_regression_mle_reference(X, y, l2_reg=0.0)
    sm_res = sm.Logit(y, sm.add_constant(X)).fit(disp=False)

    assert ref["converged"] is True
    assert np.allclose(ref["beta"], sm_res.params, atol=1e-6)
    assert np.allclose(ref["std_err"], sm_res.bse, atol=1e-6)
    assert np.allclose(ref["z_stat"], sm_res.tvalues, atol=1e-5)
    assert np.allclose(ref["p_value"], sm_res.pvalues, atol=1e-5)
    assert np.isclose(ref["log_likelihood"], sm_res.llf, atol=1e-6)
    assert np.isclose(ref["mcfadden_r2"], sm_res.prsquared, atol=1e-6)


def test_roc_auc_gini_ks_ap_and_pr_auc_match_sklearn():
    """Verify exact equivalence with scikit-learn including ties and AP vs trapezoidal PR-AUC distinction."""
    rng = np.random.default_rng(123)
    y = rng.binomial(1, 0.4, size=400)
    # Include deliberate ties to test mid-rank handling
    scores = np.round(rng.uniform(0.0, 1.0, size=400), 2)

    ref = roc_auc_gini_ks_reference(y, scores)
    sk_roc = roc_auc_score(y, scores)
    sk_ap = average_precision_score(y, scores)
    prec, rec, _ = precision_recall_curve(y, scores)
    sk_pr_trapz = sk_auc(rec, prec)

    assert np.isclose(ref["roc_auc"], sk_roc, atol=1e-10)
    assert np.isclose(ref["gini"], 2.0 * sk_roc - 1.0, atol=1e-10)
    assert np.isclose(ref["average_precision"], sk_ap, atol=1e-10)
    assert np.isclose(ref["pr_auc_trapezoidal"], sk_pr_trapz, atol=1e-10)


def test_psi_constant_distribution_and_drift_detection():
    """Verify PSI detects shifts on constant distributions (regression test for previous 0.0 bug)."""
    const_600 = np.full(200, 600.0)
    const_700 = np.full(200, 700.0)

    same = psi_reference(const_600, const_600)
    assert same["psi"] == 0.0
    assert same["status"] == "Stable"

    shifted = psi_reference(const_600, const_700)
    assert shifted["psi"] > 1.0
    assert shifted["status"] == "Drift"

    rng = np.random.default_rng(0)
    a = rng.normal(600, 30, size=2000)
    b = rng.normal(600, 30, size=2000)
    c = rng.normal(650, 30, size=2000)
    assert psi_reference(a, b)["status"] == "Stable"
    assert psi_reference(a, c)["status"] == "Drift"


def test_vif_matches_statsmodels():
    """Verify exact OLS VIF reference matches statsmodels variance_inflation_factor."""
    rng = np.random.default_rng(11)
    x1 = rng.normal(size=500)
    x2 = 0.8 * x1 + rng.normal(scale=0.5, size=500)
    x3 = rng.normal(size=500)
    df = pd.DataFrame({"x1": x1, "x2": x2, "x3": x3})

    ref_df = vif_reference(df).set_index("feature")
    X_const = sm.add_constant(df)
    for idx, col in enumerate(df.columns, start=1):
        sm_vif = variance_inflation_factor(X_const.values, idx)
        assert np.isclose(ref_df.loc[col, "vif"], sm_vif, atol=1e-3)


def test_brier_murphy_ece_and_cox_calibration():
    """Verify Brier matches sklearn, Murphy identity holds, and perfectly calibrated probs yield slope ~ 1."""
    rng = np.random.default_rng(99)
    p = rng.uniform(0.05, 0.95, size=3000)
    y = rng.binomial(1, p)

    cal = calibration_metrics_reference(y, p, n_bins=10)
    assert np.isclose(cal["brier_score"], brier_score_loss(y, p), atol=1e-10)
    # Murphy decomposition holds approximately (exact up to within-bin variance)
    murphy_sum = cal["brier_reliability"] - cal["brier_resolution"] + cal["brier_uncertainty"]
    assert abs(cal["brier_score"] - murphy_sum) < 0.01
    assert abs(cal["calibration_intercept_citl"]) < 0.12
    assert 0.88 < cal["calibration_slope"] < 1.12


def test_pdo_scaling_prior_correction_and_expected_loss():
    """Verify PDO doubling property, Bayes prior shift rank-invariance, and analytical break-even PD."""
    # PDO: doubling Good:Bad odds (1:1 -> 2:1 -> 4:1) adds exactly +PDO points each time
    p_odds = np.array([1 / 2, 1 / 3, 1 / 5])  # Good:Bad odds = 1, 2, 4
    scores, _, _ = pdo_scaling_reference(p_odds, pdo=20.0, ref_score=600.0, ref_odds=1.0)
    assert np.allclose(scores, [600.0, 620.0, 640.0], atol=1e-9)

    # Prior correction preserves rank-order & shifts mean PD toward target prior
    rng = np.random.default_rng(5)
    p_sample = rng.beta(2, 2, size=5000)  # mean = 0.50
    p_prod = pd_prior_correction_reference(p_sample, sample_prior=0.50, target_prior=0.05)
    assert np.all(np.argsort(p_sample) == np.argsort(p_prod))
    assert p_prod.mean() < 0.12

    # Expected Profit == 0 exactly at break-even PD = m / (m + LGD)
    econ = expected_loss_profit_reference(
        np.array([0.12 / (0.12 + 0.45)]), ead=10_000.0, lgd=0.45, profit_margin_good=0.12
    )
    assert np.isclose(econ["ep_per_loan"][0], 0.0, atol=1e-9)


def test_paired_delong_and_paired_bootstrap():
    """Verify DeLong detects clear AUC superiority and finds p > 0.05 on identical models."""
    rng = np.random.default_rng(21)
    y = rng.binomial(1, 0.5, size=600)
    p_strong = stable_sigmoid(1.8 * (y - 0.5) + rng.normal(scale=0.6, size=600))
    p_weak = stable_sigmoid(0.4 * (y - 0.5) + rng.normal(scale=0.9, size=600))

    same = delong_paired_auc_test(y, p_strong, p_strong)
    assert same["auc_diff"] == 0.0
    assert same["significant_5pct"] is False

    diff = delong_paired_auc_test(y, p_strong, p_weak)
    assert diff["auc_diff"] > 0.10
    assert diff["significant_5pct"] is True

    pb = paired_bootstrap_diff_reference(y, p_strong, p_weak, n_bootstrap=300, random_state=42)
    auc_row = pb.loc[pb["metric"] == "Delta ROC-AUC (A-B)"].iloc[0]
    assert bool(auc_row["ci_excludes_zero"]) is True
