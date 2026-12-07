"""Unit, integration, SQL-equivalence, anti-leakage, Score-PD, and quality-gate tests for credit_scorecard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from credit_scorecard.cli import run_training_pipeline
from credit_scorecard.data import build_specials_dict, load_dataset, split_dataset, summarize_data_quality
from credit_scorecard.decisioning import (
    audit_fairness_and_segment_parity,
    compare_models_economic_value,
    compare_pd_calibrators,
    cost_sensitive_cutoff_analysis,
    evaluate_pd_prior_correction_scenarios,
    run_business_parameter_sensitivity,
    run_feature_sensitivity_testing,
    select_optimal_cutoff_on_val,
    validate_risk_grades_with_ci,
)
from credit_scorecard.explainability import (
    build_local_case_studies,
    compute_champion_vs_challenger_pdp_ice,
    compute_scorecard_shap_summary,
    compute_tree_shap_summary,
    verify_shap_additivity,
)
from credit_scorecard.metrics import (
    compute_calibration_table,
    compute_classification_metrics,
    compute_cutoff_table,
    compute_ks_statistic,
    compute_psi_score,
    psi_status,
)
from credit_scorecard.modeling import (
    SpecialCodeIndicatorTransformer,
    compute_permutation_importance_table,
    train_baseline_logistic,
    train_challenger_lgbm,
    train_champion_scorecard,
    train_nonneg_constrained_woe_lr,
)
from credit_scorecard.sql_analytics import run_credit_risk_sql_suite
from credit_scorecard.statistics import (
    bootstrap_metric_cis,
    compare_models_statistically,
    compute_vif_table,
    fit_statsmodels_logit_diagnostics,
    hosmer_lemeshow_test,
    repeated_cv_scorecard_stability,
    univariate_hypothesis_tests,
)


def test_target_validation_before_cast(tmp_path: Path):
    """Verify load_dataset rejects NaN, non-binary float, and string targets BEFORE int casting."""
    bad_float = tmp_path / "bad_float.csv"
    pd.DataFrame({"x": [1, 2, 3], "y": [0.0, 0.5, 1.0]}).to_csv(bad_float, index=False)
    with pytest.raises(ValueError, match="strictly binary"):
        load_dataset(bad_float, "y")

    bad_nan = tmp_path / "bad_nan.csv"
    pd.DataFrame({"x": [1, 2, 3], "y": [0, np.nan, 1]}).to_csv(bad_nan, index=False)
    with pytest.raises(ValueError, match="missing values"):
        load_dataset(bad_nan, "y")

    bad_str = tmp_path / "bad_str.csv"
    pd.DataFrame({"x": [1, 2, 3], "y": ["good", "bad", "good"]}).to_csv(bad_str, index=False)
    with pytest.raises(ValueError, match="numeric binary"):
        load_dataset(bad_str, "y")


def test_load_fico_heloc_target_direction_and_integrity():
    """Verify FICO HELOC target inversion sets 1=Default and integrity audit detects all-(-9) rows."""
    X, y = load_dataset("data/raw/fico_heloc.csv.gz", "RiskPerformance", invert_target=True)
    assert X.shape == (10000, 22)
    assert set(y.unique()) == {0, 1}

    valid = X["ExternalRiskEstimate"] > 0
    low_risk_dr = y[valid & (X["ExternalRiskEstimate"] >= 80)].mean()
    high_risk_dr = y[valid & (X["ExternalRiskEstimate"] <= 65)].mean()
    assert low_risk_dr < high_risk_dr

    dq = summarize_data_quality(X, y, {"NoBureauRecord": [-9], "NoUsableTrades": [-8], "ConditionNotMet": [-7]})
    assert dq["all_neg9_no_bureau_rows"] == 557
    assert dq["unseen_negative_codes"] == []


def test_split_specials_and_no_leakage():
    """Verify stratified 60/20/20 split and SpecialCodeIndicatorTransformer fits strictly on train."""
    X, y = load_dataset("data/raw/fico_heloc.csv.gz", "RiskPerformance", invert_target=True)
    split = split_dataset(X, y, val_size=0.20, test_size=0.20, random_state=42)

    assert len(split.X_train) == 6000
    assert len(split.X_val) == 2000
    assert len(split.X_test) == 2000
    assert abs(split.y_train.mean() - split.y_test.mean()) < 0.01

    tr = SpecialCodeIndicatorTransformer(special_values=(-9, -8, -7)).fit(split.X_train)
    X_tr_enc = tr.transform(split.X_train)
    X_te_enc = tr.transform(split.X_test)
    assert list(X_tr_enc.columns) == list(X_te_enc.columns)
    assert "ExternalRiskEstimate__is_special_-9" in X_tr_enc.columns
    assert "MSinceMostRecentDelq__is_special_-7" in X_tr_enc.columns


def test_metrics_ks_gini_psi_and_tables():
    """Verify Gini, KS, AP vs trapezoidal PR-AUC, constant PSI, calibration, and cutoff tables."""
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 500 + [1] * 500)
    y_prob = np.concatenate([rng.uniform(0.05, 0.45, 500), rng.uniform(0.55, 0.95, 500)])
    scores = 600 - 20 * np.log(y_prob / (1 - y_prob)) / np.log(2)

    metrics = compute_classification_metrics(y_true, y_prob)
    assert metrics["roc_auc"] == 1.0
    assert metrics["gini"] == 1.0
    assert metrics["average_precision"] == 1.0
    assert metrics["pr_auc_trapezoidal"] == 1.0
    ks, _ = compute_ks_statistic(y_true, y_prob)
    assert ks == 1.0

    # Constant distribution shift MUST trigger Drift (not 0.0)
    assert compute_psi_score(np.full(100, 600.0), np.full(100, 600.0))["psi"] == 0.0
    assert compute_psi_score(np.full(100, 600.0), np.full(100, 700.0))["status"] == "Drift"
    assert psi_status(0.15) == "Monitor"

    cal_df = compute_calibration_table(y_true, y_prob, scores, n_bins=10)
    assert len(cal_df) == 10
    assert cal_df["observed_dr"].iloc[0] >= cal_df["observed_dr"].iloc[-1]

    cut_df = compute_cutoff_table(y_true, scores)
    assert len(cut_df) >= 5
    assert (cut_df["approval_rate"] + cut_df["rejection_rate"]).round(4).eq(1.0).all()


def test_sql_exact_equivalence_with_pandas():
    """Verify every DuckDB SQL query matches independent Pandas ground truth (weighted rates & tie-safe bands)."""
    X, y = load_dataset("data/raw/fico_heloc.csv.gz", "RiskPerformance", invert_target=True)
    sql_res = run_credit_risk_sql_suite(X, y, "sql/credit_risk_analytics.sql")
    assert set(sql_res.keys()) == {
        "portfolio_overview",
        "risk_band_segmentation",
        "utilization_x_delinquency_matrix",
        "bureau_tier_monotonicity_analysis",
        "bureau_approval_cutoff_strategy",
    }

    # 1. Portfolio overview equivalence
    ov = sql_res["portfolio_overview"].iloc[0]
    assert int(ov["total_applicants"]) == len(X)
    assert int(ov["total_defaults"]) == int(y.sum())
    assert np.isclose(ov["portfolio_default_rate"], y.mean(), atol=1e-4)

    # 2. Weighted bad rate in utilization_x_delinquency_matrix (exact applicant-weighted check)
    mat = sql_res["utilization_x_delinquency_matrix"]
    high_mask = X["NetFractionRevolvingBurden"] >= 60
    pd_high_weighted_dr = float(y[high_mask].mean())
    sql_high_weighted_dr = float(mat.loc[mat["util_tier"] == "High (60%+)", "util_tier_weighted_dr"].iloc[0])
    assert np.isclose(sql_high_weighted_dr, pd_high_weighted_dr, atol=1e-4)

    # 3. Tie-safe non-overlapping ExternalRiskEstimate tiers
    tiers = sql_res["bureau_tier_monotonicity_analysis"]
    assert len(tiers) == 8
    for i in range(len(tiers) - 1):
        assert tiers["max_ere"].iloc[i] < tiers["min_ere"].iloc[i + 1]
    assert np.isclose(tiers["cum_bad_capture_pct"].iloc[-1], 100.0, atol=0.05)

    # 4. Approval cutoff SQL equivalence with Pandas
    cut_sql = sql_res["bureau_approval_cutoff_strategy"]
    valid = X["ExternalRiskEstimate"] > 0
    for _, row in cut_sql.iterrows():
        c = int(row["ere_cutoff"])
        app = valid & (X["ExternalRiskEstimate"] >= c)
        assert int(row["approved_cnt"]) == int(app.sum())
        assert np.isclose(row["approved_bad_rate"], y[app].mean(), atol=1e-4)


def test_score_pd_consistency_unmapped_guard_and_all_ds_modules():
    """Verify Score-PD consistency, unmapped-bucket loud error, non-neg constrained LR, XAI, decisioning & CV stability."""
    with open("configs/scorecard_config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    X, y = load_dataset(cfg["dataset"]["path"], cfg["dataset"]["target_col"], invert_target=True)
    split = split_dataset(X, y, val_size=0.20, test_size=0.20, random_state=42)
    specials = build_specials_dict(split.X_train, cfg["dataset"]["special_codes"])

    # Univariate hypothesis tests with Rank-Biserial effect size
    ht_df = univariate_hypothesis_tests(split.X_train, split.y_train, special_values=[-9, -8, -7])
    assert "rank_biserial_r" in ht_df.columns
    assert ht_df.loc[ht_df["feature"] == "ExternalRiskEstimate", "rank_biserial_r"].iloc[0] < -0.3

    # Champion & Constrained Non-Negative WoE LR
    champion = train_champion_scorecard(split.X_train, split.y_train, specials, cfg, prune_suppressors=True)
    assert (champion.model.coef_[0] >= 0).all()

    nonneg = train_nonneg_constrained_woe_lr(split.X_train, split.y_train, specials, cfg)
    assert (nonneg.coef_ >= -1e-9).all()
    assert nonneg.predict_proba(split.X_test).shape == (2000, 2)

    # Score-PD rounding consistency
    rnd = champion.rounding_error_summary(split.X_test)
    assert rnd["score_exact_corr"] > 0.999
    assert rnd["max_abs_diff_pts"] <= rnd["theoretical_max_bound_pts"]

    # Loud error on unmapped bucket (never silently skip NaN!)
    bad_feat = champion.selected_features[0]
    orig_mapper = dict(champion.scorecard_points.points_mapper[bad_feat])
    try:
        champion.scorecard_points.points_mapper[bad_feat].pop(0, None)
        with pytest.raises(ValueError, match="Unmapped bucket IDs"):
            champion.score(split.X_test)
    finally:
        champion.scorecard_points.points_mapper[bad_feat] = orig_mapper

    # VIF & Statsmodels MLE diagnostics
    X_tr_woe = champion.woe_transform(split.X_train)
    assert (compute_vif_table(X_tr_woe)["vif"] < 10.0).all()
    diag = fit_statsmodels_logit_diagnostics(X_tr_woe, split.y_train)
    assert diag["mcfadden_pseudo_r2"] > 0.15

    # Active bagging check on LightGBM
    lgb_m = train_challenger_lgbm(split.X_train, split.y_train, split.X_val, split.y_val, random_state=42)
    assert lgb_m.get_params()["subsample_freq"] == 1

    # Paired DeLong & Paired Bootstrap
    p_val = champion.predict_proba(split.X_val)
    p_test = champion.predict_proba(split.X_test)
    s_val = champion.score(split.X_val)
    s_test = champion.score(split.X_test)
    base_lr = train_baseline_logistic(split.X_train, split.y_train, random_state=42)

    paired = compare_models_statistically(
        split.y_test,
        p_test,
        {"Baseline LR": base_lr.predict_proba(split.X_test)[:, 1]},
        n_bootstrap=50,
        random_state=42,
    )
    assert len(paired) == 1
    assert len(bootstrap_metric_cis(split.y_test, p_test, n_bootstrap=50, random_state=42)) == 5
    assert hosmer_lemeshow_test(split.y_test, p_test)["hl_statistic"] >= 0

    # Calibration, Cutoff (incl. Approve-All & Reject-All), Prior Correction, Sensitivity, Risk-Grade CI, Fairness
    cal_df, _ = compare_pd_calibrators(split.y_val, p_val, split.y_test, p_test)
    assert {"cal_intercept", "cal_slope"}.issubset(cal_df.columns)

    cost_df = cost_sensitive_cutoff_analysis(split.y_test, p_test, s_test)
    assert {"Approve-All", "Reject-All"}.issubset(set(cost_df["policy"]))

    opt_val = select_optimal_cutoff_on_val(split.y_val, p_val, s_val)
    econ_cmp = compare_models_economic_value(
        split.y_val,
        split.y_test,
        {
            "Champion": (p_val, p_test),
            "LGBM": (lgb_m.predict_proba(split.X_val)[:, 1], lgb_m.predict_proba(split.X_test)[:, 1]),
        },
    )
    assert len(econ_cmp) == 2

    prior_df = evaluate_pd_prior_correction_scenarios(p_test)
    assert prior_df.loc[prior_df["target_portfolio_prior"] == 0.05, "mean_adjusted_pd"].iloc[0] < 0.15

    sens_biz = run_business_parameter_sensitivity(split.y_test, p_test, s_test, cutoff_score=opt_val["cutoff_score"])
    assert len(sens_biz) == 9

    rg_ci = validate_risk_grades_with_ci(champion, split.X_test, split.y_test)
    assert (rg_ci["dr_ci_95_low"] <= rg_ci["observed_dr"]).all()
    assert (rg_ci["observed_dr"] <= rg_ci["dr_ci_95_high"]).all()

    stress_df = run_feature_sensitivity_testing(champion, split.X_test, approval_cutoff=opt_val["cutoff_score"])
    assert (
        stress_df.loc[stress_df["scenario"] == "Severe Bureau Deterioration", "mean_pd"].iloc[0]
        > stress_df.loc[stress_df["scenario"] == "Baseline (Unperturbed)", "mean_pd"].iloc[0]
    )

    fair = audit_fairness_and_segment_parity(
        champion, split.X_test, split.y_test, approval_cutoff=opt_val["cutoff_score"]
    )
    assert fair["protected_attributes_found"] == []
    assert {"roc_auc", "brier_score", "approval_rate"}.issubset(fair["segment_parity_table"].columns)

    # XAI: SHAP additivity, separate Champion vs Challenger PDP/ICE, local case studies, permutation importance
    shap_audit = verify_shap_additivity(champion, lgb_m, split.X_train, split.X_test)
    assert shap_audit["champion_additive_exact"] is True
    assert shap_audit["challenger_additive_exact"] is True

    sc_shap, _, _ = compute_scorecard_shap_summary(champion, split.X_train, split.X_test, max_samples=80)
    tree_shap, _, _ = compute_tree_shap_summary(lgb_m, split.X_test, max_samples=80)
    assert len(sc_shap) == len(champion.selected_features)
    assert len(tree_shap) == 22

    pdp_both = compute_champion_vs_challenger_pdp_ice(
        champion, lgb_m, split.X_test, "ExternalRiskEstimate", grid_resolution=8, n_ice_samples=15
    )
    assert len(pdp_both["champion"]["pdp"]) == 8
    assert len(pdp_both["challenger"]["pdp"]) == 8

    cases = build_local_case_studies(champion, split.X_test, split.y_test)
    assert len(cases) == 3

    perm = compute_permutation_importance_table(
        champion.model, split.X_val[champion.selected_features], split.y_val, n_repeats=3, random_state=42
    )
    assert len(perm) == len(champion.selected_features)

    # Leak-free in-fold CV stability check (2 splits x 1 repeat for fast unit test)
    folds_df, stab_df = repeated_cv_scorecard_stability(
        split.X_train.head(1200),
        split.y_train.head(1200),
        cfg["dataset"]["special_codes"],
        cfg,
        n_splits=2,
        n_repeats=1,
        random_state=42,
    )
    assert len(folds_df) == 2
    assert (stab_df["sign_flips"] == 0).all()


def test_end_to_end_pipeline_and_quality_gates(tmp_path: Path):
    """Run full 6-model pipeline with fast test config and verify governance artifacts & quality gates."""
    with open("configs/scorecard_config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["output_dir"] = str(tmp_path)
    cfg["tuning"]["optuna_trials"] = 3
    cfg["tuning"]["cv_splits"] = 3
    cfg["tuning"]["bootstrap_resamples"] = 100

    tmp_cfg = tmp_path / "config.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    result = run_training_pipeline(tmp_cfg)

    assert result["all_passed"] is True
    assert result["test_metrics"]["roc_auc"] >= 0.74
    assert result["test_metrics"]["ks"] >= 0.35
    assert result["score_psi"]["psi"] < 0.25

    assert (tmp_path / "buckets.yml").exists()
    assert (tmp_path / "scorecard_points.csv").exists()
    assert (tmp_path / "validation_metrics.json").exists()
    assert (tmp_path / "reports" / "model_validation_report.md").exists()
    for plot_name in ["roc_curve.html", "ks_curve.html", "score_distribution.html", "calibration_curve.html"]:
        assert (tmp_path / "plots" / plot_name).exists()

    pts = pd.read_csv(tmp_path / "scorecard_points.csv")
    ere = pts[(pts["feature"] == "ExternalRiskEstimate") & (pts["bin_index"] >= 0)].sort_values("bin_index")
    assert ere["Points"].iloc[-1] > ere["Points"].iloc[0]
