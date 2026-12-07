"""Unit, integration, and model quality gate tests for credit_scorecard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from credit_scorecard.cli import run_training_pipeline
from credit_scorecard.data import build_specials_dict, load_dataset, split_dataset, summarize_data_quality
from credit_scorecard.decisioning import (
    audit_fairness_and_segment_parity,
    compare_pd_calibrators,
    cost_sensitive_cutoff_analysis,
    run_macro_stress_testing,
)
from credit_scorecard.explainability import compute_pdp_ice, compute_scorecard_shap_summary, compute_tree_shap_summary
from credit_scorecard.metrics import (
    compute_calibration_table,
    compute_classification_metrics,
    compute_cutoff_table,
    compute_ks_statistic,
    compute_psi_score,
    psi_status,
)
from credit_scorecard.modeling import (
    compute_permutation_importance_table,
    train_baseline_logistic,
    train_challenger_lgbm,
    train_champion_scorecard,
)
from credit_scorecard.sql_analytics import run_credit_risk_sql_suite
from credit_scorecard.statistics import (
    bootstrap_metric_cis,
    compute_vif_table,
    fit_statsmodels_logit_diagnostics,
    hosmer_lemeshow_test,
    univariate_hypothesis_tests,
)


def test_load_fico_heloc_target_direction():
    """Verify FICO HELOC target inversion sets 1=Default (higher ExternalRiskEstimate -> lower default rate)."""
    X, y = load_dataset("data/raw/fico_heloc.csv.gz", "RiskPerformance", invert_target=True)
    assert X.shape == (10000, 22)
    assert set(y.unique()) == {0, 1}

    valid = X["ExternalRiskEstimate"] > 0
    low_risk_dr = y[valid & (X["ExternalRiskEstimate"] >= 80)].mean()
    high_risk_dr = y[valid & (X["ExternalRiskEstimate"] <= 65)].mean()
    assert low_risk_dr < high_risk_dr


def test_split_and_specials():
    """Verify stratified 60/20/20 split and credit bureau special code extraction."""
    X, y = load_dataset("data/raw/fico_heloc.csv.gz", "RiskPerformance", invert_target=True)
    split = split_dataset(X, y, val_size=0.20, test_size=0.20, random_state=42)

    assert len(split.X_train) == 6000
    assert len(split.X_val) == 2000
    assert len(split.X_test) == 2000
    assert abs(split.y_train.mean() - split.y_test.mean()) < 0.01

    special_codes = {"NoBureauRecord": [-9], "NoUsableTrades": [-8], "ConditionNotMet": [-7]}
    specials = build_specials_dict(split.X_train, special_codes)
    assert "ExternalRiskEstimate" in specials
    assert specials["ExternalRiskEstimate"]["NoBureauRecord"] == [-9]

    dq = summarize_data_quality(X, y, special_codes)
    assert dq["n_rows"] == 10000
    assert dq["special_code_cell_rate"] > 0.05


def test_metrics_ks_gini_psi_and_tables():
    """Verify mathematical correctness of Gini, KS, PSI, calibration, and cutoff tables."""
    rng = np.random.default_rng(42)
    y_true = np.array([0] * 500 + [1] * 500)
    y_prob = np.concatenate([rng.uniform(0.05, 0.45, 500), rng.uniform(0.55, 0.95, 500)])
    scores = 600 - 20 * np.log(y_prob / (1 - y_prob)) / np.log(2)

    metrics = compute_classification_metrics(y_true, y_prob)
    assert metrics["roc_auc"] == 1.0
    assert metrics["gini"] == 1.0
    ks, _ = compute_ks_statistic(y_true, y_prob)
    assert ks == 1.0

    # Identical distributions -> PSI == 0 (Stable)
    psi_same = compute_psi_score(scores, scores)
    assert psi_same["psi"] == 0.0
    assert psi_same["status"] == "Stable"

    # Shifted distribution -> Drift
    psi_shifted = compute_psi_score(scores, scores + 100.0)
    assert psi_shifted["psi"] >= 0.25
    assert psi_shifted["status"] == "Drift"
    assert psi_status(0.15) == "Monitor"

    cal_df = compute_calibration_table(y_true, y_prob, scores, n_bins=10)
    assert len(cal_df) == 10
    assert cal_df["observed_dr"].iloc[0] >= cal_df["observed_dr"].iloc[-1]

    cut_df = compute_cutoff_table(y_true, scores)
    assert len(cut_df) >= 5
    assert (cut_df["approval_rate"] + cut_df["rejection_rate"]).round(4).eq(1.0).all()


def test_end_to_end_pipeline_and_quality_gates(tmp_path: Path):
    """Run full Champion/Challenger pipeline and verify governance artifacts, monotonicity, and quality gates."""
    with open("configs/scorecard_config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["output_dir"] = str(tmp_path)

    tmp_cfg = tmp_path / "config.yaml"
    tmp_cfg.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    result = run_training_pipeline(tmp_cfg)

    assert result["all_passed"] is True
    assert result["test_metrics"]["roc_auc"] >= 0.74
    assert result["test_metrics"]["ks"] >= 0.35
    assert result["score_psi"]["psi"] < 0.25

    # Governance & reporting artifacts exist
    assert (tmp_path / "buckets.yml").exists()
    assert (tmp_path / "scorecard_points.csv").exists()
    assert (tmp_path / "validation_metrics.json").exists()
    assert (tmp_path / "reports" / "model_validation_report.md").exists()
    for plot_name in ["roc_curve.html", "ks_curve.html", "score_distribution.html", "calibration_curve.html"]:
        assert (tmp_path / "plots" / plot_name).exists()

    # Verify domain direction: higher ExternalRiskEstimate bin -> higher Scorecard Points
    pts = pd.read_csv(tmp_path / "scorecard_points.csv")
    ere = pts[(pts["feature"] == "ExternalRiskEstimate") & (pts["bin_index"] >= 0)].sort_values("bin_index")
    assert ere["Points"].iloc[-1] > ere["Points"].iloc[0]


def test_sql_analytics_and_statistics():
    """Verify DuckDB SQL analytics suite and non-parametric statistical tests."""
    X, y = load_dataset("data/raw/fico_heloc.csv.gz", "RiskPerformance", invert_target=True)

    sql_res = run_credit_risk_sql_suite(X, y, "sql/credit_risk_analytics.sql")
    assert set(sql_res.keys()) == {
        "portfolio_overview",
        "risk_band_segmentation",
        "utilization_x_delinquency_matrix",
        "bureau_decile_window_analysis",
    }
    assert int(sql_res["portfolio_overview"]["total_applicants"].iloc[0]) == 10000
    assert len(sql_res["bureau_decile_window_analysis"]) == 10

    ht_df = univariate_hypothesis_tests(X, y, special_values=[-9, -8, -7])
    assert len(ht_df) == 22
    assert bool(ht_df.loc[ht_df["feature"] == "ExternalRiskEstimate", "significant_5pct"].iloc[0]) is True


def test_xai_calibration_stress_and_fairness():
    """Verify SHAP, PDP/ICE, VIF, Logit diagnostics, PD calibration, Expected Loss, stress testing, and fairness."""
    with open("configs/scorecard_config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    X, y = load_dataset(cfg["dataset"]["path"], cfg["dataset"]["target_col"], invert_target=True)
    split = split_dataset(X, y, val_size=0.20, test_size=0.20, random_state=42)
    specials = build_specials_dict(split.X_train, cfg["dataset"]["special_codes"])

    baseline = train_baseline_logistic(split.X_train, split.y_train, random_state=42)
    assert baseline.predict_proba(split.X_test).shape == (2000, 2)

    champion = train_champion_scorecard(split.X_train, split.y_train, specials, cfg, prune_suppressors=True)
    assert (champion.model.coef_[0] >= 0).all()

    X_tr_woe = champion.woe_transform(split.X_train)
    vif_df = compute_vif_table(X_tr_woe)
    assert (vif_df["vif"] < 10.0).all()

    diag = fit_statsmodels_logit_diagnostics(X_tr_woe, split.y_train)
    assert diag["mcfadden_pseudo_r2"] > 0.15

    p_val = champion.predict_proba(split.X_val)
    p_test = champion.predict_proba(split.X_test)
    s_test = champion.score(split.X_test)

    ci_df = bootstrap_metric_cis(split.y_test, p_test, n_bootstrap=30, random_state=42)
    assert set(ci_df["metric"]) == {"ROC-AUC", "Gini", "KS", "PR-AUC"}

    hl = hosmer_lemeshow_test(split.y_test, p_test)
    assert hl["hl_statistic"] >= 0

    cal_df, _ = compare_pd_calibrators(split.y_val, p_val, split.y_test, p_test)
    assert len(cal_df) == 3

    cost_df = cost_sensitive_cutoff_analysis(split.y_test, p_test, s_test)
    assert len(cost_df) > 0

    stress_df = run_macro_stress_testing(champion, split.X_test, approval_cutoff=610)
    assert (
        stress_df.loc[stress_df["scenario"] == "Severe Recession", "mean_pd"].iloc[0]
        > stress_df.loc[stress_df["scenario"] == "Baseline (Current)", "mean_pd"].iloc[0]
    )

    fair = audit_fairness_and_segment_parity(champion, split.X_test, split.y_test, approval_cutoff=610)
    assert fair["protected_attributes_found"] == []
    assert len(fair["segment_parity_table"]) == 2

    perm_df = compute_permutation_importance_table(
        champion.model, split.X_val[champion.selected_features], split.y_val, n_repeats=3, random_state=42
    )
    assert len(perm_df) == len(champion.selected_features)

    sc_shap, _, _ = compute_scorecard_shap_summary(champion, split.X_train, split.X_test, max_samples=100)
    assert len(sc_shap) == len(champion.selected_features)

    lgb_m = train_challenger_lgbm(split.X_train, split.y_train, split.X_val, split.y_val, random_state=42)
    tree_shap, _, _ = compute_tree_shap_summary(lgb_m, split.X_test, max_samples=100)
    assert len(tree_shap) == 22

    pdp_res = compute_pdp_ice(lgb_m, split.X_test, "ExternalRiskEstimate", grid_resolution=10, n_ice_samples=20)
    assert len(pdp_res["pdp"]) == 10
