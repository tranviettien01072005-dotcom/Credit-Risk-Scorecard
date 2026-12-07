"""Unit, integration, and model quality gate tests for credit_scorecard."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from credit_scorecard.cli import run_training_pipeline
from credit_scorecard.data import build_specials_dict, load_dataset, split_dataset, summarize_data_quality
from credit_scorecard.metrics import (
    compute_calibration_table,
    compute_classification_metrics,
    compute_cutoff_table,
    compute_ks_statistic,
    compute_psi_score,
    psi_status,
)


def test_load_fico_heloc_target_direction():
    """Verify FICO HELOC target inversion sets 1=Default (higher ExternalRiskEstimate -> lower default rate)."""
    X, y = load_dataset("data/fico_heloc.csv.gz", "RiskPerformance", invert_target=True)
    assert X.shape == (10000, 22)
    assert set(y.unique()) == {0, 1}

    valid = X["ExternalRiskEstimate"] > 0
    low_risk_dr = y[valid & (X["ExternalRiskEstimate"] >= 80)].mean()
    high_risk_dr = y[valid & (X["ExternalRiskEstimate"] <= 65)].mean()
    assert low_risk_dr < high_risk_dr


def test_split_and_specials():
    """Verify stratified 60/20/20 split and credit bureau special code extraction."""
    X, y = load_dataset("data/fico_heloc.csv.gz", "RiskPerformance", invert_target=True)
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
