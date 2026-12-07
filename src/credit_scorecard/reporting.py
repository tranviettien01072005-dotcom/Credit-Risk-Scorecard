"""Automated Credit Risk Model Validation Report and Plotly diagnostic charts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import roc_curve


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a clean GitHub-Flavored Markdown table without external dependencies."""
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for _, row in df.iterrows():
        vals = [str(v) for v in row.values]
        rows.append("| " + " | ".join(vals) + " |")
    return "\n".join([header, sep, *rows])


def generate_diagnostic_plots(
    *,
    y_test: pd.Series,
    champ_prob_test: np.ndarray,
    chall_prob_test: np.ndarray,
    champ_scores_train: pd.Series,
    champ_scores_test: pd.Series,
    calibration_df: pd.DataFrame,
    plots_dir: Path,
) -> list[Path]:
    """Save interactive Plotly HTML diagnostic charts (ROC, KS, Score Distribution, Calibration)."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. ROC Curve (Champion vs Challenger)
    fpr_c, tpr_c, _ = roc_curve(y_test, champ_prob_test)
    fpr_g, tpr_g, _ = roc_curve(y_test, chall_prob_test)
    fig_roc = go.Figure()
    fig_roc.add_trace(go.Scatter(x=fpr_c, y=tpr_c, mode="lines", name="Champion (Scorecard)"))
    fig_roc.add_trace(go.Scatter(x=fpr_g, y=tpr_g, mode="lines", name="Challenger (LightGBM)"))
    fig_roc.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random", line=dict(dash="dash", color="grey")))
    fig_roc.update_layout(
        title="ROC Curve — Champion Scorecard vs Challenger LightGBM (Test)",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template="plotly_white",
    )
    p_roc = plots_dir / "roc_curve.html"
    fig_roc.write_html(str(p_roc))
    saved.append(p_roc)

    # 2. KS Curve
    order = np.argsort(champ_prob_test)
    y_sorted = np.asarray(y_test)[order]
    pct_pop = np.linspace(0, 1, len(y_sorted))
    cum_good = np.cumsum(1 - y_sorted) / max(np.sum(1 - y_sorted), 1)
    cum_bad = np.cumsum(y_sorted) / max(np.sum(y_sorted), 1)
    fig_ks = go.Figure()
    fig_ks.add_trace(go.Scatter(x=pct_pop, y=cum_good, mode="lines", name="Cumulative Non-Default (Good)"))
    fig_ks.add_trace(go.Scatter(x=pct_pop, y=cum_bad, mode="lines", name="Cumulative Default (Bad)"))
    fig_ks.update_layout(
        title="Kolmogorov-Smirnov (KS) Separation Curve — Champion Scorecard (Test)",
        xaxis_title="Population Percentile (Sorted by PD)",
        yaxis_title="Cumulative Proportion",
        template="plotly_white",
    )
    p_ks = plots_dir / "ks_curve.html"
    fig_ks.write_html(str(p_ks))
    saved.append(p_ks)

    # 3. Score Distribution (Train vs Test for PSI visual check)
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(x=champ_scores_train, histnorm="probability", name="Train", opacity=0.6, nbinsx=25))
    fig_dist.add_trace(go.Histogram(x=champ_scores_test, histnorm="probability", name="Test", opacity=0.6, nbinsx=25))
    fig_dist.update_layout(
        barmode="overlay",
        title="Credit Score Distribution — Train vs Test Stability",
        xaxis_title="Master Scale Credit Score",
        yaxis_title="Density",
        template="plotly_white",
    )
    p_dist = plots_dir / "score_distribution.html"
    fig_dist.write_html(str(p_dist))
    saved.append(p_dist)

    # 4. Decile Calibration Curve
    fig_cal = go.Figure()
    fig_cal.add_trace(
        go.Scatter(
            x=calibration_df["decile"],
            y=calibration_df["mean_pd"],
            mode="lines+markers",
            name="Predicted Mean PD",
        )
    )
    fig_cal.add_trace(
        go.Scatter(
            x=calibration_df["decile"],
            y=calibration_df["observed_dr"],
            mode="lines+markers",
            name="Observed Default Rate",
        )
    )
    fig_cal.update_layout(
        title="Decile Calibration — Predicted PD vs Observed Default Rate (Test)",
        xaxis_title="Score Decile (1 = Highest Risk, 10 = Lowest Risk)",
        yaxis_title="Default Rate",
        template="plotly_white",
    )
    p_cal = plots_dir / "calibration_curve.html"
    fig_cal.write_html(str(p_cal))
    saved.append(p_cal)

    return saved


def write_validation_report(
    *,
    output_dir: Path,
    data_summary: dict[str, Any],
    feature_selection_table: pd.DataFrame,
    regression_stats: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    score_psi: dict[str, Any],
    feature_psi_df: pd.DataFrame,
    calibration_df: pd.DataFrame,
    cutoff_df: pd.DataFrame,
    scorecard_points_df: pd.DataFrame,
    sample_decisions_df: pd.DataFrame,
    quality_gate_results: list[dict[str, Any]],
    vif_df: pd.DataFrame | None = None,
    logit_diag: dict[str, Any] | None = None,
    bootstrap_ci_df: pd.DataFrame | None = None,
    calibrator_df: pd.DataFrame | None = None,
    cost_cutoff_df: pd.DataFrame | None = None,
    stress_df: pd.DataFrame | None = None,
    fairness_audit: dict[str, Any] | None = None,
) -> Path:
    """Write an executive-ready Credit Risk Data Science Validation Report in Markdown + JSON metrics."""
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    all_passed = all(g["passed"] for g in quality_gate_results)
    verdict = "PASS" if all_passed else "FAIL"

    reg_display = regression_stats.reset_index().rename(columns={"index": "Feature"}).copy()
    for col in ["Coef.", "Std.Err", "z", "P>|z|"]:
        if col in reg_display.columns:
            reg_display[col] = reg_display[col].map(lambda v: f"{v:.4f}" if pd.notna(v) else "N/A")

    gate_df = pd.DataFrame(quality_gate_results)

    sections = [
        "# Credit Risk Scorecard — Data Science Validation Report",
        "",
        f"**Overall Quality Gate Verdict:** `{verdict}`",
        "",
        "> **Scope & Governance Notice:** Evaluated on FICO HELOC (OpenML #45026, 10,000 applications). "
        "No timestamp column exists for true Out-of-Time (OOT) validation, and no protected demographic attributes "
        "exist in the dataset. Expected Loss / Profit scenarios use explicit parameterized retail banking assumptions.",
        "",
        "## 1. Dataset & Data Quality Overview",
        "",
        f"- **Total observations:** {data_summary['n_rows']:,}",
        f"- **Candidate features:** {data_summary['n_features']}",
        f"- **Observed default rate:** {data_summary['default_rate']:.2%}",
        f"- **Missing cell rate:** {data_summary['missing_cell_rate']:.2%}",
        f"- **Credit bureau special code cell rate (`-9`, `-8`, `-7`):** {data_summary['special_code_cell_rate']:.2%}",
        "",
        "## 2. Quality Gates Summary",
        "",
        _df_to_markdown(gate_df),
        "",
        "## 3. Champion vs Challenger Benchmark (Train / Validation / Locked Test)",
        "",
        _df_to_markdown(benchmark_df),
        "",
    ]

    if bootstrap_ci_df is not None:
        sections += [
            "## 4. Champion Test Set Bootstrap 95% Confidence Intervals",
            "",
            _df_to_markdown(bootstrap_ci_df),
            "",
        ]

    sections += [
        "## 5. Feature Selection (IV, WoE Correlation & Suppressor Pruning)",
        "",
        _df_to_markdown(feature_selection_table),
        "",
        "## 6. Statistical & Regression Diagnostics",
        "",
        _df_to_markdown(reg_display),
        "",
    ]

    if logit_diag is not None:
        sections += [
            f"- **Statsmodels MLE Log-Likelihood:** `{logit_diag['log_likelihood']}` (Null: `{logit_diag['null_log_likelihood']}`)",
            f"- **McFadden Pseudo-R²:** `{logit_diag['mcfadden_pseudo_r2']}` | **AIC:** `{logit_diag['aic']}` | **BIC:** `{logit_diag['bic']}`",
            f"- **Likelihood Ratio Test:** `LLR = {logit_diag['llr_statistic']}`, `p = {logit_diag['llr_p_value']:.2e}`",
            "",
        ]

    if vif_df is not None:
        sections += [
            "### Multicollinearity Audit (VIF on WoE Features)",
            "",
            _df_to_markdown(vif_df),
            "",
        ]

    sections += [
        "## 7. Population Stability (Train vs Test PSI)",
        "",
        f"- **Master Scale Score PSI:** `{score_psi['psi']:.4f}` (`{score_psi['status']}`)",
        "",
        _df_to_markdown(feature_psi_df),
        "",
        "## 8. Decile Calibration & Rank Ordering (Test Set)",
        "",
        _df_to_markdown(calibration_df),
        "",
    ]

    if calibrator_df is not None:
        sections += [
            "### PD Calibration Benchmark (Fitted on Val → Evaluated on Locked Test)",
            "",
            _df_to_markdown(calibrator_df),
            "",
        ]

    sections += [
        "## 9. Credit Cutoff Strategy & Cost-Sensitive Expected Loss (Test Set)",
        "",
        _df_to_markdown(cost_cutoff_df if cost_cutoff_df is not None else cutoff_df),
        "",
    ]

    if stress_df is not None:
        sections += [
            "## 10. Macroeconomic Stress Testing (Test Set)",
            "",
            _df_to_markdown(stress_df),
            "",
        ]

    if fairness_audit is not None:
        sections += [
            "## 11. Fairness & Thin-File Segment Parity Audit",
            "",
            f"- **Note:** {fairness_audit['fairness_scope_note']}",
            f"- **Thin-File vs Standard Approval Ratio:** `{fairness_audit['thin_vs_standard_approval_ratio']}`",
            "",
            _df_to_markdown(fairness_audit["segment_parity_table"]),
            "",
        ]

    sections += [
        "## 12. Sample Applicant Scoring & Reason Codes (Test Set)",
        "",
        _df_to_markdown(sample_decisions_df),
        "",
        "## 13. Scorecard Points Table (PDO Master Scale)",
        "",
        _df_to_markdown(scorecard_points_df[["feature", "bin_index", "map", "woe", "coef", "Points"]].head(40)),
        "",
        "_Full scorecard points table saved to `artifacts/scorecard_points.csv` and bin boundaries to `artifacts/buckets.yml`._",
        "",
    ]

    report_path = reports_dir / "model_validation_report.md"
    report_path.write_text("\n".join(sections), encoding="utf-8")

    metrics_payload = {
        "verdict": verdict,
        "data_summary": data_summary,
        "score_psi": score_psi,
        "benchmark": benchmark_df.to_dict(orient="records"),
        "quality_gates": quality_gate_results,
    }
    (output_dir / "validation_metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    return report_path
