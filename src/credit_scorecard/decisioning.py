"""PD Calibration, Prior Correction, Cost-Sensitive Policy Optimization, Sensitivity Testing & Segment Parity."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from credit_scorecard.math_reference import (
    calibration_metrics_reference,
    expected_loss_profit_reference,
    pd_prior_correction_reference,
    pdo_scaling_reference,
)
from credit_scorecard.metrics import compute_classification_metrics, compute_psi_score
from credit_scorecard.modeling import ChampionScorecard
from credit_scorecard.statistics import hosmer_lemeshow_test


def compare_pd_calibrators(
    y_val: np.ndarray | pd.Series,
    p_val: np.ndarray | pd.Series,
    y_test: np.ndarray | pd.Series,
    p_test: np.ndarray | pd.Series,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fit Platt (sigmoid) and Isotonic calibrators strictly on Val and evaluate on Test."""
    yv = np.asarray(y_val, dtype=int)
    pv = np.clip(np.asarray(p_val, dtype=float), 1e-6, 1.0 - 1e-6)
    yt = np.asarray(y_test, dtype=int)
    pt = np.clip(np.asarray(p_test, dtype=float), 1e-6, 1.0 - 1e-6)

    logit_v = np.log(pv / (1.0 - pv)).reshape(-1, 1)
    logit_t = np.log(pt / (1.0 - pt)).reshape(-1, 1)
    platt = LogisticRegression(C=1e6, max_iter=500).fit(logit_v, yv)
    p_test_platt = platt.predict_proba(logit_t)[:, 1]

    iso = IsotonicRegression(out_of_bounds="clip").fit(pv, yv)
    p_test_iso = iso.predict(pt)

    calibrated_preds = {
        "Raw (WoE Logit)": pt,
        "Platt (Sigmoid)": p_test_platt,
        "Isotonic": p_test_iso,
    }

    rows = []
    for name, preds in calibrated_preds.items():
        m = compute_classification_metrics(yt, preds)
        cal = calibration_metrics_reference(yt, preds)
        hl = hosmer_lemeshow_test(yt, preds)
        rows.append(
            {
                "calibrator": name,
                "test_roc_auc": m["roc_auc"],
                "test_brier": m["brier_score"],
                "test_log_loss": m["log_loss"],
                "test_ece": m["ece"],
                "cal_intercept": round(cal["calibration_intercept_citl"], 4),
                "cal_slope": round(cal["calibration_slope"], 4),
                "hl_stat": hl["hl_statistic"],
                "hl_p_value": hl["p_value"],
            }
        )
    return pd.DataFrame(rows), calibrated_preds


def cost_sensitive_cutoff_analysis(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    *,
    ead: float = 10_000.0,
    lgd: float = 0.45,
    profit_margin_good: float = 0.12,
    cutoffs: list[int] | None = None,
    include_boundary_policies: bool = True,
) -> pd.DataFrame:
    """Evaluate Approval Rate, EL, Expected Profit, and Realized Profit including Approve-All & Reject-All policies.

    Note: FICO HELOC does not include loan-level EAD/LGD/interest margin columns; parameters represent
    transparent illustrative retail banking portfolio assumptions.
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    s_arr = np.asarray(scores, dtype=float)
    n_total = max(len(y_arr), 1)

    if cutoffs is None:
        lo = int(np.quantile(s_arr, 0.10) // 10 * 10)
        hi = int(np.quantile(s_arr, 0.90) // 10 * 10)
        cutoffs = list(range(lo, hi + 10, 10))

    candidates: list[tuple[str, float]] = []
    if include_boundary_policies:
        candidates.append(("Approve-All", -np.inf))
    for c in cutoffs:
        candidates.append((f"Score >= {c}", float(c)))
    if include_boundary_policies:
        candidates.append(("Reject-All", np.inf))

    profit_good = profit_margin_good * ead
    loss_bad = lgd * ead

    rows = []
    for label, threshold in candidates:
        app = s_arr >= threshold
        n_app = int(app.sum())
        if n_app == 0:
            rows.append(
                {
                    "policy": label,
                    "cutoff_score": threshold,
                    "approval_rate": 0.0,
                    "approved_cnt": 0,
                    "approved_mean_pd": 0.0,
                    "approved_bad_rate": 0.0,
                    "el_per_approved_usd": 0.0,
                    "expected_profit_per_app_usd": 0.0,
                    "realized_profit_per_app_usd": 0.0,
                }
            )
            continue

        app_bad_rate = float(y_arr[app].mean())
        app_mean_pd = float(p_arr[app].mean())
        el_per_approved = app_mean_pd * loss_bad
        exp_profit_total = float(np.sum((1.0 - p_arr[app]) * profit_good - p_arr[app] * loss_bad))
        real_profit_total = float(np.sum((1 - y_arr[app]) * profit_good - y_arr[app] * loss_bad))

        rows.append(
            {
                "policy": label,
                "cutoff_score": int(threshold) if np.isfinite(threshold) else threshold,
                "approval_rate": round(n_app / n_total, 4),
                "approved_cnt": n_app,
                "approved_mean_pd": round(app_mean_pd, 4),
                "approved_bad_rate": round(app_bad_rate, 4),
                "el_per_approved_usd": round(el_per_approved, 2),
                "expected_profit_per_app_usd": round(exp_profit_total / n_total, 2),
                "realized_profit_per_app_usd": round(real_profit_total / n_total, 2),
            }
        )
    return pd.DataFrame(rows)


def select_optimal_cutoff_on_val(
    y_val: np.ndarray | pd.Series,
    p_val: np.ndarray | pd.Series,
    s_val: np.ndarray | pd.Series,
    *,
    ead: float = 10_000.0,
    lgd: float = 0.45,
    profit_margin_good: float = 0.12,
) -> dict[str, Any]:
    """Select profit-maximizing cutoff policy strictly on Validation (allows Approve-All & Reject-All)."""
    val_table = cost_sensitive_cutoff_analysis(
        y_val, p_val, s_val, ead=ead, lgd=lgd, profit_margin_good=profit_margin_good, include_boundary_policies=True
    )
    best_row = val_table.loc[val_table["expected_profit_per_app_usd"].idxmax()]
    return {
        "policy": str(best_row["policy"]),
        "cutoff_score": best_row["cutoff_score"],
        "val_approval_rate": float(best_row["approval_rate"]),
        "val_expected_profit_per_app_usd": float(best_row["expected_profit_per_app_usd"]),
        "val_realized_profit_per_app_usd": float(best_row["realized_profit_per_app_usd"]),
        "val_table": val_table,
    }


def compare_models_economic_value(
    y_val: np.ndarray | pd.Series,
    y_test: np.ndarray | pd.Series,
    model_val_test_probs: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    ead: float = 10_000.0,
    lgd: float = 0.45,
    profit_margin_good: float = 0.12,
    pdo: float = 20.0,
    ref_score: float = 600.0,
    ref_odds: float = 1.0,
) -> pd.DataFrame:
    """Compare Expected Profit, Realized Profit, EL & Approval Rate across models using Val-selected optimal cutoffs."""
    rows = []
    for name, (p_val, p_test) in model_val_test_probs.items():
        s_val, _, _ = pdo_scaling_reference(p_val, pdo=pdo, ref_score=ref_score, ref_odds=ref_odds)
        s_test, _, _ = pdo_scaling_reference(p_test, pdo=pdo, ref_score=ref_score, ref_odds=ref_odds)
        opt = select_optimal_cutoff_on_val(y_val, p_val, s_val, ead=ead, lgd=lgd, profit_margin_good=profit_margin_good)
        cutoff = opt["cutoff_score"]

        y_arr = np.asarray(y_test, dtype=int)
        app = s_test >= cutoff
        n_app = int(app.sum())
        profit_good = profit_margin_good * ead
        loss_bad = lgd * ead
        n_tot = len(y_arr)
        exp_prof = (
            float(np.sum((1.0 - p_test[app]) * profit_good - p_test[app] * loss_bad)) / n_tot if n_app > 0 else 0.0
        )
        real_prof = float(np.sum((1 - y_arr[app]) * profit_good - y_arr[app] * loss_bad)) / n_tot if n_app > 0 else 0.0
        el_app = float(p_test[app].mean() * loss_bad) if n_app > 0 else 0.0
        bad_rate = float(y_arr[app].mean()) if n_app > 0 else 0.0

        rows.append(
            {
                "model": name,
                "val_selected_policy": opt["policy"],
                "test_approval_rate": round(n_app / n_tot, 4),
                "test_approved_bad_rate": round(bad_rate, 4),
                "test_el_per_approved_usd": round(el_app, 2),
                "test_expected_profit_per_app_usd": round(exp_prof, 2),
                "test_realized_profit_per_app_usd": round(real_prof, 2),
            }
        )
    return pd.DataFrame(rows)


def evaluate_pd_prior_correction_scenarios(
    pd_sample: np.ndarray | pd.Series,
    *,
    sample_prior: float = 0.50,
    target_priors: tuple[float, ...] = (0.50, 0.15, 0.05),
    ead: float = 10_000.0,
    lgd: float = 0.45,
    profit_margin_good: float = 0.12,
) -> pd.DataFrame:
    """Demonstrate Bayes/King-Zeng PD prior correction from 50% sample prior to realistic banking portfolio priors."""
    rows = []
    for tp in target_priors:
        adj_pd = pd_prior_correction_reference(pd_sample, sample_prior=sample_prior, target_prior=tp)
        econ = expected_loss_profit_reference(adj_pd, ead=ead, lgd=lgd, profit_margin_good=profit_margin_good)
        approve_mask = adj_pd <= econ["breakeven_pd"]
        n_app = int(approve_mask.sum())
        rows.append(
            {
                "target_portfolio_prior": tp,
                "mean_adjusted_pd": round(float(adj_pd.mean()), 4),
                "breakeven_pd": round(econ["breakeven_pd"], 4),
                "optimal_approval_rate": round(n_app / len(adj_pd), 4),
                "approved_mean_pd": round(float(adj_pd[approve_mask].mean()), 4) if n_app > 0 else 0.0,
                "approved_el_per_loan_usd": round(float(econ["el_per_loan"][approve_mask].mean()), 2)
                if n_app > 0
                else 0.0,
                "expected_profit_per_app_usd": round(float(econ["ep_per_loan"][approve_mask].sum()) / len(adj_pd), 2),
            }
        )
    return pd.DataFrame(rows)


def run_business_parameter_sensitivity(
    y_test: np.ndarray | pd.Series,
    p_test: np.ndarray | pd.Series,
    scores_test: np.ndarray | pd.Series,
    *,
    cutoff_score: float,
    ead: float = 10_000.0,
) -> pd.DataFrame:
    """Sensitivity grid of portfolio Expected Loss & Realized Profit across LGD and Net Interest Margin assumptions."""
    y_arr = np.asarray(y_test, dtype=int)
    p_arr = np.asarray(p_test, dtype=float)
    app = np.asarray(scores_test, dtype=float) >= cutoff_score
    n_tot = len(y_arr)
    n_app = int(app.sum())

    rows = []
    for lgd in (0.35, 0.45, 0.55):
        for margin in (0.08, 0.12, 0.16):
            el_app = float(p_arr[app].mean() * lgd * ead) if n_app > 0 else 0.0
            exp_p = (
                float(np.sum((1.0 - p_arr[app]) * margin * ead - p_arr[app] * lgd * ead)) / n_tot if n_app > 0 else 0.0
            )
            real_p = (
                float(np.sum((1 - y_arr[app]) * margin * ead - y_arr[app] * lgd * ead)) / n_tot if n_app > 0 else 0.0
            )
            rows.append(
                {
                    "lgd": lgd,
                    "profit_margin_good": margin,
                    "breakeven_pd": round(margin / (margin + lgd), 4),
                    "el_per_approved_usd": round(el_app, 2),
                    "expected_profit_per_app_usd": round(exp_p, 2),
                    "realized_profit_per_app_usd": round(real_p, 2),
                }
            )
    return pd.DataFrame(rows)


def validate_risk_grades_with_ci(
    champion: ChampionScorecard,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Validate observed default rates across Risk Grades A-E with exact Wilson 95% confidence intervals."""
    scores = champion.score(X_test)
    pds = champion.predict_proba(X_test)
    grades, decisions = champion.assign_risk_grade(scores)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))

    df = pd.DataFrame(
        {
            "risk_grade": grades,
            "decision": decisions,
            "score": scores.values,
            "pd": pds,
            "y_true": np.asarray(y_test, dtype=int),
        }
    )

    rows = []
    for grade in sorted(df["risk_grade"].unique()):
        sub = df[df["risk_grade"] == grade]
        n = len(sub)
        k = int(sub["y_true"].sum())
        p_hat = k / max(n, 1)
        denom = 1.0 + z**2 / n
        center = (p_hat + z**2 / (2.0 * n)) / denom
        half = (z / denom) * np.sqrt(p_hat * (1.0 - p_hat) / n + z**2 / (4.0 * n**2))
        rows.append(
            {
                "risk_grade": grade,
                "policy_decision": sub["decision"].iloc[0],
                "n_obs": n,
                "pop_share": round(n / len(df), 4),
                "min_score": int(sub["score"].min()),
                "max_score": int(sub["score"].max()),
                "mean_pd": round(float(sub["pd"].mean()), 4),
                "observed_dr": round(p_hat, 4),
                "dr_ci_95_low": round(max(0.0, center - half), 4),
                "dr_ci_95_high": round(min(1.0, center + half), 4),
            }
        )
    return pd.DataFrame(rows)


def run_feature_sensitivity_testing(
    champion: ChampionScorecard,
    X_test: pd.DataFrame,
    *,
    approval_cutoff: float = 640,
    ead: float = 10_000.0,
    base_lgd: float = 0.45,
) -> pd.DataFrame:
    """Feature-level adverse shock sensitivity analysis on non-special bureau values.

    Methodological distinction: Because FICO HELOC contains no macroeconomic time-series (GDP, unemployment,
    interest rates) to estimate a satellite PD-macro link, these deterministic feature perturbations measure
    model sensitivity and score stability — NOT regulatory macroeconomic stress testing (e.g. ICAAP/CCAR).
    """
    base_pd = champion.predict_proba(X_test)
    base_score = champion.score(X_test)
    base_el_per_loan = float(base_pd.mean() * base_lgd * ead)

    scenarios = [
        {"name": "Baseline (Unperturbed)", "ere_shift": 0, "rev_shift": 0, "delq_shift": 0, "lgd": base_lgd},
        {"name": "Moderate Bureau Deterioration", "ere_shift": -5, "rev_shift": 10, "delq_shift": -3, "lgd": 0.50},
        {"name": "Severe Bureau Deterioration", "ere_shift": -10, "rev_shift": 20, "delq_shift": -7, "lgd": 0.55},
    ]

    rows = []
    for sc in scenarios:
        X_shock = X_test.copy()
        if sc["ere_shift"] != 0 and "ExternalRiskEstimate" in X_shock.columns:
            mask = X_shock["ExternalRiskEstimate"] > 0
            X_shock.loc[mask, "ExternalRiskEstimate"] = np.clip(
                X_shock.loc[mask, "ExternalRiskEstimate"] + sc["ere_shift"], 30, 95
            )
        if sc["rev_shift"] != 0 and "NetFractionRevolvingBurden" in X_shock.columns:
            mask = X_shock["NetFractionRevolvingBurden"] >= 0
            X_shock.loc[mask, "NetFractionRevolvingBurden"] = np.clip(
                X_shock.loc[mask, "NetFractionRevolvingBurden"] + sc["rev_shift"], 0, 150
            )
        if sc["delq_shift"] != 0 and "PercentTradesNeverDelq" in X_shock.columns:
            mask = X_shock["PercentTradesNeverDelq"] >= 0
            X_shock.loc[mask, "PercentTradesNeverDelq"] = np.clip(
                X_shock.loc[mask, "PercentTradesNeverDelq"] + sc["delq_shift"], 0, 100
            )

        shock_pd = champion.predict_proba(X_shock)
        shock_score = champion.score(X_shock)
        psi_res = compute_psi_score(base_score, shock_score)
        el_per_loan = float(shock_pd.mean() * sc["lgd"] * ead)

        rows.append(
            {
                "scenario": sc["name"],
                "lgd_assumption": sc["lgd"],
                "mean_pd": round(float(shock_pd.mean()), 4),
                "pd_uplift_bps": int(round((shock_pd.mean() - base_pd.mean()) * 10_000)),
                "mean_score": round(float(shock_score.mean()), 1),
                "score_psi_vs_base": psi_res["psi"],
                "psi_status": psi_res["status"],
                "approval_rate": round(float((shock_score >= approval_cutoff).mean()), 4),
                "el_per_loan_usd": round(el_per_loan, 2),
                "el_increase_pct": round(100.0 * (el_per_loan - base_el_per_loan) / max(base_el_per_loan, 1e-6), 2),
            }
        )
    return pd.DataFrame(rows)


# Backward-compatible alias for callers
run_macro_stress_testing = run_feature_sensitivity_testing


def audit_fairness_and_segment_parity(
    champion: ChampionScorecard,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    approval_cutoff: float = 640,
) -> dict[str, Any]:
    """Audit protected-attribute availability and evaluate thin-file vs standard-file discrimination, calibration & decisions."""
    protected_pattern = re.compile(r"(?:^|_)(gender|sex|race|ethnicity|age|marital|religion|nationality)(?:$|_)")
    found_protected = [c for c in X_test.columns if protected_pattern.search(c.lower())]

    scores = champion.score(X_test)
    pds = champion.predict_proba(X_test)
    approved = (scores >= approval_cutoff).astype(int)

    is_thin_file = (
        (X_test["ExternalRiskEstimate"] == -9)
        if "ExternalRiskEstimate" in X_test.columns
        else pd.Series(False, index=X_test.index)
    )
    segments = np.where(is_thin_file, "Thin / No Bureau Record (-9)", "Standard Credit File")

    df = pd.DataFrame(
        {
            "segment": segments,
            "approved": approved.values,
            "y_true": np.asarray(y_test, dtype=int),
            "pd": pds,
            "score": scores.values,
        }
    )

    seg_rows = []
    for seg_name, sub in df.groupby("segment"):
        m = compute_classification_metrics(sub["y_true"], sub["pd"]) if sub["y_true"].nunique() == 2 else {}
        n_app = int(sub["approved"].sum())
        seg_rows.append(
            {
                "segment": seg_name,
                "n_obs": len(sub),
                "roc_auc": m.get("roc_auc", np.nan),
                "ks": m.get("ks", np.nan),
                "brier_score": m.get("brier_score", np.nan),
                "mean_pd": round(float(sub["pd"].mean()), 4),
                "observed_bad_rate": round(float(sub["y_true"].mean()), 4),
                "mean_score": round(float(sub["score"].mean()), 2),
                "approval_rate": round(float(sub["approved"].mean()), 4),
                "approved_bad_rate": round(float(sub.loc[sub["approved"] == 1, "y_true"].mean()), 4)
                if n_app > 0
                else np.nan,
            }
        )
    seg_table = pd.DataFrame(seg_rows)

    rates = dict(zip(seg_table["segment"], seg_table["approval_rate"]))
    std_rate = rates.get("Standard Credit File", 0.0)
    thin_rate = rates.get("Thin / No Bureau Record (-9)", 0.0)
    di_ratio = round(thin_rate / std_rate, 4) if std_rate > 0 else np.nan

    return {
        "protected_attributes_found": found_protected,
        "fairness_scope_note": (
            "FICO HELOC contains no protected demographic attributes (age, gender, race, marital status). "
            "Demographic parity / equalized odds cannot be computed without fabricating attributes. "
            "Segment audit instead compares Standard Credit File vs Thin/No-Bureau-Record (-9) across "
            "discrimination (AUC/KS), calibration (PD vs Bad Rate, Brier), and decision outcomes."
        ),
        "segment_parity_table": seg_table,
        "thin_vs_standard_approval_ratio": di_ratio,
    }
