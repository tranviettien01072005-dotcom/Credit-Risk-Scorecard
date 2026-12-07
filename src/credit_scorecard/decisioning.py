"""PD Calibration, Cost-Sensitive Cutoff / Expected Loss, Macro Stress Testing, and Honest Fairness Audit."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from credit_scorecard.metrics import compute_classification_metrics, compute_psi_score
from credit_scorecard.modeling import ChampionScorecard
from credit_scorecard.statistics import hosmer_lemeshow_test


def compare_pd_calibrators(
    y_val: np.ndarray | pd.Series,
    p_val: np.ndarray | pd.Series,
    y_test: np.ndarray | pd.Series,
    p_test: np.ndarray | pd.Series,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Fit Platt (sigmoid) and Isotonic calibrators strictly on Val and benchmark on locked Test."""
    yv = np.asarray(y_val, dtype=int)
    pv = np.clip(np.asarray(p_val, dtype=float), 1e-6, 1.0 - 1e-6)
    yt = np.asarray(y_test, dtype=int)
    pt = np.clip(np.asarray(p_test, dtype=float), 1e-6, 1.0 - 1e-6)

    # Platt scaling on log-odds
    logit_v = np.log(pv / (1.0 - pv)).reshape(-1, 1)
    logit_t = np.log(pt / (1.0 - pt)).reshape(-1, 1)
    platt = LogisticRegression(C=1e6, max_iter=500).fit(logit_v, yv)
    p_test_platt = platt.predict_proba(logit_t)[:, 1]

    # Isotonic regression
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
        hl = hosmer_lemeshow_test(yt, preds)
        rows.append(
            {
                "calibrator": name,
                "test_roc_auc": m["roc_auc"],
                "test_brier": m["brier_score"],
                "test_log_loss": m["log_loss"],
                "test_ece": m["ece"],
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
) -> pd.DataFrame:
    """Evaluate Approval Rate, Expected Loss (EL = PD*LGD*EAD), and Expected Profit across score cutoffs.

    Note: FICO HELOC does not contain loan-level EAD/LGD/margin columns; these parameters represent
    transparent retail banking portfolio assumptions for cost-sensitive decision analysis.
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    s_arr = np.asarray(scores, dtype=float)
    n_total = max(len(y_arr), 1)

    if cutoffs is None:
        cutoffs = list(
            range(int(np.quantile(s_arr, 0.10) // 10 * 10), int(np.quantile(s_arr, 0.90) // 10 * 10) + 10, 10)
        )

    profit_good = profit_margin_good * ead
    loss_bad = lgd * ead

    rows = []
    for c in cutoffs:
        app = s_arr >= c
        n_app = int(app.sum())
        if n_app == 0:
            continue
        app_bad_rate = float(y_arr[app].mean())
        app_mean_pd = float(p_arr[app].mean())
        expected_loss_per_approved = app_mean_pd * loss_bad
        expected_profit_total = float(np.sum((1.0 - p_arr[app]) * profit_good - p_arr[app] * loss_bad))
        realized_profit_total = float(np.sum((1 - y_arr[app]) * profit_good - y_arr[app] * loss_bad))

        rows.append(
            {
                "cutoff_score": int(c),
                "approval_rate": round(n_app / n_total, 4),
                "approved_cnt": n_app,
                "approved_mean_pd": round(app_mean_pd, 4),
                "approved_bad_rate": round(app_bad_rate, 4),
                "el_per_approved_usd": round(expected_loss_per_approved, 2),
                "expected_profit_per_app_usd": round(expected_profit_total / n_total, 2),
                "realized_profit_per_app_usd": round(realized_profit_total / n_total, 2),
            }
        )
    return pd.DataFrame(rows)


def run_macro_stress_testing(
    champion: ChampionScorecard,
    X_test: pd.DataFrame,
    *,
    approval_cutoff: int = 600,
    ead: float = 10_000.0,
    base_lgd: float = 0.45,
) -> pd.DataFrame:
    """Apply macroeconomic credit shocks to non-special feature values and measure PD, EL, and PSI impact."""
    base_pd = champion.predict_proba(X_test)
    base_score = champion.score(X_test)
    base_el_per_loan = float(base_pd.mean() * base_lgd * ead)

    scenarios = [
        {"name": "Baseline (Current)", "ere_shift": 0, "rev_shift": 0, "delq_shift": 0, "lgd": base_lgd},
        {"name": "Mild Recession", "ere_shift": -5, "rev_shift": 10, "delq_shift": -3, "lgd": 0.50},
        {"name": "Severe Recession", "ere_shift": -10, "rev_shift": 20, "delq_shift": -7, "lgd": 0.55},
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
                "lgd": sc["lgd"],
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


def audit_fairness_and_segment_parity(
    champion: ChampionScorecard,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    *,
    approval_cutoff: int = 600,
) -> dict[str, Any]:
    """Audit protected-attribute availability and evaluate thin-file vs standard-file segment parity."""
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
    seg_table = (
        df.groupby("segment", as_index=False)
        .agg(
            n_obs=("y_true", "count"),
            approval_rate=("approved", "mean"),
            observed_bad_rate=("y_true", "mean"),
            mean_pd=("pd", "mean"),
            mean_score=("score", "mean"),
        )
        .round(4)
    )

    rates = dict(zip(seg_table["segment"], seg_table["approval_rate"]))
    std_rate = rates.get("Standard Credit File", 0.0)
    thin_rate = rates.get("Thin / No Bureau Record (-9)", 0.0)
    di_ratio = round(thin_rate / std_rate, 4) if std_rate > 0 else np.nan

    return {
        "protected_attributes_found": found_protected,
        "fairness_scope_note": (
            "FICO HELOC contains no protected demographic attributes (age, gender, race, marital status). "
            "Demographic parity / equalized odds cannot be computed without fabricating attributes. "
            "Segment parity is instead audited between Standard Credit File and Thin/No-Bureau-Record (-9) applicants."
        ),
        "segment_parity_table": seg_table,
        "thin_vs_standard_approval_ratio": di_ratio,
    }
