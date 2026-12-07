"""Credit risk validation metrics: AUC, Gini, KS, AP vs Trapezoidal PR-AUC, Brier, ECE, PSI, Calibration & Cutoff."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    auc as sklearn_auc,
)
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from credit_scorecard.math_reference import calibration_metrics_reference, psi_reference


def compute_ks_statistic(y_true: np.ndarray | pd.Series, y_prob: np.ndarray | pd.Series) -> tuple[float, float]:
    """Compute Kolmogorov-Smirnov (KS) statistic and the probability threshold where max separation occurs."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    fpr, tpr, thresholds = roc_curve(y_true_arr, y_prob_arr)
    ks_values = tpr - fpr
    max_idx = int(np.argmax(ks_values))
    return float(ks_values[max_idx]), float(thresholds[max_idx])


def compute_ece(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) across equal-width probability bins."""
    return float(calibration_metrics_reference(y_true, y_prob, n_bins=n_bins)["ece"])


def compute_classification_metrics(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute discrimination & calibration metrics, explicitly distinguishing AP vs trapezoidal PR-AUC."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1.0 - 1e-7)

    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr))
    gini = 2.0 * roc_auc - 1.0
    avg_prec = float(average_precision_score(y_true_arr, y_prob_arr))
    prec_curve, rec_curve, _ = precision_recall_curve(y_true_arr, y_prob_arr)
    pr_auc_trapz = float(sklearn_auc(rec_curve, prec_curve))

    ks, ks_threshold = compute_ks_statistic(y_true_arr, y_prob_arr)
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))
    ll = float(log_loss(y_true_arr, y_prob_arr))
    cal = calibration_metrics_reference(y_true_arr, y_prob_arr)

    return {
        "roc_auc": round(roc_auc, 4),
        "gini": round(gini, 4),
        "average_precision": round(avg_prec, 4),
        "pr_auc_trapezoidal": round(pr_auc_trapz, 4),
        "ks": round(ks, 4),
        "ks_threshold": round(ks_threshold, 4),
        "brier_score": round(brier, 4),
        "log_loss": round(ll, 4),
        "ece": round(cal["ece"], 4),
        "cal_intercept": round(cal["calibration_intercept_citl"], 4),
        "cal_slope": round(cal["calibration_slope"], 4),
        "default_rate": round(float(np.mean(y_true_arr)), 4),
    }


def psi_status(psi_value: float) -> str:
    """Classify PSI value using standard monitoring thresholds (<0.10 Stable, 0.10-0.25 Monitor, >=0.25 Drift)."""
    if psi_value < 0.10:
        return "Stable"
    if psi_value < 0.25:
        return "Monitor"
    return "Drift"


def compute_psi_score(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    *,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """Compute PSI between expected and actual distributions (safe on constant & zero-frequency bins)."""
    res = psi_reference(expected, actual, n_bins=n_bins, epsilon=epsilon)
    return {"psi": res["psi"], "status": res["status"]}


def compute_calibration_table(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Build decile-level calibration and risk rank-ordering table."""
    df = pd.DataFrame(
        {
            "y_true": np.asarray(y_true, dtype=int),
            "y_prob": np.asarray(y_prob, dtype=float),
            "score": np.asarray(scores, dtype=float),
        }
    )
    df["decile"] = pd.qcut(df["score"], q=n_bins, labels=False, duplicates="drop") + 1

    grouped = (
        df.groupby("decile", as_index=False)
        .agg(
            count=("y_true", "count"),
            bads=("y_true", "sum"),
            min_score=("score", "min"),
            max_score=("score", "max"),
            mean_pd=("y_prob", "mean"),
            observed_dr=("y_true", "mean"),
        )
        .sort_values("decile", ascending=True)
        .reset_index(drop=True)
    )
    grouped["mean_pd"] = grouped["mean_pd"].round(4)
    grouped["observed_dr"] = grouped["observed_dr"].round(4)
    grouped["calibration_gap"] = (grouped["observed_dr"] - grouped["mean_pd"]).round(4)
    total_bads = max(int(grouped["bads"].sum()), 1)
    grouped["cum_bad_capture"] = (grouped["bads"].cumsum() / total_bads).round(4)
    return grouped


def compute_cutoff_table(
    y_true: np.ndarray | pd.Series,
    scores: np.ndarray | pd.Series,
    cutoffs: list[int] | None = None,
) -> pd.DataFrame:
    """Compute Approval Rate vs Bad Rate trade-off across candidate score cutoffs."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(scores, dtype=float)
    n_total = len(y_arr)
    total_bads = max(int(y_arr.sum()), 1)

    if cutoffs is None:
        quantiles = np.quantile(s_arr, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        cutoffs = sorted({int(round(q / 5.0) * 5) for q in quantiles})

    rows = []
    for cutoff in cutoffs:
        approved = s_arr >= cutoff
        rejected = ~approved
        n_app = int(approved.sum())
        n_rej = int(rejected.sum())
        app_bad_rate = float(y_arr[approved].mean()) if n_app > 0 else 0.0
        rej_bad_rate = float(y_arr[rejected].mean()) if n_rej > 0 else 0.0
        bad_capture = float(y_arr[rejected].sum() / total_bads)

        rows.append(
            {
                "cutoff_score": cutoff,
                "approval_rate": round(n_app / n_total, 4),
                "rejection_rate": round(n_rej / n_total, 4),
                "approved_bad_rate": round(app_bad_rate, 4),
                "rejected_bad_rate": round(rej_bad_rate, 4),
                "bad_capture_rate": round(bad_capture, 4),
            }
        )
    return pd.DataFrame(rows)
