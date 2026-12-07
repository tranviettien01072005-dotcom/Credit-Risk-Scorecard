"""First-principles mathematical reference implementations for Credit Risk Modeling & Validation.

Purpose
-------
Provide transparent, self-contained NumPy/SciPy implementations of core credit risk formulas
to independently verify library outputs (scikit-learn, statsmodels, skorecard) and document
mathematical assumptions, numerical stability, and banking interpretation.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------------------
# 1. Weight of Evidence (WoE) & Information Value (IV)
# ---------------------------------------------------------------------------
def woe_iv_reference(
    bins: np.ndarray | pd.Series,
    y: np.ndarray | pd.Series,
    *,
    smoothing: float = 0.5,
    sign_convention: str = "bad_over_good",
) -> tuple[pd.DataFrame, float]:
    """Compute per-bin WoE and total IV from first principles.

    Math:
        p_b(i) = (b_i + s) / (B + 2s),   p_g(i) = (g_i + s) / (G + 2s)
        WoE_i  = ln(p_b(i) / p_g(i))  [if sign_convention='bad_over_good', matching category_encoders]
               = ln(p_g(i) / p_b(i))  [if sign_convention='good_over_bad', traditional Siddiqi sign]
        IV     = sum_i (p_b(i) - p_g(i)) * ln(p_b(i) / p_g(i)) >= 0   (Jeffreys divergence)

    Assumptions & edge cases:
        - Binary target y in {0, 1} with both classes present (B > 0, G > 0).
        - Laplace/regularization smoothing s > 0 prevents log(0) on pure/zero-event bins.
        - IV is invariant to sign_convention.
    """
    b_arr = np.asarray(bins)
    y_arr = np.asarray(y, dtype=int)
    if len(b_arr) != len(y_arr) or len(y_arr) == 0:
        raise ValueError("bins and y must be non-empty and equal length.")
    if not set(np.unique(y_arr)).issubset({0, 1}):
        raise ValueError("y must be binary {0, 1}.")

    total_bad = float(np.sum(y_arr == 1))
    total_good = float(np.sum(y_arr == 0))
    if total_bad == 0 or total_good == 0:
        raise ValueError("Both classes (0 and 1) must be present to compute WoE/IV.")
    if smoothing < 0:
        raise ValueError("smoothing must be non-negative.")

    unique_bins = pd.unique(b_arr)
    rows = []
    total_iv = 0.0
    for bin_val in unique_bins:
        mask = pd.isna(b_arr) if pd.isna(bin_val) else (b_arr == bin_val)
        n_i = int(np.sum(mask))
        bad_i = float(np.sum(y_arr[mask] == 1))
        good_i = float(np.sum(y_arr[mask] == 0))

        p_bad = (bad_i + smoothing) / (total_bad + 2.0 * smoothing)
        p_good = (good_i + smoothing) / (total_good + 2.0 * smoothing)
        if p_bad <= 0.0 or p_good <= 0.0:
            raise ZeroDivisionError(f"Zero class count in bin {bin_val!r} with smoothing=0.")

        log_ratio_bg = float(np.log(p_bad / p_good))
        woe_i = log_ratio_bg if sign_convention == "bad_over_good" else -log_ratio_bg
        iv_i = (p_bad - p_good) * log_ratio_bg
        total_iv += iv_i
        rows.append(
            {
                "bin": bin_val,
                "count": n_i,
                "good": int(good_i),
                "bad": int(bad_i),
                "event_rate": bad_i / max(n_i, 1),
                "p_good": p_good,
                "p_bad": p_bad,
                "woe": woe_i,
                "iv_component": iv_i,
            }
        )
    return pd.DataFrame(rows), float(total_iv)


# ---------------------------------------------------------------------------
# 2. Logistic Regression MLE via Newton-Raphson / IRLS
# ---------------------------------------------------------------------------
def stable_sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable sigmoid sigma(z) = 1 / (1 + exp(-z)) avoiding overflow."""
    z_arr = np.asarray(z, dtype=float)
    out = np.empty_like(z_arr)
    pos = z_arr >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z_arr[pos]))
    exp_z = np.exp(z_arr[~pos])
    out[~pos] = exp_z / (1.0 + exp_z)
    return out


def logistic_log_likelihood(beta: np.ndarray, X_design: np.ndarray, y: np.ndarray, l2_reg: float = 0.0) -> float:
    """Exact Bernoulli log-likelihood (minus optional L2 penalty on non-intercept weights).

    Uses log1p(exp(z)) identity: sum(y*z - log(1 + exp(z))) for numerical stability.
    """
    z = X_design @ beta
    ll = float(np.sum(y * z - np.logaddexp(0.0, z)))
    if l2_reg > 0.0:
        ll -= 0.5 * l2_reg * float(np.sum(beta[1:] ** 2))
    return ll


def logistic_gradient_and_hessian(
    beta: np.ndarray,
    X_design: np.ndarray,
    y: np.ndarray,
    l2_reg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute gradient of negative log-likelihood and Hessian H = X^T W X + lambda * I_no_int."""
    p = stable_sigmoid(X_design @ beta)
    w = np.clip(p * (1.0 - p), 1e-12, None)
    grad = X_design.T @ (p - y)
    hess = (X_design * w[:, np.newaxis]).T @ X_design
    if l2_reg > 0.0:
        reg_vec = np.ones_like(beta)
        reg_vec[0] = 0.0  # Do not penalize intercept
        grad = grad + l2_reg * reg_vec * beta
        hess = hess + l2_reg * np.diag(reg_vec)
    return grad, hess


def logistic_regression_mle_reference(
    X: np.ndarray | pd.DataFrame,
    y: np.ndarray | pd.Series,
    *,
    l2_reg: float = 0.0,
    max_iter: int = 100,
    tol: float = 1e-9,
) -> dict[str, Any]:
    """Fit binary Logistic Regression by exact Newton-Raphson (IRLS) MLE.

    Returns parameter estimates, Fisher covariance H^{-1}, standard errors, Wald z, p-values, and log-likelihood.
    """
    X_arr = np.asarray(X, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    n, k = X_arr.shape
    X_design = np.column_stack([np.ones(n), X_arr])
    beta = np.zeros(k + 1, dtype=float)

    converged = False
    for it in range(1, max_iter + 1):
        grad, hess = logistic_gradient_and_hessian(beta, X_design, y_arr, l2_reg=l2_reg)
        step = np.linalg.solve(hess, grad)
        beta_new = beta - step
        if float(np.max(np.abs(step))) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new

    _, hess_final = logistic_gradient_and_hessian(beta, X_design, y_arr, l2_reg=l2_reg)
    cov = np.linalg.inv(hess_final)
    std_err = np.sqrt(np.maximum(np.diag(cov), 0.0))
    z_stat = beta / np.where(std_err > 0, std_err, np.nan)
    p_val = 2.0 * stats.norm.sf(np.abs(z_stat))
    ll = logistic_log_likelihood(beta, X_design, y_arr, l2_reg=0.0)
    p_bar = float(np.clip(np.mean(y_arr), 1e-12, 1.0 - 1e-12))
    null_ll = float(n * (p_bar * np.log(p_bar) + (1.0 - p_bar) * np.log(1.0 - p_bar)))

    return {
        "beta": beta,
        "intercept": float(beta[0]),
        "coef": beta[1:],
        "cov_matrix": cov,
        "std_err": std_err,
        "z_stat": z_stat,
        "p_value": p_val,
        "log_likelihood": ll,
        "null_log_likelihood": null_ll,
        "mcfadden_r2": 1.0 - ll / null_ll,
        "converged": converged,
        "n_iter": it,
    }


# ---------------------------------------------------------------------------
# 3. ROC-AUC, Gini, KS, Average Precision vs Trapezoidal PR-AUC
# ---------------------------------------------------------------------------
def roc_auc_gini_ks_reference(
    y_true: np.ndarray | pd.Series,
    y_score: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Compute ROC-AUC (exact mid-rank Mann-Whitney U), Gini, KS, AP, and trapezoidal PR-AUC."""
    y_arr = np.asarray(y_true, dtype=int)
    s_arr = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(y_arr == 1))
    n_neg = int(np.sum(y_arr == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Both classes must be present.")

    # Exact Mann-Whitney U equivalence for ROC-AUC with tie-aware average ranks
    ranks = stats.rankdata(s_arr, method="average")
    u_stat = float(np.sum(ranks[y_arr == 1]) - n_pos * (n_pos + 1) / 2.0)
    auc = u_stat / (n_pos * n_neg)
    gini = 2.0 * auc - 1.0

    # Exact empirical ROC & PR curves at distinct score thresholds (descending)
    order = np.argsort(-s_arr, kind="mergesort")
    y_sorted = y_arr[order]
    s_sorted = s_arr[order]
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idx = np.r_[distinct_idx, len(y_sorted) - 1]

    tps = np.cumsum(y_sorted)[threshold_idx].astype(float)
    fps = (1 + threshold_idx - tps).astype(float)
    tpr = tps / n_pos
    fpr = fps / n_neg
    ks = float(np.max(np.r_[0.0, tpr - fpr]))

    # Precision-Recall curve: distinguish Average Precision (stepwise) vs Trapezoidal PR-AUC
    precision = tps / np.maximum(tps + fps, 1.0)
    recall = tpr
    recall_ext = np.r_[0.0, recall]
    precision_ext = np.r_[1.0, precision]
    avg_precision = float(np.sum(np.diff(recall_ext) * precision))
    pr_auc_trapz = float(np.trapezoid(precision_ext, recall_ext))

    return {
        "roc_auc": float(auc),
        "gini": float(gini),
        "ks": ks,
        "average_precision": avg_precision,
        "pr_auc_trapezoidal": pr_auc_trapz,
    }


# ---------------------------------------------------------------------------
# 4. Population Stability Index (PSI) — Constant & Zero-Bin Safe
# ---------------------------------------------------------------------------
def psi_reference(
    expected: np.ndarray | pd.Series,
    actual: np.ndarray | pd.Series,
    *,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> dict[str, Any]:
    """Compute PSI from first principles with explicit constant-distribution and zero-bin handling.

    Math:
        PSI = sum_i (q_i - p_i) * ln(q_i / p_i)
    Edge cases:
        - Constant expected distribution (all == c): if all actual == c -> PSI = 0.0;
          otherwise evaluate 2-bin indicator {x == c, x != c} so distribution shift is detected.
        - Zero-frequency bins are floored at `epsilon` and renormalized to sum to 1.
    """
    exp_arr = np.asarray(expected, dtype=float)
    act_arr = np.asarray(actual, dtype=float)
    exp_arr = exp_arr[~np.isnan(exp_arr)]
    act_arr = act_arr[~np.isnan(act_arr)]
    if len(exp_arr) == 0 or len(act_arr) == 0:
        raise ValueError("expected and actual must contain non-NaN observations.")

    if np.all(exp_arr == exp_arr[0]):
        c = exp_arr[0]
        if np.all(act_arr == c):
            return {"psi": 0.0, "status": "Stable", "n_bins_used": 1}
        p_raw = np.array([1.0, 0.0])
        q_match = float(np.mean(act_arr == c))
        q_raw = np.array([q_match, 1.0 - q_match])
    else:
        edges = np.unique(np.quantile(exp_arr, np.linspace(0.0, 1.0, n_bins + 1)))
        edges[0] = -np.inf
        edges[-1] = np.inf
        exp_counts, _ = np.histogram(exp_arr, bins=edges)
        act_counts, _ = np.histogram(act_arr, bins=edges)
        p_raw = exp_counts / len(exp_arr)
        q_raw = act_counts / len(act_arr)

    p = np.clip(p_raw, epsilon, None)
    q = np.clip(q_raw, epsilon, None)
    p = p / p.sum()
    q = q / q.sum()

    psi_val = float(np.sum((q - p) * np.log(q / p)))
    status = "Stable" if psi_val < 0.10 else ("Monitor" if psi_val < 0.25 else "Drift")
    return {"psi": round(psi_val, 4), "psi_exact": psi_val, "status": status, "n_bins_used": int(len(p))}


# ---------------------------------------------------------------------------
# 5. Variance Inflation Factor (VIF)
# ---------------------------------------------------------------------------
def vif_reference(X: pd.DataFrame | np.ndarray) -> pd.DataFrame:
    """Compute VIF_j = 1 / (1 - R_j^2) via exact OLS regression of each feature on all others + intercept."""
    if isinstance(X, pd.DataFrame):
        cols = list(X.columns)
        mat = X.to_numpy(dtype=float)
    else:
        mat = np.asarray(X, dtype=float)
        cols = [f"x{i}" for i in range(mat.shape[1])]

    n, k = mat.shape
    rows = []
    for j in range(k):
        yj = mat[:, j]
        others = np.delete(mat, j, axis=1)
        X_other = np.column_stack([np.ones(n), others]) if others.shape[1] > 0 else np.ones((n, 1))
        beta, _, _, _ = np.linalg.lstsq(X_other, yj, rcond=None)
        y_hat = X_other @ beta
        ss_res = float(np.sum((yj - y_hat) ** 2))
        ss_tot = float(np.sum((yj - np.mean(yj)) ** 2))
        r2 = 0.0 if ss_tot == 0.0 else max(0.0, 1.0 - ss_res / ss_tot)
        vif_val = np.inf if r2 >= 1.0 - 1e-12 else 1.0 / (1.0 - r2)
        rows.append({"feature": cols[j], "r2_aux": round(r2, 4), "vif": round(float(vif_val), 4)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 6. Brier Score (with Murphy Decomposition), ECE, Calibration Intercept & Slope
# ---------------------------------------------------------------------------
def calibration_metrics_reference(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Compute Brier Score, Murphy decomposition, ECE, and Cox calibration intercept & slope."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    n = len(y_arr)
    y_bar = float(np.mean(y_arr))

    brier = float(np.mean((p_arr - y_arr) ** 2))
    uncertainty = y_bar * (1.0 - y_bar)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    reliability = 0.0
    resolution = 0.0
    for i in range(n_bins):
        mask = (p_arr >= edges[i]) & (p_arr <= edges[i + 1] if i == n_bins - 1 else p_arr < edges[i + 1])
        if mask.any():
            w_m = float(np.sum(mask)) / n
            y_m = float(np.mean(y_arr[mask]))
            p_m = float(np.mean(p_arr[mask]))
            ece += w_m * abs(y_m - p_m)
            reliability += w_m * (p_m - y_m) ** 2
            resolution += w_m * (y_m - y_bar) ** 2

    # Cox logistic calibration: logit(P(Y=1)) = a + b * logit(p) -> ideal: a=0, b=1
    logits = np.log(p_arr / (1.0 - p_arr)).reshape(-1, 1)
    cal_fit = logistic_regression_mle_reference(logits, y_arr)
    # Calibration-in-the-large (fixing slope = 1): solve sum(sigmoid(a + logit(p)) - y) = 0
    a_citl = 0.0
    l_flat = logits[:, 0]
    for _ in range(50):
        p_c = stable_sigmoid(a_citl + l_flat)
        g = float(np.sum(p_c - y_arr))
        h = float(np.sum(np.clip(p_c * (1.0 - p_c), 1e-12, None)))
        step = g / h
        a_citl -= step
        if abs(step) < 1e-9:
            break

    return {
        "brier_score": brier,
        "brier_reliability": reliability,
        "brier_resolution": resolution,
        "brier_uncertainty": uncertainty,
        "ece": ece,
        "calibration_intercept_citl": float(a_citl),
        "calibration_intercept_cox": float(cal_fit["intercept"]),
        "calibration_slope": float(cal_fit["coef"][0]),
    }


# ---------------------------------------------------------------------------
# 7. PDO Scorecard Scaling
# ---------------------------------------------------------------------------
def pdo_scaling_reference(
    y_prob: np.ndarray | pd.Series,
    *,
    pdo: float = 20.0,
    ref_score: float = 600.0,
    ref_odds: float = 1.0,
) -> tuple[np.ndarray, float, float]:
    """Exact PDO Master Scale score: S = Offset + Factor * ln((1 - PD) / PD).

    Good:Bad odds double every `pdo` points; at Good:Bad odds = `ref_odds`, Score = `ref_score`.
    """
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 1e-9, 1.0 - 1e-9)
    factor = float(pdo / np.log(2.0))
    offset = float(ref_score - factor * np.log(ref_odds))
    odds_good_bad = (1.0 - p_arr) / p_arr
    scores = offset + factor * np.log(odds_good_bad)
    return scores, factor, offset


# ---------------------------------------------------------------------------
# 8. PD Prior Correction (King & Zeng / Bayes Log-Odds Shift)
# ---------------------------------------------------------------------------
def pd_prior_correction_reference(
    pd_sample: np.ndarray | pd.Series,
    *,
    sample_prior: float,
    target_prior: float,
) -> np.ndarray:
    """Adjust PDs from development sample prior (e.g. 50%) to production portfolio prior (e.g. 5%).

    Math:
        logit(PD_prod) = logit(PD_sample) + ln(pi_prod / (1 - pi_prod)) - ln(pi_sample / (1 - pi_sample))

    Assumption: Class-conditional feature distribution P(X | Y) is unchanged (prior shift only).
    """
    if not (0.0 < sample_prior < 1.0 and 0.0 < target_prior < 1.0):
        raise ValueError("sample_prior and target_prior must lie strictly in (0, 1).")
    p = np.clip(np.asarray(pd_sample, dtype=float), 1e-9, 1.0 - 1e-9)
    logit_s = np.log(p / (1.0 - p))
    shift = np.log(target_prior / (1.0 - target_prior)) - np.log(sample_prior / (1.0 - sample_prior))
    return stable_sigmoid(logit_s + shift)


# ---------------------------------------------------------------------------
# 9. Expected Loss & Expected Profit
# ---------------------------------------------------------------------------
def expected_loss_profit_reference(
    pd_probs: np.ndarray | pd.Series,
    *,
    ead: float,
    lgd: float,
    profit_margin_good: float,
) -> dict[str, Any]:
    """Compute loan-level EL, Expected Profit, and analytical break-even PD threshold.

    Break-even condition: (1 - PD*) * m * EAD - PD* * LGD * EAD = 0  =>  PD* = m / (m + LGD).
    """
    p = np.clip(np.asarray(pd_probs, dtype=float), 0.0, 1.0)
    el = p * lgd * ead
    ep = (1.0 - p) * profit_margin_good * ead - el
    breakeven_pd = profit_margin_good / (profit_margin_good + lgd)
    return {
        "el_per_loan": el,
        "ep_per_loan": ep,
        "portfolio_total_el": float(np.sum(el)),
        "portfolio_total_ep": float(np.sum(ep)),
        "breakeven_pd": float(breakeven_pd),
    }


# ---------------------------------------------------------------------------
# 10. Paired DeLong Test for Correlated ROC-AUC Comparison (Sun & Xu 2014)
# ---------------------------------------------------------------------------
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    return stats.rankdata(x, method="average")


def delong_paired_auc_test(
    y_true: np.ndarray | pd.Series,
    prob_a: np.ndarray | pd.Series,
    prob_b: np.ndarray | pd.Series,
    *,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Exact paired DeLong test for H0: AUC(A) == AUC(B) on the same sample.

    Uses structural placement values (DeLong et al. 1988; Sun & Xu 2014) to compute
    exact asymptotic covariance Cov(AUC_A, AUC_B), variance of (AUC_A - AUC_B),
    two-sided p-value, and (1 - alpha) confidence interval.
    """
    y = np.asarray(y_true, dtype=int)
    preds = np.vstack([np.asarray(prob_a, dtype=float), np.asarray(prob_b, dtype=float)])
    pos_mask = y == 1
    neg_mask = y == 0
    m = int(np.sum(pos_mask))
    n = int(np.sum(neg_mask))
    if m < 2 or n < 2:
        raise ValueError("Need at least 2 positive and 2 negative samples for DeLong test.")

    v10 = np.zeros((2, m), dtype=float)
    v01 = np.zeros((2, n), dtype=float)
    aucs = np.zeros(2, dtype=float)

    for k in range(2):
        x_pos = preds[k, pos_mask]
        x_neg = preds[k, neg_mask]
        tx = _compute_midrank(x_pos)
        ty = _compute_midrank(x_neg)
        tz = _compute_midrank(np.concatenate([x_pos, x_neg]))
        v10[k] = (tz[:m] - tx) / n
        v01[k] = 1.0 - (tz[m:] - ty) / m
        aucs[k] = float(np.mean(v10[k]))

    s10 = np.cov(v10, ddof=1)
    s01 = np.cov(v01, ddof=1)
    cov_auc = s10 / m + s01 / n

    diff = float(aucs[0] - aucs[1])
    var_diff = float(cov_auc[0, 0] + cov_auc[1, 1] - 2.0 * cov_auc[0, 1])
    se_diff = float(np.sqrt(max(var_diff, 1e-18)))
    z_stat = diff / se_diff if var_diff > 1e-18 else 0.0
    p_value = float(2.0 * stats.norm.sf(abs(z_stat)))
    z_crit = float(stats.norm.ppf(1.0 - alpha / 2.0))

    return {
        "auc_a": round(float(aucs[0]), 4),
        "auc_b": round(float(aucs[1]), 4),
        "auc_diff": round(diff, 4),
        "se_diff": round(se_diff, 4),
        "ci_low": round(diff - z_crit * se_diff, 4),
        "ci_high": round(diff + z_crit * se_diff, 4),
        "z_stat": round(z_stat, 4),
        "p_value": round(p_value, 4),
        "significant_5pct": bool(p_value < alpha),
    }


# ---------------------------------------------------------------------------
# 11. Stratified Paired Bootstrap for Delta-AUC, Delta-KS, Delta-Brier
# ---------------------------------------------------------------------------
def paired_bootstrap_diff_reference(
    y_true: np.ndarray | pd.Series,
    prob_a: np.ndarray | pd.Series,
    prob_b: np.ndarray | pd.Series,
    *,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> pd.DataFrame:
    """Stratified paired bootstrap CIs and two-sided empirical p-values for (Model A - Model B)."""
    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(prob_a, dtype=float)
    pb = np.asarray(prob_b, dtype=float)
    rng = np.random.default_rng(random_state)

    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]

    d_auc = np.empty(n_bootstrap)
    d_ks = np.empty(n_bootstrap)
    d_brier = np.empty(n_bootstrap)

    for b in range(n_bootstrap):
        idx = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        ys, psa, psb = y[idx], pa[idx], pb[idx]
        ma = roc_auc_gini_ks_reference(ys, psa)
        mb = roc_auc_gini_ks_reference(ys, psb)
        d_auc[b] = ma["roc_auc"] - mb["roc_auc"]
        d_ks[b] = ma["ks"] - mb["ks"]
        d_brier[b] = float(np.mean((psa - ys) ** 2) - np.mean((psb - ys) ** 2))

    alpha = (1.0 - ci_level) / 2.0
    rows = []
    for name, arr in [("Delta ROC-AUC (A-B)", d_auc), ("Delta KS (A-B)", d_ks), ("Delta Brier (A-B)", d_brier)]:
        lo, hi = float(np.quantile(arr, alpha)), float(np.quantile(arr, 1.0 - alpha))
        p_emp = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        rows.append(
            {
                "metric": name,
                "mean_diff": round(float(arr.mean()), 4),
                "std_diff": round(float(arr.std(ddof=1)), 4),
                "ci_low": round(lo, 4),
                "ci_high": round(hi, 4),
                "p_value_emp": round(min(p_emp, 1.0), 4),
                "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
            }
        )
    return pd.DataFrame(rows)
