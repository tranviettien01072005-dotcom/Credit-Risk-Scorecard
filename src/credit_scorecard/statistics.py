"""Statistical inference: hypothesis testing, VIF, Logit diagnostics, Hosmer-Lemeshow, and bootstrap CIs."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from credit_scorecard.metrics import compute_ks_statistic


def univariate_hypothesis_tests(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    special_values: list[int] | None = None,
) -> pd.DataFrame:
    """Run Mann-Whitney U and 2-sample KS tests (Default vs Non-Default) with Benjamini-Hochberg FDR correction."""
    specials = set(special_values or [])
    y_arr = np.asarray(y, dtype=int)
    rows: list[dict[str, Any]] = []

    for col in X.columns:
        s = X[col]
        valid_mask = (~s.isna()) & (~s.isin(specials))
        good_vals = s[valid_mask & (y_arr == 0)].to_numpy(dtype=float)
        bad_vals = s[valid_mask & (y_arr == 1)].to_numpy(dtype=float)

        if len(good_vals) < 10 or len(bad_vals) < 10:
            rows.append(
                {
                    "feature": col,
                    "valid_n": int(valid_mask.sum()),
                    "median_good": np.nan,
                    "median_bad": np.nan,
                    "mw_u_stat": np.nan,
                    "mw_p_value": 1.0,
                    "ks_2samp_stat": np.nan,
                    "ks_p_value": 1.0,
                }
            )
            continue

        mw_stat, mw_p = stats.mannwhitneyu(bad_vals, good_vals, alternative="two-sided")
        ks_stat, ks_p = stats.ks_2samp(bad_vals, good_vals)
        rows.append(
            {
                "feature": col,
                "valid_n": int(valid_mask.sum()),
                "median_good": round(float(np.median(good_vals)), 3),
                "median_bad": round(float(np.median(bad_vals)), 3),
                "mw_u_stat": round(float(mw_stat), 1),
                "mw_p_value": float(mw_p),
                "ks_2samp_stat": round(float(ks_stat), 4),
                "ks_p_value": float(ks_p),
            }
        )

    df = pd.DataFrame(rows)
    if len(df) > 0:
        _, fdr_p, _, _ = multipletests(df["mw_p_value"].fillna(1.0), method="fdr_bh")
        df["mw_p_fdr"] = fdr_p
        df["significant_5pct"] = df["mw_p_fdr"] < 0.05
    return df.sort_values("ks_2samp_stat", ascending=False).reset_index(drop=True)


def compute_vif_table(X_woe: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor (VIF) on WoE-encoded features to detect multicollinearity."""
    X_clean = X_woe.astype(float).copy()
    X_const = sm.add_constant(X_clean, has_constant="add")
    rows = []
    for i, col in enumerate(X_const.columns):
        if col == "const":
            continue
        vif_val = float(variance_inflation_factor(X_const.values, i))
        status = "OK" if vif_val < 5.0 else ("Moderate" if vif_val < 10.0 else "High")
        rows.append({"feature": col, "vif": round(vif_val, 3), "status": status})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def hosmer_lemeshow_test(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    n_groups: int = 10,
) -> dict[str, float]:
    """Compute Hosmer-Lemeshow goodness-of-fit chi-square statistic and p-value."""
    df = pd.DataFrame(
        {"y": np.asarray(y_true, dtype=int), "p": np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1 - 1e-7)}
    )
    df["group"] = pd.qcut(df["p"], q=n_groups, duplicates="drop")
    grouped = df.groupby("group", observed=True).agg(
        n=("y", "count"),
        obs_bad=("y", "sum"),
        exp_bad=("p", "sum"),
    )
    obs_good = grouped["n"] - grouped["obs_bad"]
    exp_good = grouped["n"] - grouped["exp_bad"]

    hl_stat = float(
        np.sum(
            ((grouped["obs_bad"] - grouped["exp_bad"]) ** 2) / np.maximum(grouped["exp_bad"], 1e-9)
            + ((obs_good - exp_good) ** 2) / np.maximum(exp_good, 1e-9)
        )
    )
    dof = max(len(grouped) - 2, 1)
    p_value = float(1.0 - stats.chi2.cdf(hl_stat, df=dof))
    return {"hl_statistic": round(hl_stat, 4), "dof": int(dof), "p_value": round(p_value, 4)}


def fit_statsmodels_logit_diagnostics(X_woe: pd.DataFrame, y: pd.Series) -> dict[str, Any]:
    """Fit exact MLE Logistic Regression via statsmodels for rigorous likelihood & Wald diagnostics."""
    X_const = sm.add_constant(X_woe.astype(float), has_constant="add")
    result = sm.Logit(y.astype(int), X_const).fit(disp=False, maxiter=200)

    coef_table = pd.DataFrame(
        {
            "feature": result.params.index,
            "coef": result.params.values.round(4),
            "std_err": result.bse.values.round(4),
            "z_stat": result.tvalues.values.round(4),
            "p_value": result.pvalues.values.round(4),
            "ci_lower_95": result.conf_int()[0].values.round(4),
            "ci_upper_95": result.conf_int()[1].values.round(4),
            "odds_ratio": np.exp(result.params.values).round(4),
        }
    )

    return {
        "n_obs": int(result.nobs),
        "log_likelihood": round(float(result.llf), 2),
        "null_log_likelihood": round(float(result.llnull), 2),
        "mcfadden_pseudo_r2": round(float(result.prsquared), 4),
        "aic": round(float(result.aic), 2),
        "bic": round(float(result.bic), 2),
        "llr_statistic": round(float(result.llr), 2),
        "llr_p_value": float(result.llr_pvalue),
        "coef_table": coef_table,
    }


def bootstrap_metric_cis(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    n_bootstrap: int = 300,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute stratified bootstrap confidence intervals for ROC-AUC, Gini, KS, and PR-AUC."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(random_state)

    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]

    aucs, ginis, kss, pr_aucs = [], [], [], []
    for _ in range(n_bootstrap):
        sample_idx = np.concatenate(
            [
                rng.choice(pos_idx, size=len(pos_idx), replace=True),
                rng.choice(neg_idx, size=len(neg_idx), replace=True),
            ]
        )
        ys, ps = y_arr[sample_idx], p_arr[sample_idx]
        auc = float(roc_auc_score(ys, ps))
        ks, _ = compute_ks_statistic(ys, ps)
        pr_auc = float(average_precision_score(ys, ps))
        aucs.append(auc)
        ginis.append(2.0 * auc - 1.0)
        kss.append(ks)
        pr_aucs.append(pr_auc)

    alpha = (1.0 - ci_level) / 2.0
    rows = []
    for name, vals in [("ROC-AUC", aucs), ("Gini", ginis), ("KS", kss), ("PR-AUC", pr_aucs)]:
        arr = np.asarray(vals)
        rows.append(
            {
                "metric": name,
                "mean": round(float(arr.mean()), 4),
                "std": round(float(arr.std(ddof=1)), 4),
                "ci_low": round(float(np.quantile(arr, alpha)), 4),
                "ci_high": round(float(np.quantile(arr, 1.0 - alpha)), 4),
            }
        )
    return pd.DataFrame(rows)
