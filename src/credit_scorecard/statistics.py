"""Statistical inference: hypothesis tests + effect sizes, VIF, MLE diagnostics, DeLong, Bootstrap, and CV stability."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

from credit_scorecard.math_reference import (
    delong_paired_auc_test,
    paired_bootstrap_diff_reference,
    roc_auc_gini_ks_reference,
)
from credit_scorecard.metrics import compute_ks_statistic


def univariate_hypothesis_tests(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    special_values: list[int] | None = None,
) -> pd.DataFrame:
    """Run Mann-Whitney U + Rank-Biserial effect size & 2-sample KS on valid non-special values (FDR corrected).

    Note: Should be executed strictly on development/train data during EDA to avoid research leakage into holdout.
    """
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
                    "rank_biserial_r": np.nan,
                    "mw_p_value": 1.0,
                    "ks_2samp_stat": np.nan,
                    "ks_p_value": 1.0,
                }
            )
            continue

        mw_stat, mw_p = stats.mannwhitneyu(bad_vals, good_vals, alternative="two-sided")
        # Exact non-parametric effect size: Rank-Biserial r = 2*U / (n_bad * n_good) - 1 in [-1, 1]
        # Positive r => Default values tend to be larger than Good values; negative => smaller.
        rank_biserial = float(2.0 * mw_stat / (len(bad_vals) * len(good_vals)) - 1.0)
        ks_stat, ks_p = stats.ks_2samp(bad_vals, good_vals)
        rows.append(
            {
                "feature": col,
                "valid_n": int(valid_mask.sum()),
                "median_good": round(float(np.median(good_vals)), 3),
                "median_bad": round(float(np.median(bad_vals)), 3),
                "mw_u_stat": round(float(mw_stat), 1),
                "rank_biserial_r": round(rank_biserial, 4),
                "mw_p_value": float(mw_p),
                "ks_2samp_stat": round(float(ks_stat), 4),
                "ks_p_value": float(ks_p),
            }
        )

    df = pd.DataFrame(rows)
    if len(df) > 0:
        _, fdr_mw, _, _ = multipletests(df["mw_p_value"].fillna(1.0), method="fdr_bh")
        _, fdr_ks, _, _ = multipletests(df["ks_p_value"].fillna(1.0), method="fdr_bh")
        df["mw_p_fdr"] = fdr_mw
        df["ks_p_fdr"] = fdr_ks
        df["significant_5pct"] = df["mw_p_fdr"] < 0.05
    return df.sort_values("ks_2samp_stat", ascending=False).reset_index(drop=True)


def compute_vif_table(X_woe: pd.DataFrame) -> pd.DataFrame:
    """Compute VIF on WoE-encoded features (rule-of-thumb diagnostic; not a formal hypothesis test)."""
    X_clean = X_woe.astype(float).copy()
    X_const = sm.add_constant(X_clean, has_constant="add")
    rows = []
    for i, col in enumerate(X_const.columns):
        if col == "const":
            continue
        vif_val = float(variance_inflation_factor(X_const.values, i))
        status = "Low (<5)" if vif_val < 5.0 else ("Moderate (5-10)" if vif_val < 10.0 else "High (>=10)")
        rows.append({"feature": col, "vif": round(vif_val, 3), "status": status})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def hosmer_lemeshow_test(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    n_groups: int = 10,
) -> dict[str, Any]:
    """Compute Hosmer-Lemeshow chi-square statistic.

    Statistical note: A high p-value does NOT prove perfect calibration (absence of evidence != evidence
    of absence), and HL is sensitive to sample size and binning. Always pair with Calibration Intercept/Slope & ECE.
    """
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
    """Fit exact MLE Logistic Regression via statsmodels.

    Post-selection inference caveat: Because variables were selected via IV/correlation/suppressor screening
    on the same training sample, naive Wald p-values are optimistic (anti-conservative). Validate stability via CV.
    """
    X_const = sm.add_constant(X_woe.astype(float), has_constant="add")
    result = sm.Logit(y.astype(int), X_const).fit(disp=False, maxiter=200)

    coef_table = pd.DataFrame(
        {
            "feature": result.params.index,
            "coef": result.params.values.round(4),
            "std_err": result.bse.values.round(4),
            "z_stat": result.tvalues.values.round(4),
            "p_value_naive": result.pvalues.values.round(4),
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
        "post_selection_note": (
            "Naive Wald p-values are computed post feature-selection & supervised binning on X_train; "
            "treat them as descriptive diagnostics and rely on repeated-CV stability & out-of-sample CIs for inference."
        ),
        "coef_table": coef_table,
    }


def bootstrap_metric_cis(
    y_true: np.ndarray | pd.Series,
    y_prob: np.ndarray | pd.Series,
    *,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute stratified bootstrap CIs (default B=2000) for ROC-AUC, Gini, KS, Average Precision, and Brier."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(random_state)

    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]

    aucs, ginis, kss, aps, briers = [], [], [], [], []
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
        ap = float(average_precision_score(ys, ps))
        brier = float(np.mean((ps - ys) ** 2))
        aucs.append(auc)
        ginis.append(2.0 * auc - 1.0)
        kss.append(ks)
        aps.append(ap)
        briers.append(brier)

    alpha = (1.0 - ci_level) / 2.0
    rows = []
    for name, vals in [
        ("ROC-AUC", aucs),
        ("Gini", ginis),
        ("KS", kss),
        ("Average Precision", aps),
        ("Brier Score", briers),
    ]:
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


def compare_models_statistically(
    y_true: np.ndarray | pd.Series,
    champion_prob: np.ndarray | pd.Series,
    challengers: dict[str, np.ndarray | pd.Series],
    *,
    n_bootstrap: int = 2000,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compare Champion vs each Challenger using paired DeLong test and paired Bootstrap CIs (Delta AUC, KS, Brier)."""
    rows = []
    for name, chall_prob in challengers.items():
        dl = delong_paired_auc_test(y_true, champion_prob, chall_prob)
        pb = paired_bootstrap_diff_reference(
            y_true, champion_prob, chall_prob, n_bootstrap=n_bootstrap, random_state=random_state
        ).set_index("metric")
        rows.append(
            {
                "comparison": f"Champion vs {name}",
                "auc_diff": dl["auc_diff"],
                "delong_ci_95": f"[{dl['ci_low']}, {dl['ci_high']}]",
                "delong_p": dl["p_value"],
                "delong_sig_5pct": dl["significant_5pct"],
                "ks_diff": float(pb.loc["Delta KS (A-B)", "mean_diff"]),
                "ks_ci_95": f"[{pb.loc['Delta KS (A-B)', 'ci_low']}, {pb.loc['Delta KS (A-B)', 'ci_high']}]",
                "brier_diff": float(pb.loc["Delta Brier (A-B)", "mean_diff"]),
                "brier_ci_95": f"[{pb.loc['Delta Brier (A-B)', 'ci_low']}, {pb.loc['Delta Brier (A-B)', 'ci_high']}]",
            }
        )
    return pd.DataFrame(rows)


def repeated_cv_scorecard_stability(
    X_dev: pd.DataFrame,
    y_dev: pd.Series,
    special_codes: dict[str, list[Any]] | None,
    config: dict[str, Any],
    *,
    n_splits: int = 5,
    n_repeats: int = 2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit full binning + IV/corr/suppressor selection + WoE LR STRICTLY inside each fold of Repeated Stratified CV.

    Returns:
        - fold_metrics_df: out-of-fold AUC, Gini, KS, Brier per fold
        - stability_df: per-feature selection rate (%) and coefficient mean/std/min/max across folds
    """
    from credit_scorecard.data import build_specials_dict
    from credit_scorecard.modeling import train_champion_scorecard

    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
    fold_rows = []
    coef_records: dict[str, list[float]] = {c: [] for c in X_dev.columns}
    n_total_folds = n_splits * n_repeats

    for fold_idx, (tr_idx, va_idx) in enumerate(rskf.split(X_dev, y_dev), start=1):
        X_tr = X_dev.iloc[tr_idx].reset_index(drop=True)
        y_tr = y_dev.iloc[tr_idx].reset_index(drop=True)
        X_va = X_dev.iloc[va_idx].reset_index(drop=True)
        y_va = y_dev.iloc[va_idx].reset_index(drop=True)

        fold_specials = build_specials_dict(X_tr, special_codes)
        champ = train_champion_scorecard(X_tr, y_tr, fold_specials, config, prune_suppressors=True)
        preds = champ.predict_proba(X_va)
        m = roc_auc_gini_ks_reference(y_va, preds)
        brier = float(np.mean((preds - y_va.to_numpy(dtype=float)) ** 2))
        fold_rows.append(
            {
                "fold": fold_idx,
                "n_selected": len(champ.selected_features),
                "auc": round(m["roc_auc"], 4),
                "gini": round(m["gini"], 4),
                "ks": round(m["ks"], 4),
                "brier": round(brier, 4),
            }
        )
        for feat, cval in zip(champ.selected_features, champ.model.coef_[0]):
            coef_records[feat].append(float(cval))

    stability_rows = []
    for feat, vals in coef_records.items():
        sel_rate = len(vals) / n_total_folds
        stability_rows.append(
            {
                "feature": feat,
                "selection_rate": round(sel_rate, 3),
                "folds_selected": len(vals),
                "coef_mean": round(float(np.mean(vals)), 4) if vals else np.nan,
                "coef_std": round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else np.nan,
                "coef_min": round(float(np.min(vals)), 4) if vals else np.nan,
                "coef_max": round(float(np.max(vals)), 4) if vals else np.nan,
                "sign_flips": int(sum(v < 0 for v in vals)),
            }
        )

    stability_df = (
        pd.DataFrame(stability_rows)
        .sort_values(["selection_rate", "coef_mean"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return pd.DataFrame(fold_rows), stability_df
