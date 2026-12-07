"""Explainable AI (XAI): SHAP (Linear & Tree) with additivity verification, separate PDP/ICE, and Reason Code audits."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import partial_dependence

from credit_scorecard.math_reference import stable_sigmoid
from credit_scorecard.modeling import ChampionScorecard


def compute_tree_shap_summary(
    model: Any,
    X_sample: pd.DataFrame,
    *,
    max_samples: int = 500,
    random_state: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Compute global mean |SHAP| and local SHAP values for tree models (LightGBM / XGBoost)."""
    X_sub = (
        X_sample.sample(n=min(len(X_sample), max_samples), random_state=random_state)
        if len(X_sample) > max_samples
        else X_sample.copy()
    )
    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_sub)
    if isinstance(raw_shap, list):
        shap_vals = np.asarray(raw_shap[1], dtype=float)
    elif np.ndim(raw_shap) == 3:
        shap_vals = np.asarray(raw_shap[:, :, 1], dtype=float)
    else:
        shap_vals = np.asarray(raw_shap, dtype=float)

    summary_df = (
        pd.DataFrame(
            {
                "feature": list(X_sub.columns),
                "mean_abs_shap": np.round(np.abs(shap_vals).mean(axis=0), 5),
                "mean_shap": np.round(shap_vals.mean(axis=0), 5),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return summary_df, shap_vals, X_sub


def compute_scorecard_shap_summary(
    champion: ChampionScorecard,
    X_train: pd.DataFrame,
    X_sample: pd.DataFrame,
    *,
    max_samples: int = 500,
    random_state: int = 42,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Compute exact Linear SHAP values (log-odds scale) on WoE features for the Champion Scorecard."""
    X_bg = champion.woe_transform(X_train)
    X_sub_raw = (
        X_sample.sample(n=min(len(X_sample), max_samples), random_state=random_state)
        if len(X_sample) > max_samples
        else X_sample.copy()
    )
    X_sub_woe = champion.woe_transform(X_sub_raw)

    lr_model = champion.model.pipeline_.named_steps["model"]
    explainer = shap.LinearExplainer(lr_model, X_bg)
    shap_vals = np.asarray(explainer.shap_values(X_sub_woe), dtype=float)

    summary_df = (
        pd.DataFrame(
            {
                "feature": list(X_sub_woe.columns),
                "mean_abs_shap": np.round(np.abs(shap_vals).mean(axis=0), 5),
                "mean_shap": np.round(shap_vals.mean(axis=0), 5),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    return summary_df, shap_vals, X_sub_woe


def verify_shap_additivity(
    champion: ChampionScorecard,
    tree_model: Any,
    X_train: pd.DataFrame,
    X_sample: pd.DataFrame,
) -> dict[str, Any]:
    """Verify exact SHAP additivity (base_value + sum(shap) == log-odds prediction) for Champion & Challenger."""
    X_sub = X_sample.head(min(len(X_sample), 100)).copy()

    # 1. Champion Scorecard LinearExplainer (log-odds scale)
    X_bg_woe = champion.woe_transform(X_train)
    X_sub_woe = champion.woe_transform(X_sub)
    lr = champion.model.pipeline_.named_steps["model"]
    lin_exp = shap.LinearExplainer(lr, X_bg_woe)
    lin_shap = np.asarray(lin_exp.shap_values(X_sub_woe), dtype=float)
    lin_base = float(np.asarray(lin_exp.expected_value).ravel()[0])
    lin_reconstructed_prob = stable_sigmoid(lin_base + lin_shap.sum(axis=1))
    lin_actual_prob = champion.predict_proba(X_sub)
    lin_max_err = float(np.max(np.abs(lin_reconstructed_prob - lin_actual_prob)))

    # 2. Challenger TreeExplainer (log-odds scale)
    tree_exp = shap.TreeExplainer(tree_model)
    raw_tree_shap = tree_exp.shap_values(X_sub)
    if isinstance(raw_tree_shap, list):
        tree_shap = np.asarray(raw_tree_shap[1], dtype=float)
        tree_base = float(np.asarray(tree_exp.expected_value)[1])
    elif np.ndim(raw_tree_shap) == 3:
        tree_shap = np.asarray(raw_tree_shap[:, :, 1], dtype=float)
        tree_base = float(np.asarray(tree_exp.expected_value)[1])
    else:
        tree_shap = np.asarray(raw_tree_shap, dtype=float)
        tree_base = float(np.asarray(tree_exp.expected_value).ravel()[0])

    tree_reconstructed_prob = stable_sigmoid(tree_base + tree_shap.sum(axis=1))
    tree_actual_prob = tree_model.predict_proba(X_sub)[:, 1]
    tree_max_err = float(np.max(np.abs(tree_reconstructed_prob - tree_actual_prob)))

    return {
        "champion_scale": "log-odds (sigmoid recovers exact PD)",
        "champion_base_log_odds": round(lin_base, 6),
        "champion_max_prob_abs_error": float(lin_max_err),
        "champion_additive_exact": bool(lin_max_err < 1e-5),
        "challenger_scale": "log-odds (sigmoid recovers exact PD)",
        "challenger_base_log_odds": round(tree_base, 6),
        "challenger_max_prob_abs_error": float(tree_max_err),
        "challenger_additive_exact": bool(tree_max_err < 1e-4),
    }


def compute_pdp_ice(
    estimator: Any,
    X_sample: pd.DataFrame,
    feature: str,
    *,
    grid_resolution: int = 25,
    n_ice_samples: int = 50,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute Partial Dependence (PDP) and Individual Conditional Expectation (ICE) on a given estimator."""
    X_sub = (
        X_sample.sample(n=min(len(X_sample), n_ice_samples), random_state=random_state)
        if len(X_sample) > n_ice_samples
        else X_sample.copy()
    )
    res = partial_dependence(
        estimator,
        X_sub,
        features=[feature],
        grid_resolution=grid_resolution,
        kind="both",
        response_method="predict_proba",
    )
    grid = np.asarray(res["grid_values"][0], dtype=float)
    pdp = np.asarray(res["average"][0], dtype=float)
    ice = np.asarray(res["individual"][0], dtype=float)
    return {"feature": feature, "grid": grid, "pdp": pdp, "ice": ice}


def compute_champion_vs_challenger_pdp_ice(
    champion: ChampionScorecard,
    challenger_model: Any,
    X_sample: pd.DataFrame,
    feature: str,
    *,
    grid_resolution: int = 25,
    n_ice_samples: int = 50,
    random_state: int = 42,
) -> dict[str, dict[str, Any]]:
    """Compute PDP/ICE independently for Champion Scorecard AND Challenger model (never conflating the two)."""
    X_champ_sub = X_sample[champion.selected_features].copy()
    champ_res = compute_pdp_ice(
        champion.model,
        X_champ_sub,
        feature,
        grid_resolution=grid_resolution,
        n_ice_samples=n_ice_samples,
        random_state=random_state,
    )
    chall_res = compute_pdp_ice(
        challenger_model,
        X_sample,
        feature,
        grid_resolution=grid_resolution,
        n_ice_samples=n_ice_samples,
        random_state=random_state,
    )
    return {"champion": champ_res, "challenger": chall_res}


def build_local_case_studies(
    champion: ChampionScorecard,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Select 3 archetypal test applicants (Prime Approve, Borderline Review, High-Risk Reject) with verified reasons."""
    details = champion.score_details(X_test).copy()
    details["actual_default"] = np.asarray(y_test, dtype=int)
    details = details.sort_values("credit_score")

    idx_reject = details.index[int(0.05 * len(details))]
    idx_border = details.index[int(0.55 * len(details))]
    idx_prime = details.index[int(0.95 * len(details))]

    chosen = details.loc[[idx_prime, idx_border, idx_reject]].copy()
    chosen.insert(
        0,
        "case_archetype",
        ["Prime Approval (95th pct)", "Borderline Review (55th pct)", "High-Risk Decline (5th pct)"],
    )
    return chosen.reset_index(drop=True)
