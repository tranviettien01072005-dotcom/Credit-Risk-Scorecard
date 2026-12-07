"""Explainable AI (XAI): SHAP global/local explanations, PDP, and ICE curves."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import partial_dependence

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
    # Handle binary classifiers returning list [class0, class1] or 3D array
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
    """Compute exact Linear SHAP values on WoE-transformed features for the Champion Scorecard."""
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


def compute_pdp_ice(
    estimator: Any,
    X_sample: pd.DataFrame,
    feature: str,
    *,
    grid_resolution: int = 25,
    n_ice_samples: int = 50,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute Partial Dependence (PDP) and Individual Conditional Expectation (ICE) curves."""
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
