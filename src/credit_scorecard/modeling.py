"""Champion-Challenger modeling: Raw/L1/L2 LR, WoE Scorecard (pruned & constrained), Optuna XGB/LGB, and Ablation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from category_encoders.woe import WOEEncoder
from scipy.optimize import minimize
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression as SklearnLogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from credit_scorecard.math_reference import (
    logistic_gradient_and_hessian,
    logistic_log_likelihood,
    pdo_scaling_reference,
    stable_sigmoid,
)
from credit_scorecard.metrics import compute_classification_metrics
from skorecard import Skorecard
from skorecard.bucketers import DecisionTreeBucketer, OptimalBucketer
from skorecard.pipeline import BucketingProcess
from skorecard.reporting import iv as compute_iv
from skorecard.rescale import ScoreCardPoints

optuna.logging.set_verbosity(optuna.logging.WARNING)


class SpecialCodeIndicatorTransformer(TransformerMixin, BaseEstimator):
    """Create separate binary indicator columns for each special bureau code (-9, -8, -7) and replace with NaN.

    Fits strictly on training columns to avoid leakage and prevent collapsing distinct bureau sentinel codes.
    """

    def __init__(self, special_values: tuple[int, ...] = (-9, -8, -7)):
        self.special_values = special_values

    def fit(self, X: pd.DataFrame, y: Any = None) -> SpecialCodeIndicatorTransformer:
        self.feature_names_in_ = list(X.columns)
        self.indicator_specs_: list[tuple[str, int]] = []
        for col in self.feature_names_in_:
            vals = set(X[col].dropna().unique().tolist())
            for code in self.special_values:
                if code in vals:
                    self.indicator_specs_.append((col, code))
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X[self.feature_names_in_].copy().astype(float)
        indicators: dict[str, np.ndarray] = {}
        for col, code in self.indicator_specs_:
            indicators[f"{col}__is_special_{code}"] = (X[col].to_numpy() == code).astype(float)
        out = out.replace(list(self.special_values), np.nan)
        if indicators:
            out = pd.concat([out, pd.DataFrame(indicators, index=X.index)], axis=1)
        return out


@dataclass
class ChampionScorecard:
    """Bundled Champion Scorecard with PDO point scaling, exact score auditing, risk grades, and reason codes."""

    model: Skorecard
    scorecard_points: ScoreCardPoints
    selected_features: list[str]
    feature_selection_table: pd.DataFrame
    risk_grades: list[dict[str, Any]]
    pruned_suppressors: list[str]
    pdo: float = 20.0
    ref_score: float = 600.0
    ref_odds: float = 1.0

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted Probability of Default (class 1)."""
        return self.model.predict_proba(X[self.selected_features])[:, 1]

    def woe_transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return WoE-encoded DataFrame for selected features."""
        return self.model.woe_transform(X[self.selected_features])[self.selected_features]

    def score_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return per-feature integer scorecard points (raises ValueError on unmapped bucket)."""
        return self.scorecard_points.transform(X[self.selected_features])

    def score(self, X: pd.DataFrame) -> pd.Series:
        """Return total rounded Master Scale credit score for each row (skipna=False to prevent silent drops)."""
        return self.score_features(X).sum(axis=1, skipna=False).astype(int)

    def exact_score(self, X: pd.DataFrame) -> np.ndarray:
        """Return exact unrounded continuous PDO score directly from model PD."""
        scores, _, _ = pdo_scaling_reference(
            self.predict_proba(X), pdo=self.pdo, ref_score=self.ref_score, ref_odds=self.ref_odds
        )
        return scores

    def rounding_error_summary(self, X: pd.DataFrame) -> dict[str, float]:
        """Quantify point-table rounding discrepancy between integer Scorecard sum and exact PDO score."""
        s_int = self.score(X).to_numpy(dtype=float)
        s_exact = self.exact_score(X)
        diff = s_int - s_exact
        return {
            "mean_diff_pts": round(float(np.mean(diff)), 4),
            "std_diff_pts": round(float(np.std(diff)), 4),
            "max_abs_diff_pts": round(float(np.max(np.abs(diff))), 4),
            "theoretical_max_bound_pts": round(0.5 * len(self.selected_features), 2),
            "score_exact_corr": round(float(np.corrcoef(s_int, s_exact)[0, 1]), 6),
        }

    def assign_risk_grade(self, scores: pd.Series | np.ndarray) -> tuple[list[str], list[str]]:
        """Map credit scores to banking risk grades (A-E) and credit decisions."""
        sorted_grades = sorted(self.risk_grades, key=lambda g: g["min_score"], reverse=True)
        grades: list[str] = []
        decisions: list[str] = []
        for s in np.asarray(scores, dtype=float):
            assigned = sorted_grades[-1]
            for rule in sorted_grades:
                if s >= rule["min_score"]:
                    assigned = rule
                    break
            grades.append(str(assigned["grade"]))
            decisions.append(str(assigned["decision"]))
        return grades, decisions

    def score_details(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return full applicant scoring table (score, PD, risk grade, decision, reason codes)."""
        feat_pts = self.score_features(X)
        total_scores = feat_pts.sum(axis=1, skipna=False).astype(int)
        pds = self.predict_proba(X)
        grades, decisions = self.assign_risk_grade(total_scores)
        reasons = self.explain_reasons(X, top_k=3, _feat_pts=feat_pts)

        return pd.DataFrame(
            {
                "credit_score": total_scores.values,
                "pd": np.round(pds, 4),
                "risk_grade": grades,
                "decision": decisions,
                "top_reason_codes": reasons,
            },
            index=X.index,
        )

    def explain_reasons(
        self,
        X: pd.DataFrame,
        *,
        top_k: int = 3,
        _feat_pts: pd.DataFrame | None = None,
    ) -> list[str]:
        """Generate top-k adverse Reason Codes per applicant based on point deficit vs max achievable bin points."""
        feat_pts = _feat_pts if _feat_pts is not None else self.score_features(X)
        points_table = self.scorecard_points.get_scorecard_points()
        max_pts = points_table[points_table["feature"] != "Intercept"].groupby("feature")["Points"].max().to_dict()

        deficits = pd.DataFrame(
            {col: max_pts.get(col, 0) - feat_pts[col] for col in feat_pts.columns},
            index=feat_pts.index,
        )

        reason_list: list[str] = []
        for _, row in deficits.iterrows():
            adverse = row[row > 0].sort_values(ascending=False).head(top_k)
            if len(adverse) == 0:
                reason_list.append("No adverse risk factors")
            else:
                formatted = [f"{feat} (-{int(round(val))} pts)" for feat, val in adverse.items()]
                reason_list.append("; ".join(formatted))
        return reason_list


class NonNegativeWoEScorecard:
    """WoE Logistic Regression fitted with explicit non-negativity constraints (beta_j >= 0) via L-BFGS-B.

    Allows direct comparison between iterative suppressor pruning and constrained optimization.
    """

    def __init__(self, bucketing: BucketingProcess, encoder: WOEEncoder, features: list[str], beta: np.ndarray):
        self.bucketing = bucketing
        self.encoder = encoder
        self.features = features
        self.intercept_ = float(beta[0])
        self.coef_ = beta[1:]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        X_woe = self.encoder.transform(self.bucketing.transform(X[self.features]))[self.features].to_numpy(dtype=float)
        z = self.intercept_ + X_woe @ self.coef_
        p1 = stable_sigmoid(z)
        return np.column_stack([1.0 - p1, p1])


def _make_bucketing_process(
    variables: list[str],
    specials: dict[str, dict[str, list[Any]]],
    bucketing_cfg: dict[str, Any],
    random_state: int,
) -> BucketingProcess:
    """Create a 2-stage monotonic BucketingProcess for numerical credit bureau features."""
    filtered_specials = {k: v for k, v in specials.items() if k in variables}
    return BucketingProcess(
        specials=filtered_specials,
        prebucketing_pipeline=make_pipeline(
            DecisionTreeBucketer(
                variables=variables,
                max_n_bins=int(bucketing_cfg.get("prebucket_max_bins", 25)),
                min_bin_size=float(bucketing_cfg.get("prebucket_min_bin_size", 0.02)),
            )
        ),
        bucketing_pipeline=make_pipeline(
            OptimalBucketer(
                variables=variables,
                max_n_bins=int(bucketing_cfg.get("final_max_bins", 6)),
                min_bin_size=float(bucketing_cfg.get("final_min_bin_size", 0.05)),
                monotonic_trend=bucketing_cfg.get("monotonic_trend", "auto_asc_desc"),
            )
        ),
        random_state=random_state,
    )


def select_features_by_iv_and_corr(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    specials: dict[str, dict[str, list[Any]]],
    bucketing_cfg: dict[str, Any],
    *,
    min_iv: float = 0.02,
    max_corr: float = 0.75,
    random_state: int = 42,
    return_woe: bool = False,
) -> tuple[Any, ...]:
    """Select scorecard features using Information Value (IV) and WoE correlation filtering strictly on train."""
    all_cols = list(X_train.columns)
    bp = _make_bucketing_process(all_cols, specials, bucketing_cfg, random_state)
    X_binned = bp.fit_transform(X_train, y_train)

    iv_scores = compute_iv(X_binned, y_train)
    woe_enc = WOEEncoder(cols=all_cols)
    X_woe = woe_enc.fit_transform(X_binned, y_train)
    corr_matrix = X_woe.corr().abs()

    ranked_cols = sorted(all_cols, key=lambda c: iv_scores.get(c, 0.0), reverse=True)
    selected: list[str] = []
    records: list[dict[str, Any]] = []

    for col in ranked_cols:
        col_iv = float(iv_scores.get(col, 0.0))
        n_unique_bins = int(X_binned[col].nunique())

        if n_unique_bins <= 1:
            records.append({"feature": col, "iv": round(col_iv, 4), "status": "dropped", "reason": "Single bin"})
            continue
        if col_iv < min_iv:
            records.append(
                {"feature": col, "iv": round(col_iv, 4), "status": "dropped", "reason": f"Low IV (< {min_iv})"}
            )
            continue

        high_corr_with = [s for s in selected if corr_matrix.loc[col, s] > max_corr]
        if high_corr_with:
            top_peer = high_corr_with[0]
            corr_val = float(corr_matrix.loc[col, top_peer])
            records.append(
                {
                    "feature": col,
                    "iv": round(col_iv, 4),
                    "status": "dropped",
                    "reason": f"High corr ({corr_val:.2f}) with {top_peer}",
                }
            )
            continue

        selected.append(col)
        records.append({"feature": col, "iv": round(col_iv, 4), "status": "selected", "reason": "Passed IV & corr"})

    if not selected:
        raise ValueError("No features passed IV and correlation selection criteria.")

    if return_woe:
        return selected, pd.DataFrame(records), X_woe
    return selected, pd.DataFrame(records)


def _fit_skorecard_instance(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    features: list[str],
    specials: dict[str, dict[str, list[Any]]],
    bucketing_cfg: dict[str, Any],
    sc_cfg: dict[str, Any],
    random_state: int,
) -> Skorecard:
    bp = _make_bucketing_process(features, specials, bucketing_cfg, random_state)
    model = Skorecard(
        bucketing=bp,
        variables=features,
        calculate_stats=True,
        random_state=random_state,
        lr_kwargs={
            "solver": "lbfgs",
            "C": float(sc_cfg.get("lr_C", 1e6)),
            "max_iter": int(sc_cfg.get("lr_max_iter", 1000)),
        },
    )
    model.fit(X_train[features], y_train)
    return model


def train_champion_scorecard(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    specials: dict[str, dict[str, list[Any]]],
    config: dict[str, Any],
    *,
    prune_suppressors: bool = True,
) -> ChampionScorecard:
    """Train the 2-stage WoE Logistic Regression Champion Scorecard with suppressor pruning & PDO scaling."""
    random_state = int(config["split"]["random_state"])
    bucketing_cfg = config["bucketing"]
    fs_cfg = config["feature_selection"]
    sc_cfg = config["scorecard"]

    selected_features, fs_table, X_woe_all = select_features_by_iv_and_corr(
        X_train,
        y_train,
        specials,
        bucketing_cfg,
        min_iv=float(fs_cfg.get("min_iv", 0.02)),
        max_corr=float(fs_cfg.get("max_corr", 0.75)),
        random_state=random_state,
        return_woe=True,
    )

    # Prune negative WoE coefficients directly on cached univariate WoE matrix (identical math, avoids redundant CP-SAT refits)
    pruned_suppressors: list[str] = []
    if prune_suppressors:
        lr_C = float(sc_cfg.get("lr_C", 1e6))
        lr_max_iter = int(sc_cfg.get("lr_max_iter", 1000))
        while len(selected_features) > 1:
            lr_probe = SklearnLogisticRegression(
                solver="lbfgs", C=lr_C, max_iter=lr_max_iter, random_state=random_state
            )
            lr_probe.fit(X_woe_all[selected_features], y_train)
            coefs = dict(zip(selected_features, lr_probe.coef_[0]))
            neg_feats = {f: c for f, c in coefs.items() if c < 0}
            if not neg_feats:
                break
            worst_feat = min(neg_feats, key=neg_feats.get)
            selected_features = [f for f in selected_features if f != worst_feat]
            pruned_suppressors.append(worst_feat)
            fs_table.loc[fs_table["feature"] == worst_feat, "status"] = "dropped"
            fs_table.loc[fs_table["feature"] == worst_feat, "reason"] = "Negative WoE coef (suppressor)"

    model = _fit_skorecard_instance(X_train, y_train, selected_features, specials, bucketing_cfg, sc_cfg, random_state)

    pdo = float(sc_cfg.get("pdo", 20))
    ref_score = float(sc_cfg.get("ref_score", 600))
    ref_odds = float(sc_cfg.get("ref_odds", 1))

    scp = ScoreCardPoints(model, pdo=int(pdo), ref_score=int(ref_score), ref_odds=int(ref_odds))

    return ChampionScorecard(
        model=model,
        scorecard_points=scp,
        selected_features=selected_features,
        feature_selection_table=fs_table,
        risk_grades=config["risk_grades"],
        pruned_suppressors=pruned_suppressors,
        pdo=pdo,
        ref_score=ref_score,
        ref_odds=ref_odds,
    )


def train_nonneg_constrained_woe_lr(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    specials: dict[str, dict[str, list[Any]]],
    config: dict[str, Any],
) -> NonNegativeWoEScorecard:
    """Fit WoE Logistic Regression on all IV/corr-selected features with beta_j >= 0 bounds via L-BFGS-B."""
    random_state = int(config["split"]["random_state"])
    bucketing_cfg = config["bucketing"]
    fs_cfg = config["feature_selection"]
    features, _ = select_features_by_iv_and_corr(
        X_train,
        y_train,
        specials,
        bucketing_cfg,
        min_iv=float(fs_cfg.get("min_iv", 0.02)),
        max_corr=float(fs_cfg.get("max_corr", 0.75)),
        random_state=random_state,
    )
    bp = _make_bucketing_process(features, specials, bucketing_cfg, random_state)
    X_binned = bp.fit_transform(X_train[features], y_train)
    woe_enc = WOEEncoder(cols=features)
    X_woe = woe_enc.fit_transform(X_binned, y_train)[features].to_numpy(dtype=float)

    n, k = X_woe.shape
    X_design = np.column_stack([np.ones(n), X_woe])
    y_arr = y_train.to_numpy(dtype=float)

    def nll(beta: np.ndarray) -> float:
        return -logistic_log_likelihood(beta, X_design, y_arr, l2_reg=0.0)

    def grad(beta: np.ndarray) -> np.ndarray:
        g, _ = logistic_gradient_and_hessian(beta, X_design, y_arr, l2_reg=0.0)
        return g

    bounds = [(None, None)] + [(0.0, None)] * k
    res = minimize(nll, np.zeros(k + 1), jac=grad, method="L-BFGS-B", bounds=bounds)
    return NonNegativeWoEScorecard(bucketing=bp, encoder=woe_enc, features=features, beta=res.x)


def train_baseline_logistic(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    special_values: list[int] | None = None,
    penalty: str = "l2",
    C: float = 1.0,
    random_state: int = 42,
) -> Pipeline:
    """Train a raw-feature Logistic Regression with separate per-special-code indicators (-9, -8, -7)."""
    spec_tuple = tuple(special_values or [-9, -8, -7])
    solver = "liblinear" if penalty == "l1" else "lbfgs"
    pipe = Pipeline(
        [
            ("special_indicators", SpecialCodeIndicatorTransformer(special_values=spec_tuple)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                SklearnLogisticRegression(
                    penalty=penalty, C=C, solver=solver, max_iter=2000, random_state=random_state
                ),
            ),
        ]
    )
    pipe.fit(X_train, y_train)
    return pipe


def tune_regularized_logistic(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    penalty: str = "l1",
    special_values: list[int] | None = None,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[Pipeline, float, float]:
    """Select C for L1 or L2 raw-feature Logistic Regression strictly via Stratified CV inside X_train."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    c_grid = [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]
    best_c, best_auc = 1.0, -1.0
    for c_val in c_grid:
        fold_aucs = []
        for tr_idx, va_idx in cv.split(X_train, y_train):
            m = train_baseline_logistic(
                X_train.iloc[tr_idx],
                y_train.iloc[tr_idx],
                special_values=special_values,
                penalty=penalty,
                C=c_val,
                random_state=random_state,
            )
            preds = m.predict_proba(X_train.iloc[va_idx])[:, 1]
            fold_aucs.append(roc_auc_score(y_train.iloc[va_idx], preds))
        mean_auc = float(np.mean(fold_aucs))
        if mean_auc > best_auc:
            best_auc, best_c = mean_auc, c_val

    final_model = train_baseline_logistic(
        X_train, y_train, special_values=special_values, penalty=penalty, C=best_c, random_state=random_state
    )
    return final_model, best_c, round(best_auc, 4)


def tune_and_train_lightgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_trials: int = 15,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[lgb.LGBMClassifier, dict[str, Any], float]:
    """Tune LightGBM strictly via Stratified K-Fold CV inside X_train with subsample_freq=1 (active bagging)."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    def objective(trial: optuna.Trial) -> float:
        subsample = trial.suggest_float("subsample", 0.7, 1.0)
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 350),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 7, 31),
            "max_depth": trial.suggest_int("max_depth", 3, 6),
            "min_child_samples": trial.suggest_int("min_child_samples", 30, 120),
            "subsample": subsample,
            "subsample_freq": 1 if subsample < 1.0 else 0,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 15.0, log=True),
            "random_state": random_state,
            "verbose": -1,
            "n_jobs": -1,
        }
        fold_aucs = []
        for tr_idx, va_idx in cv.split(X_train, y_train):
            clf = lgb.LGBMClassifier(**params)
            clf.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            preds = clf.predict_proba(X_train.iloc[va_idx])[:, 1]
            fold_aucs.append(roc_auc_score(y_train.iloc[va_idx], preds))
        return float(np.mean(fold_aucs))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_sub = float(study.best_params["subsample"])
    best_params = {
        **study.best_params,
        "subsample_freq": 1 if best_sub < 1.0 else 0,
        "random_state": random_state,
        "verbose": -1,
        "n_jobs": -1,
    }
    final_model = lgb.LGBMClassifier(**best_params)
    final_model.fit(X_train, y_train)
    return final_model, best_params, round(float(study.best_value), 4)


def tune_and_train_xgboost(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    *,
    n_trials: int = 15,
    cv_splits: int = 5,
    random_state: int = 42,
) -> tuple[xgb.XGBClassifier, dict[str, Any], float]:
    """Tune XGBoost strictly via Stratified K-Fold CV inside X_train (zero val/test leakage)."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 80, 350),
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.12, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "min_child_weight": trial.suggest_float("min_child_weight", 5.0, 40.0),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-2, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 15.0, log=True),
            "eval_metric": "logloss",
            "random_state": random_state,
            "n_jobs": -1,
        }
        fold_aucs = []
        for tr_idx, va_idx in cv.split(X_train, y_train):
            clf = xgb.XGBClassifier(**params)
            clf.fit(X_train.iloc[tr_idx], y_train.iloc[tr_idx])
            preds = clf.predict_proba(X_train.iloc[va_idx])[:, 1]
            fold_aucs.append(roc_auc_score(y_train.iloc[va_idx], preds))
        return float(np.mean(fold_aucs))

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = {**study.best_params, "eval_metric": "logloss", "random_state": random_state, "n_jobs": -1}
    final_model = xgb.XGBClassifier(**best_params)
    final_model.fit(X_train, y_train)
    return final_model, best_params, round(float(study.best_value), 4)


def train_challenger_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    random_state: int = 42,
) -> lgb.LGBMClassifier:
    """Fast regularized LightGBM challenger with active bagging (subsample_freq=1)."""
    clf = lgb.LGBMClassifier(
        n_estimators=200,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=random_state,
        verbose=-1,
    )
    clf.fit(X_train, y_train)
    return clf


def compute_permutation_importance_table(
    estimator: Any,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute ROC-AUC permutation importance strictly on the validation set (zero test leakage)."""
    res = permutation_importance(
        estimator,
        X_val,
        y_val,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=-1,
    )
    return (
        pd.DataFrame(
            {
                "feature": list(X_val.columns),
                "auc_drop_mean": np.round(res.importances_mean, 5),
                "auc_drop_std": np.round(res.importances_std, 5),
            }
        )
        .sort_values("auc_drop_mean", ascending=False)
        .reset_index(drop=True)
    )


def run_ablation_study(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    specials: dict[str, dict[str, list[Any]]],
    config: dict[str, Any],
) -> pd.DataFrame:
    """Evaluate Scorecard validation performance under systematic feature-group ablations."""
    scenarios: list[tuple[str, list[str], bool]] = [
        ("Full WoE Scorecard (Champion)", [], True),
        ("Drop ExternalRiskEstimate (Composite Bureau Score)", ["ExternalRiskEstimate"], True),
        (
            "Drop Utilization Features",
            ["NetFractionRevolvingBurden", "NetFractionInstallBurden", "NumBank2NatlTradesWHighUtilization"],
            True,
        ),
        (
            "Drop Delinquency Features",
            [
                "PercentTradesNeverDelq",
                "MSinceMostRecentDelq",
                "MaxDelq2PublicRecLast12M",
                "NumTrades60Ever2DerogPubRec",
                "NumTrades90Ever2DerogPubRec",
            ],
            True,
        ),
        ("No Special-Code Isolation (-9/-8/-7)", [], False),
    ]

    rows = []
    base_auc: float | None = None
    for name, drop_cols, use_specials in scenarios:
        keep_cols = [c for c in X_train.columns if c not in drop_cols]
        scen_specials = {k: v for k, v in specials.items() if k in keep_cols} if use_specials else {}
        champ = train_champion_scorecard(X_train[keep_cols], y_train, scen_specials, config, prune_suppressors=True)
        val_prob = champ.predict_proba(X_val[keep_cols])
        m = compute_classification_metrics(y_val, val_prob)
        if base_auc is None:
            base_auc = m["roc_auc"]
        rows.append(
            {
                "scenario": name,
                "n_features_final": len(champ.selected_features),
                "val_roc_auc": m["roc_auc"],
                "val_gini": m["gini"],
                "val_ks": m["ks"],
                "val_brier": m["brier_score"],
                "auc_delta_vs_full": round(m["roc_auc"] - base_auc, 4),
            }
        )
    return pd.DataFrame(rows)


def compute_learning_curve_table(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    special_codes: dict[str, list[Any]] | None,
    config: dict[str, Any],
    *,
    fractions: tuple[float, ...] = (0.2, 0.4, 0.6, 0.8, 1.0),
) -> pd.DataFrame:
    """Measure bias-variance trade-off across training sizes for Champion Scorecard vs LightGBM."""
    from credit_scorecard.data import build_specials_dict

    rs = int(config["split"]["random_state"])
    rng = np.random.default_rng(rs)
    rows = []
    for frac in fractions:
        if frac < 1.0:
            pos = np.where(y_train.to_numpy() == 1)[0]
            neg = np.where(y_train.to_numpy() == 0)[0]
            idx = np.concatenate(
                [
                    rng.choice(pos, size=max(50, int(len(pos) * frac)), replace=False),
                    rng.choice(neg, size=max(50, int(len(neg) * frac)), replace=False),
                ]
            )
            X_sub = X_train.iloc[idx].reset_index(drop=True)
            y_sub = y_train.iloc[idx].reset_index(drop=True)
        else:
            X_sub, y_sub = X_train, y_train

        spec_sub = build_specials_dict(X_sub, special_codes)
        sc = train_champion_scorecard(X_sub, y_sub, spec_sub, config, prune_suppressors=True)
        lgbm = train_challenger_lgbm(X_sub, y_sub, X_val, y_val, random_state=rs)

        rows.append(
            {
                "train_fraction": frac,
                "n_train": len(X_sub),
                "scorecard_train_auc": round(float(roc_auc_score(y_sub, sc.predict_proba(X_sub))), 4),
                "scorecard_val_auc": round(float(roc_auc_score(y_val, sc.predict_proba(X_val))), 4),
                "lgbm_train_auc": round(float(roc_auc_score(y_sub, lgbm.predict_proba(X_sub)[:, 1])), 4),
                "lgbm_val_auc": round(float(roc_auc_score(y_val, lgbm.predict_proba(X_val)[:, 1])), 4),
            }
        )
    return pd.DataFrame(rows)
