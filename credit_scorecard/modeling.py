"""Champion Scorecard (WoE + Logistic Regression + PDO) and Challenger (LightGBM) modeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from category_encoders.woe import WOEEncoder
from sklearn.pipeline import make_pipeline

from skorecard import Skorecard
from skorecard.bucketers import DecisionTreeBucketer, OptimalBucketer
from skorecard.pipeline import BucketingProcess
from skorecard.reporting import iv as compute_iv
from skorecard.rescale import ScoreCardPoints


@dataclass
class ChampionScorecard:
    """Bundled Champion Scorecard with PDO point scaling, risk grades, and reason codes."""

    model: Skorecard
    scorecard_points: ScoreCardPoints
    selected_features: list[str]
    feature_selection_table: pd.DataFrame
    risk_grades: list[dict[str, Any]]

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return predicted Probability of Default (class 1)."""
        return self.model.predict_proba(X[self.selected_features])[:, 1]

    def score_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Return per-feature scorecard points."""
        return self.scorecard_points.transform(X[self.selected_features])

    def score(self, X: pd.DataFrame) -> pd.Series:
        """Return total Master Scale credit score for each row."""
        return self.score_features(X).sum(axis=1).astype(int)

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
        total_scores = feat_pts.sum(axis=1).astype(int)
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
        """Generate top-k adverse Reason Codes per applicant based on point deficit vs max achievable points."""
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
                random_state=random_state,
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
) -> tuple[list[str], pd.DataFrame]:
    """Select scorecard features using Information Value (IV) and WoE correlation filtering."""
    all_cols = list(X_train.columns)
    bp = _make_bucketing_process(all_cols, specials, bucketing_cfg, random_state)
    X_binned = bp.fit_transform(X_train, y_train)

    iv_scores = compute_iv(X_binned, y_train)
    woe_enc = WOEEncoder(cols=all_cols)
    X_woe = woe_enc.fit_transform(X_binned, y_train)
    corr_matrix = X_woe.corr().abs()

    # Rank features by IV descending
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

        # Check collinearity against already-selected higher-IV features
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

    return selected, pd.DataFrame(records)


def train_champion_scorecard(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    specials: dict[str, dict[str, list[Any]]],
    config: dict[str, Any],
) -> ChampionScorecard:
    """Train the 2-stage WoE Logistic Regression Champion Scorecard with PDO scaling."""
    random_state = int(config["split"]["random_state"])
    bucketing_cfg = config["bucketing"]
    fs_cfg = config["feature_selection"]
    sc_cfg = config["scorecard"]

    selected_features, fs_table = select_features_by_iv_and_corr(
        X_train,
        y_train,
        specials,
        bucketing_cfg,
        min_iv=float(fs_cfg.get("min_iv", 0.02)),
        max_corr=float(fs_cfg.get("max_corr", 0.75)),
        random_state=random_state,
    )

    bp = _make_bucketing_process(selected_features, specials, bucketing_cfg, random_state)
    model = Skorecard(
        bucketing=bp,
        variables=selected_features,
        calculate_stats=True,
        random_state=random_state,
        lr_kwargs={
            "solver": "lbfgs",
            "C": float(sc_cfg.get("lr_C", 1e6)),
            "max_iter": int(sc_cfg.get("lr_max_iter", 1000)),
        },
    )
    model.fit(X_train[selected_features], y_train)

    scp = ScoreCardPoints(
        model,
        pdo=int(sc_cfg.get("pdo", 20)),
        ref_score=int(sc_cfg.get("ref_score", 600)),
        ref_odds=int(sc_cfg.get("ref_odds", 50)),
    )

    return ChampionScorecard(
        model=model,
        scorecard_points=scp,
        selected_features=selected_features,
        feature_selection_table=fs_table,
        risk_grades=config["risk_grades"],
    )


def train_challenger_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    random_state: int = 42,
) -> lgb.LGBMClassifier:
    """Train a regularized LightGBM Challenger model for benchmark comparison."""
    clf = lgb.LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        num_leaves=15,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=random_state,
        verbose=-1,
    )
    clf.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    return clf
