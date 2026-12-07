"""CLI entry point for reproducible Credit Risk Scorecard training, benchmarking, and validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from credit_scorecard.data import build_specials_dict, load_dataset, split_dataset, summarize_data_quality
from credit_scorecard.decisioning import (
    audit_fairness_and_segment_parity,
    compare_pd_calibrators,
    cost_sensitive_cutoff_analysis,
    run_macro_stress_testing,
)
from credit_scorecard.metrics import (
    compute_calibration_table,
    compute_classification_metrics,
    compute_cutoff_table,
    compute_psi_score,
    psi_status,
)
from credit_scorecard.modeling import (
    train_baseline_logistic,
    train_champion_scorecard,
    tune_and_train_lightgbm,
    tune_and_train_xgboost,
)
from credit_scorecard.reporting import generate_diagnostic_plots, write_validation_report
from credit_scorecard.statistics import (
    bootstrap_metric_cis,
    compute_vif_table,
    fit_statsmodels_logit_diagnostics,
)
from skorecard.reporting import psi as compute_feature_psi


def run_training_pipeline(config_path: str | Path) -> dict[str, Any]:
    """Execute end-to-end 4-model benchmarking, statistical diagnostics, decisioning, and quality gates."""
    cfg_file = Path(config_path)
    with cfg_file.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_dir = Path(config.get("output_dir", "artifacts"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & stratified 60/20/20 split (Train CV -> Val Calibration -> Locked Test)
    ds_cfg = config["dataset"]
    X, y = load_dataset(
        ds_cfg["path"],
        ds_cfg["target_col"],
        invert_target=bool(ds_cfg.get("invert_target", False)),
    )
    data_summary = summarize_data_quality(X, y, ds_cfg.get("special_codes"))

    split_cfg = config["split"]
    random_state = int(split_cfg.get("random_state", 42))
    split = split_dataset(
        X,
        y,
        val_size=float(split_cfg.get("val_size", 0.20)),
        test_size=float(split_cfg.get("test_size", 0.20)),
        random_state=random_state,
    )
    specials = build_specials_dict(split.X_train, ds_cfg.get("special_codes"))
    flat_specials = [v for vals in (ds_cfg.get("special_codes") or {}).values() for v in vals]

    # 2. Train 4-model Champion-Challenger suite strictly on X_train
    tuning_cfg = config.get("tuning", {})
    n_trials = int(tuning_cfg.get("optuna_trials", 10))
    cv_splits = int(tuning_cfg.get("cv_splits", 5))

    baseline_lr = train_baseline_logistic(
        split.X_train, split.y_train, special_values=flat_specials, random_state=random_state
    )
    champion = train_champion_scorecard(split.X_train, split.y_train, specials, config, prune_suppressors=True)
    challenger_xgb, _, _ = tune_and_train_xgboost(
        split.X_train, split.y_train, n_trials=n_trials, cv_splits=cv_splits, random_state=random_state
    )
    challenger_lgb, _, _ = tune_and_train_lightgbm(
        split.X_train, split.y_train, n_trials=n_trials, cv_splits=cv_splits, random_state=random_state
    )

    # 3. Evaluate all 4 models on Train / Validation / Locked Test
    models_preds = {
        "Baseline (Raw Logistic)": (
            baseline_lr.predict_proba(split.X_train)[:, 1],
            baseline_lr.predict_proba(split.X_val)[:, 1],
            baseline_lr.predict_proba(split.X_test)[:, 1],
        ),
        "Champion (WoE Scorecard)": (
            champion.predict_proba(split.X_train),
            champion.predict_proba(split.X_val),
            champion.predict_proba(split.X_test),
        ),
        "Challenger (XGBoost Optuna)": (
            challenger_xgb.predict_proba(split.X_train)[:, 1],
            challenger_xgb.predict_proba(split.X_val)[:, 1],
            challenger_xgb.predict_proba(split.X_test)[:, 1],
        ),
        "Challenger (LightGBM Optuna)": (
            challenger_lgb.predict_proba(split.X_train)[:, 1],
            challenger_lgb.predict_proba(split.X_val)[:, 1],
            challenger_lgb.predict_proba(split.X_test)[:, 1],
        ),
    }

    benchmark_rows = []
    for name, (p_tr, p_va, p_te) in models_preds.items():
        m_tr = compute_classification_metrics(split.y_train, p_tr)
        m_va = compute_classification_metrics(split.y_val, p_va)
        m_te = compute_classification_metrics(split.y_test, p_te)
        gap = round(m_tr["roc_auc"] - m_te["roc_auc"], 4)
        for split_label, m in [("Train", m_tr), ("Validation", m_va), ("Test", m_te)]:
            benchmark_rows.append(
                {"model": name, "split": split_label, **m, "overfit_gap_auc": gap if split_label == "Test" else ""}
            )
    benchmark_df = pd.DataFrame(benchmark_rows)

    champ_prob_val = models_preds["Champion (WoE Scorecard)"][1]
    champ_prob_test = models_preds["Champion (WoE Scorecard)"][2]
    chall_prob_test = models_preds["Challenger (LightGBM Optuna)"][2]

    # 4. Statistical diagnostics (VIF, Statsmodels MLE, Bootstrap 95% CIs)
    X_train_woe = champion.woe_transform(split.X_train)
    vif_df = compute_vif_table(X_train_woe)
    logit_diag = fit_statsmodels_logit_diagnostics(X_train_woe, split.y_train)
    bootstrap_ci_df = bootstrap_metric_cis(split.y_test, champ_prob_test, n_bootstrap=200, random_state=random_state)

    # 5. Stability (PSI), Calibration, Cost-Sensitive Cutoff, Stress Testing & Fairness Audit
    champ_scores_train = champion.score(split.X_train)
    champ_scores_test = champion.score(split.X_test)
    score_psi = compute_psi_score(champ_scores_train, champ_scores_test)

    X_train_bins = champion.model.bucket_transform(split.X_train[champion.selected_features])
    X_test_bins = champion.model.bucket_transform(split.X_test[champion.selected_features])
    feat_psi_map = compute_feature_psi(X_train_bins, X_test_bins, digits=4)
    feature_psi_df = pd.DataFrame(
        [{"feature": k, "psi": v, "status": psi_status(v)} for k, v in feat_psi_map.items()]
    ).sort_values("psi", ascending=False)

    calibration_df = compute_calibration_table(split.y_test, champ_prob_test, champ_scores_test)
    calibrator_df, _ = compare_pd_calibrators(split.y_val, champ_prob_val, split.y_test, champ_prob_test)

    biz_cfg = config.get("business", {})
    ead = float(biz_cfg.get("ead_usd", 10_000.0))
    lgd = float(biz_cfg.get("lgd", 0.45))
    margin = float(biz_cfg.get("profit_margin_good", 0.12))
    cutoff = int(biz_cfg.get("approval_cutoff", 610))

    cutoff_df = compute_cutoff_table(split.y_test, champ_scores_test)
    cost_cutoff_df = cost_sensitive_cutoff_analysis(
        split.y_test, champ_prob_test, champ_scores_test, ead=ead, lgd=lgd, profit_margin_good=margin
    )
    stress_df = run_macro_stress_testing(champion, split.X_test, approval_cutoff=cutoff, ead=ead, base_lgd=lgd)
    fairness_audit = audit_fairness_and_segment_parity(champion, split.X_test, split.y_test, approval_cutoff=cutoff)
    sample_decisions_df = champion.score_details(split.X_test.head(8)).reset_index(drop=True)

    # 6. Export Governance Artifacts
    champion.model.bucketing_.save_yml(str(output_dir / "buckets.yml"))
    scorecard_points_df = champion.scorecard_points.get_scorecard_points().copy()
    scorecard_points_df["woe"] = scorecard_points_df["woe"].round(4)
    scorecard_points_df["coef"] = scorecard_points_df["coef"].round(4)
    scorecard_points_df.to_csv(output_dir / "scorecard_points.csv", index=False)

    # 7. Quality Gates
    test_champ_metrics = compute_classification_metrics(split.y_test, champ_prob_test)
    gates_cfg = config.get("quality_gates", {})
    min_auc = float(gates_cfg.get("min_test_auc", 0.70))
    min_ks = float(gates_cfg.get("min_test_ks", 0.25))
    max_psi = float(gates_cfg.get("max_score_psi", 0.25))

    quality_gate_results = [
        {
            "gate": "Champion Test ROC-AUC",
            "actual": test_champ_metrics["roc_auc"],
            "threshold": f">= {min_auc}",
            "passed": test_champ_metrics["roc_auc"] >= min_auc,
        },
        {
            "gate": "Champion Test KS Statistic",
            "actual": test_champ_metrics["ks"],
            "threshold": f">= {min_ks}",
            "passed": test_champ_metrics["ks"] >= min_ks,
        },
        {
            "gate": "Master Scale Score PSI (Train vs Test)",
            "actual": score_psi["psi"],
            "threshold": f"< {max_psi}",
            "passed": score_psi["psi"] < max_psi,
        },
        {
            "gate": "Zero Negative WoE Coefficients (No Suppressors)",
            "actual": int((champion.model.coef_[0] < 0).sum()),
            "threshold": "== 0",
            "passed": bool((champion.model.coef_[0] >= 0).all()),
        },
    ]

    # 8. Plots & Validation Report
    generate_diagnostic_plots(
        y_test=split.y_test,
        champ_prob_test=champ_prob_test,
        chall_prob_test=chall_prob_test,
        champ_scores_train=champ_scores_train,
        champ_scores_test=champ_scores_test,
        calibration_df=calibration_df,
        plots_dir=output_dir / "plots",
    )
    report_path = write_validation_report(
        output_dir=output_dir,
        data_summary=data_summary,
        feature_selection_table=champion.feature_selection_table,
        regression_stats=champion.model.get_stats(),
        benchmark_df=benchmark_df,
        score_psi=score_psi,
        feature_psi_df=feature_psi_df,
        calibration_df=calibration_df,
        cutoff_df=cutoff_df,
        scorecard_points_df=scorecard_points_df,
        sample_decisions_df=sample_decisions_df,
        quality_gate_results=quality_gate_results,
        vif_df=vif_df,
        logit_diag=logit_diag,
        bootstrap_ci_df=bootstrap_ci_df,
        calibrator_df=calibrator_df,
        cost_cutoff_df=cost_cutoff_df,
        stress_df=stress_df,
        fairness_audit=fairness_audit,
    )

    return {
        "report_path": str(report_path),
        "test_metrics": test_champ_metrics,
        "score_psi": score_psi,
        "quality_gates": quality_gate_results,
        "all_passed": all(g["passed"] for g in quality_gate_results),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Credit Risk Scorecard Training & Validation CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Run end-to-end training, benchmarking, and validation")
    train_parser.add_argument(
        "--config",
        type=str,
        default="configs/scorecard_config.yaml",
        help="Path to YAML configuration file",
    )

    args = parser.parse_args(argv)
    if args.command == "train":
        result = run_training_pipeline(args.config)
        print(f"Validation report written to: {result['report_path']}")
        print(f"Champion Test Metrics: {result['test_metrics']}")
        print(f"Score PSI: {result['score_psi']}")
        for gate in result["quality_gates"]:
            status = "PASS" if gate["passed"] else "FAIL"
            print(f"  [{status}] {gate['gate']}: {gate['actual']} (expected {gate['threshold']})")
        return 0 if result["all_passed"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
