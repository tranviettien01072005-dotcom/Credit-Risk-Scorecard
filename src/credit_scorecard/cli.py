"""CLI entry point for reproducible 6-model Credit Risk Scorecard training, statistical validation & decisioning."""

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
    compare_models_economic_value,
    compare_pd_calibrators,
    cost_sensitive_cutoff_analysis,
    evaluate_pd_prior_correction_scenarios,
    run_feature_sensitivity_testing,
    select_optimal_cutoff_on_val,
    validate_risk_grades_with_ci,
)
from credit_scorecard.explainability import verify_shap_additivity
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
    train_nonneg_constrained_woe_lr,
    tune_and_train_lightgbm,
    tune_and_train_xgboost,
    tune_regularized_logistic,
)
from credit_scorecard.reporting import generate_diagnostic_plots, write_validation_report
from credit_scorecard.statistics import (
    bootstrap_metric_cis,
    compare_models_statistically,
    compute_vif_table,
    fit_statsmodels_logit_diagnostics,
)
from skorecard.reporting import psi as compute_feature_psi


def run_training_pipeline(config_path: str | Path) -> dict[str, Any]:
    """Execute end-to-end 6-model benchmarking, statistical inference, decisioning, and quality gates."""
    cfg_file = Path(config_path)
    with cfg_file.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_dir = Path(config.get("output_dir", "artifacts"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & stratified 60/20/20 split (Train CV -> Val Calibration/Cutoff -> Test Benchmark)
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

    # 2. Train 6-model Champion-Challenger suite strictly on X_train
    tuning_cfg = config.get("tuning", {})
    n_trials = int(tuning_cfg.get("optuna_trials", 15))
    cv_splits = int(tuning_cfg.get("cv_splits", 5))
    n_bootstrap = int(tuning_cfg.get("bootstrap_resamples", 2000))

    raw_l2_lr = train_baseline_logistic(
        split.X_train, split.y_train, special_values=flat_specials, penalty="l2", C=1.0, random_state=random_state
    )
    l1_lr, _, _ = tune_regularized_logistic(
        split.X_train,
        split.y_train,
        penalty="l1",
        special_values=flat_specials,
        cv_splits=cv_splits,
        random_state=random_state,
    )
    champion = train_champion_scorecard(split.X_train, split.y_train, specials, config, prune_suppressors=True)
    nonneg_woe = train_nonneg_constrained_woe_lr(split.X_train, split.y_train, specials, config)
    challenger_xgb, _, _ = tune_and_train_xgboost(
        split.X_train, split.y_train, n_trials=n_trials, cv_splits=cv_splits, random_state=random_state
    )
    challenger_lgb, _, _ = tune_and_train_lightgbm(
        split.X_train, split.y_train, n_trials=n_trials, cv_splits=cv_splits, random_state=random_state
    )

    # 3. Evaluate all 6 models across Train / Validation / Test
    models_preds = {
        "Baseline Raw LR (L2 + Specials)": (
            raw_l2_lr.predict_proba(split.X_train)[:, 1],
            raw_l2_lr.predict_proba(split.X_val)[:, 1],
            raw_l2_lr.predict_proba(split.X_test)[:, 1],
        ),
        "Raw LR (L1 CV + Specials)": (
            l1_lr.predict_proba(split.X_train)[:, 1],
            l1_lr.predict_proba(split.X_val)[:, 1],
            l1_lr.predict_proba(split.X_test)[:, 1],
        ),
        "Champion WoE Scorecard (Pruned)": (
            champion.predict_proba(split.X_train),
            champion.predict_proba(split.X_val),
            champion.predict_proba(split.X_test),
        ),
        "WoE LR (Non-Negative Constrained)": (
            nonneg_woe.predict_proba(split.X_train)[:, 1],
            nonneg_woe.predict_proba(split.X_val)[:, 1],
            nonneg_woe.predict_proba(split.X_test)[:, 1],
        ),
        "Challenger XGBoost (Optuna CV)": (
            challenger_xgb.predict_proba(split.X_train)[:, 1],
            challenger_xgb.predict_proba(split.X_val)[:, 1],
            challenger_xgb.predict_proba(split.X_test)[:, 1],
        ),
        "Challenger LightGBM (Optuna CV)": (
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

    champ_prob_val = models_preds["Champion WoE Scorecard (Pruned)"][1]
    champ_prob_test = models_preds["Champion WoE Scorecard (Pruned)"][2]
    chall_prob_test = models_preds["Challenger LightGBM (Optuna CV)"][2]

    # 4. Statistical diagnostics, Paired DeLong & Bootstrap (B=2000)
    X_train_woe = champion.woe_transform(split.X_train)
    vif_df = compute_vif_table(X_train_woe)
    logit_diag = fit_statsmodels_logit_diagnostics(X_train_woe, split.y_train)
    bootstrap_ci_df = bootstrap_metric_cis(
        split.y_test, champ_prob_test, n_bootstrap=n_bootstrap, random_state=random_state
    )
    paired_tests_df = compare_models_statistically(
        split.y_test,
        champ_prob_test,
        {k: v[2] for k, v in models_preds.items() if k != "Champion WoE Scorecard (Pruned)"},
        n_bootstrap=n_bootstrap,
        random_state=random_state,
    )

    # 5. Stability (PSI), Calibration, Val-Locked Cutoff Optimization, Sensitivity & Fairness Audit
    champ_scores_train = champion.score(split.X_train)
    champ_scores_val = champion.score(split.X_val)
    champ_scores_test = champion.score(split.X_test)
    score_psi = compute_psi_score(champ_scores_train, champ_scores_test)
    rounding_summary = champion.rounding_error_summary(split.X_test)
    shap_audit = verify_shap_additivity(champion, challenger_lgb, split.X_train, split.X_test)

    X_train_bins = champion.model.bucket_transform(split.X_train[champion.selected_features])
    X_test_bins = champion.model.bucket_transform(split.X_test[champion.selected_features])
    feat_psi_map = compute_feature_psi(X_train_bins, X_test_bins, digits=4)
    feature_psi_df = pd.DataFrame(
        [{"feature": k, "psi": v, "status": psi_status(v)} for k, v in feat_psi_map.items()]
    ).sort_values("psi", ascending=False)

    calibration_df = compute_calibration_table(split.y_test, champ_prob_test, champ_scores_test)
    calibrator_df, _ = compare_pd_calibrators(split.y_val, champ_prob_val, split.y_test, champ_prob_test)
    risk_grade_ci_df = validate_risk_grades_with_ci(champion, split.X_test, split.y_test)

    biz_cfg = config.get("business", {})
    ead = float(biz_cfg.get("ead_usd", 10_000.0))
    lgd = float(biz_cfg.get("lgd", 0.45))
    margin = float(biz_cfg.get("profit_margin_good", 0.12))

    # Select optimal cutoff strictly on Validation (never tuned on Test)
    val_cutoff_info = select_optimal_cutoff_on_val(
        split.y_val, champ_prob_val, champ_scores_val, ead=ead, lgd=lgd, profit_margin_good=margin
    )
    cfg_cutoff = biz_cfg.get("approval_cutoff", "auto")
    active_cutoff = val_cutoff_info["cutoff_score"] if cfg_cutoff == "auto" else float(cfg_cutoff)

    cutoff_df = compute_cutoff_table(split.y_test, champ_scores_test)
    cost_cutoff_df = cost_sensitive_cutoff_analysis(
        split.y_test, champ_prob_test, champ_scores_test, ead=ead, lgd=lgd, profit_margin_good=margin
    )
    economic_comparison_df = compare_models_economic_value(
        split.y_val,
        split.y_test,
        {k: (v[1], v[2]) for k, v in models_preds.items()},
        ead=ead,
        lgd=lgd,
        profit_margin_good=margin,
        pdo=champion.pdo,
        ref_score=champion.ref_score,
        ref_odds=champion.ref_odds,
    )
    prior_correction_df = evaluate_pd_prior_correction_scenarios(
        champ_prob_test, sample_prior=float(split.y_train.mean()), ead=ead, lgd=lgd, profit_margin_good=margin
    )
    stress_df = run_feature_sensitivity_testing(
        champion, split.X_test, approval_cutoff=active_cutoff, ead=ead, base_lgd=lgd
    )
    fairness_audit = audit_fairness_and_segment_parity(
        champion, split.X_test, split.y_test, approval_cutoff=active_cutoff
    )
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
    min_auc = float(gates_cfg.get("min_test_auc", 0.74))
    min_ks = float(gates_cfg.get("min_test_ks", 0.35))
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
        {
            "gate": "SHAP Additivity Exactness (Champion & Challenger)",
            "actual": bool(shap_audit["champion_additive_exact"] and shap_audit["challenger_additive_exact"]),
            "threshold": "== True",
            "passed": bool(shap_audit["champion_additive_exact"] and shap_audit["challenger_additive_exact"]),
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
        paired_tests_df=paired_tests_df,
        calibrator_df=calibrator_df,
        cost_cutoff_df=cost_cutoff_df,
        economic_comparison_df=economic_comparison_df,
        prior_correction_df=prior_correction_df,
        risk_grade_ci_df=risk_grade_ci_df,
        stress_df=stress_df,
        fairness_audit=fairness_audit,
        rounding_summary=rounding_summary,
        shap_audit=shap_audit,
        selected_cutoff_info=val_cutoff_info,
    )

    return {
        "report_path": str(report_path),
        "test_metrics": test_champ_metrics,
        "score_psi": score_psi,
        "selected_cutoff": active_cutoff,
        "quality_gates": quality_gate_results,
        "all_passed": all(g["passed"] for g in quality_gate_results),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(description="Credit Risk Scorecard Training & Scientific Validation CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Run end-to-end 6-model benchmark & validation")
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
        print(f"Val-Selected Approval Cutoff: {result['selected_cutoff']}")
        print(f"Champion Test Metrics: {result['test_metrics']}")
        print(f"Score PSI: {result['score_psi']}")
        for gate in result["quality_gates"]:
            status = "PASS" if gate["passed"] else "FAIL"
            print(f"  [{status}] {gate['gate']}: {gate['actual']} (expected {gate['threshold']})")
        return 0 if result["all_passed"] else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
