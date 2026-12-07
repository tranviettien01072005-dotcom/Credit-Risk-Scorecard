"""CLI entry point for reproducible Credit Risk Scorecard training and validation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from credit_scorecard.data import build_specials_dict, load_dataset, split_dataset, summarize_data_quality
from credit_scorecard.metrics import (
    compute_calibration_table,
    compute_classification_metrics,
    compute_cutoff_table,
    compute_psi_score,
    psi_status,
)
from credit_scorecard.modeling import train_challenger_lgbm, train_champion_scorecard
from credit_scorecard.reporting import generate_diagnostic_plots, write_validation_report
from skorecard.reporting import psi as compute_feature_psi


def run_training_pipeline(config_path: str | Path) -> dict[str, Any]:
    """Execute end-to-end training, benchmarking, governance export, and quality gate verification."""
    cfg_file = Path(config_path)
    with cfg_file.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    output_dir = Path(config.get("output_dir", "artifacts"))
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load & split data
    ds_cfg = config["dataset"]
    X, y = load_dataset(
        ds_cfg["path"],
        ds_cfg["target_col"],
        invert_target=bool(ds_cfg.get("invert_target", False)),
    )
    data_summary = summarize_data_quality(X, y, ds_cfg.get("special_codes"))

    split_cfg = config["split"]
    split = split_dataset(
        X,
        y,
        val_size=float(split_cfg.get("val_size", 0.20)),
        test_size=float(split_cfg.get("test_size", 0.20)),
        random_state=int(split_cfg.get("random_state", 42)),
    )
    specials = build_specials_dict(split.X_train, ds_cfg.get("special_codes"))

    # 2. Train Champion Scorecard & Challenger LightGBM
    champion = train_champion_scorecard(split.X_train, split.y_train, specials, config)
    challenger = train_challenger_lgbm(
        split.X_train,
        split.y_train,
        split.X_val,
        split.y_val,
        random_state=int(split_cfg.get("random_state", 42)),
    )

    # 3. Evaluate on Train / Val / Test
    champ_prob_train = champion.predict_proba(split.X_train)
    champ_prob_val = champion.predict_proba(split.X_val)
    champ_prob_test = champion.predict_proba(split.X_test)

    chall_prob_train = challenger.predict_proba(split.X_train)[:, 1]
    chall_prob_val = challenger.predict_proba(split.X_val)[:, 1]
    chall_prob_test = challenger.predict_proba(split.X_test)[:, 1]

    benchmark_rows = [
        {
            "model": "Champion (Scorecard)",
            "split": "Train",
            **compute_classification_metrics(split.y_train, champ_prob_train),
        },
        {
            "model": "Champion (Scorecard)",
            "split": "Validation",
            **compute_classification_metrics(split.y_val, champ_prob_val),
        },
        {
            "model": "Champion (Scorecard)",
            "split": "Test",
            **compute_classification_metrics(split.y_test, champ_prob_test),
        },
        {
            "model": "Challenger (LightGBM)",
            "split": "Train",
            **compute_classification_metrics(split.y_train, chall_prob_train),
        },
        {
            "model": "Challenger (LightGBM)",
            "split": "Validation",
            **compute_classification_metrics(split.y_val, chall_prob_val),
        },
        {
            "model": "Challenger (LightGBM)",
            "split": "Test",
            **compute_classification_metrics(split.y_test, chall_prob_test),
        },
    ]
    benchmark_df = pd.DataFrame(benchmark_rows)

    # 4. Stability (PSI), Calibration, Cutoff & Reason Codes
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
    cutoff_df = compute_cutoff_table(split.y_test, champ_scores_test)
    sample_decisions_df = champion.score_details(split.X_test.head(8)).reset_index(drop=True)

    # 5. Export Governance Artifacts
    champion.model.bucketing_.save_yml(str(output_dir / "buckets.yml"))
    scorecard_points_df = champion.scorecard_points.get_scorecard_points().copy()
    scorecard_points_df["woe"] = scorecard_points_df["woe"].round(4)
    scorecard_points_df["coef"] = scorecard_points_df["coef"].round(4)
    scorecard_points_df.to_csv(output_dir / "scorecard_points.csv", index=False)

    # 6. Quality Gates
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
    ]

    # 7. Plots & Validation Report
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
