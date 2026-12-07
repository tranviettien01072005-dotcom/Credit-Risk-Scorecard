# Credit Risk Scorecard — Deep Data Science, Statistics & Explainable AI

An end-to-end **Credit Risk Data Science** research and modeling project built for retail banking credit decisioning — combining **SQL portfolio analytics (DuckDB)**, **statistical inference (`statsmodels`, `scipy`)**, **monotonic WoE Scorecard modeling**, **Champion–Challenger benchmarking with Optuna CV (Baseline LR, WoE Scorecard, XGBoost, LightGBM)**, **Explainable AI (SHAP, PDP, ICE, Reason Codes)**, **PD Calibration**, **Cost-Sensitive Expected Loss Cutoff Optimization**, and **Macroeconomic Stress Testing**.

> **Governance & Honesty Notice:** This is an analytical research project on the public **FICO HELOC** dataset (`OpenML #45026`). It does **not** claim regulatory Basel/IRB certification, does **not** fabricate Out-of-Time (OOT) timestamps or protected demographic attributes, and explicitly states all illustrative portfolio assumptions (`EAD`, `LGD`, `Margin`) used in Expected Loss calculations.

---

## Key Research Findings (Locked Held-Out Test Set — FICO HELOC)

Strict **60% Train / 20% Validation / 20% Locked Test** protocol (all feature selection, binning, suppressor pruning, and Optuna 5-Fold CV tuning occur strictly inside `X_train`; calibration & cutoff selection on `X_val`; final unbiased evaluation on locked `X_test`):

| Model | Train AUC | Test AUC | Overfit Gap | Test Gini | Test KS | Test PR-AUC | Test Brier | Test ECE |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Raw Logistic) | 0.8008 | 0.7916 | 0.0092 | 0.5832 | 0.4420 | 0.7789 | 0.1863 | 0.0275 |
| **Champion (WoE Scorecard)** | **0.8097** | **0.7950** | **0.0147** | **0.5900** | **0.4570** | **0.7740** | **0.1845** | **0.0182** |
| Challenger (XGBoost Optuna) | 0.8237 | 0.7933 | 0.0304 | 0.5865 | 0.4510 | 0.7695 | 0.1851 | 0.0171 |
| Challenger (LightGBM Optuna) | 0.8301 | 0.7912 | 0.0389 | 0.5824 | 0.4470 | 0.7698 | 0.1859 | 0.0131 |

- **Bootstrap 95% CI (Champion Test):** `ROC-AUC = 0.7954 [0.7757, 0.8146]`, `Gini = 0.5907 [0.5513, 0.6291]`, `KS = 0.4633 [0.4270, 0.4990]`.
- **Statistical Rigor:** All 13 final WoE features have **strictly positive coefficients** (0 suppressors), **VIF < 5.0** (max `4.297`), `McFadden Pseudo-R² = 0.2307`, and `Hosmer-Lemeshow p = 0.4415` (naturally well-calibrated without needing post-hoc Platt/Isotonic distortion).
- **Macro Stress Testing:** Under Severe Recession shocks, Mean PD jumps `+1,226 bps`, Expected Loss increases `+52.08%`, and Score PSI reaches `0.2737 (Drift)`.

Full executive analysis: **[reports/credit_risk_research_report.md](reports/credit_risk_research_report.md)**.

---

## Executed Research Notebooks

All 4 Jupyter notebooks reuse `credit_scorecard/` (zero duplicate code) and are committed with executed outputs and embedded figures:

1. **[`notebooks/01_eda_sql_and_statistics.ipynb`](notebooks/01_eda_sql_and_statistics.ipynb)** — Data quality, special bureau codes (`-9/-8/-7`), **DuckDB SQL analytics** (`sql/credit_risk_analytics.sql`: CTEs, JOINs, `NTILE`/`LAG`/`DENSE_RANK`/`SUM() OVER`), univariate/multivariate plots, Mann-Whitney U & 2-sample KS tests with Benjamini-Hochberg FDR.
2. **[`notebooks/02_feature_engineering_and_scorecard.ipynb`](notebooks/02_feature_engineering_and_scorecard.ipynb)** — 2-stage monotonic binning (`BucketingProcess`), IV & WoE correlation filtering, iterative suppressor pruning, `statsmodels` MLE diagnostics, VIF audit, **Permutation Importance**, **Ablation Study**, and PDO Scorecard Points table.
3. **[`notebooks/03_champion_challenger_and_xai.ipynb`](notebooks/03_champion_challenger_and_xai.ipynb)** — 4-model **Champion–Challenger** benchmark with **Optuna 5-Fold CV**, Bootstrap 95% CIs, **Global/Local SHAP** (`LinearExplainer` + `TreeExplainer`), and **PDP / ICE** curves.
4. **[`notebooks/04_calibration_decisioning_and_stress_testing.ipynb`](notebooks/04_calibration_decisioning_and_stress_testing.ipynb)** — **PD Calibration** (Raw vs Platt vs Isotonic), Reliability Diagram, **Cost-Sensitive Cutoff & Expected Loss (`EL = PD × LGD × EAD`)**, **Macro Stress Testing**, and honest **Fairness / Thin-File Segment Parity Audit**.

---

## Project Structure

```text
├── configs/scorecard_config.yaml         # Reproducible YAML config (binning, IV/corr, PDO, Optuna, business assumptions)
├── data/
│   └── raw/fico_heloc.csv.gz             # FICO HELOC dataset (OpenML #45026, 10,000 rows, 22 features)
├── notebooks/                            # 4 executed Jupyter research notebooks
├── reports/
│   └── credit_risk_research_report.md    # Technical Data Science & Business Recommendations report
├── sql/
│   └── credit_risk_analytics.sql         # DuckDB SQL analytics (CTEs, JOINs, Window Functions)
├── src/
│   ├── credit_scorecard/                 # Main Data Science & Modeling package
│   │   ├── data.py                       # Stratified 60/20/20 split, target alignment, special-code handling
│   │   ├── sql_analytics.py              # DuckDB SQL suite runner
│   │   ├── statistics.py                 # Mann-Whitney U / KS + FDR, VIF, statsmodels Logit, Hosmer-Lemeshow, Bootstrap CIs
│   │   ├── metrics.py                    # AUC, Gini, KS, PR-AUC, Brier, Log Loss, ECE, PSI, Calibration & Cutoff tables
│   │   ├── modeling.py                   # Baseline LR, Champion WoE Scorecard (suppressor pruning), Optuna XGBoost/LightGBM, Ablation
│   │   ├── explainability.py             # SHAP (Linear & Tree), PDP & ICE
│   │   ├── decisioning.py                # PD Calibration, Cost-Sensitive Expected Loss, Stress Testing, Fairness Audit
│   │   ├── reporting.py                  # Automated Markdown validation report + interactive Plotly diagnostics
│   │   └── cli.py                        # End-to-end CLI & quality gates
│   └── skorecard/                        # Modernized & bug-fixed bucketing/scorecard engine (Python 3.13, sklearn 1.6, pandas 2.3)
├── tests/
│   ├── test_credit_scorecard_pipeline.py # DS unit, integration, XAI, stress-testing & quality-gate tests
│   └── core/                             # Clean snake_case core engine & sklearn compatibility tests
├── docs/                                 # Reference API documentation & tutorials
└── .github/workflows/ci.yml              # GitHub Actions CI: Ruff lint → Matrix Pytest (3.12/3.13) → Model Validation Gate
```

---

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python `3.11`–`3.13`:

```bash
# Install dependencies (Python 3.13 + dev/notebook tools)
uv sync --python 3.13 --extra dev

# Run full 4-model training, statistical diagnostics & validation report
uv run python -m credit_scorecard.cli train --config configs/scorecard_config.yaml

# Run full unit & integration test suite
uv run pytest --ignore=tests/core/test_docstring.py --ignore=tests/core/test_manual_bucketer_app.py

# Run Ruff lint & format check
uv run ruff check src/credit_scorecard tests/test_credit_scorecard_pipeline.py
uv run ruff format --check src/credit_scorecard tests/test_credit_scorecard_pipeline.py
```

---

## Attribution, Data Source & Personal Contributions

- **Upstream Core Engine (`skorecard/`):** Adapted from the open-source `skorecard` library (originally created by ING Bank, **MIT License**).
- **Dataset:** **FICO Explainable Machine Learning Challenge — HELOC** via OpenML (`data_id=45026`, 10,000 applications).
- **Personal Contributions in This Project:**
  1. **Core Audit & Modernization (`skorecard/`):** Fixed critical `ScoreCardPoints` WoE ordinal-key mismatch bug (which misaligned Master Scale points with PD), fixed `LogisticRegression` Fisher covariance `sample_weight` & regularization warning, fixed `report.py` IV formula & log guard, fixed `OrdinalCategoricalBucketer` index misalignment, mutable default arguments, and migrated the entire package to **Python 3.13, `pandas 2.3`, and `scikit-learn 1.6`** (`__sklearn_tags__` & MRO).
  2. **End-to-End Credit Risk Data Science Package (`credit_scorecard/` + `sql/`):** Built the DuckDB SQL analytics suite, non-parametric hypothesis testing + FDR, VIF & `statsmodels` MLE diagnostics, iterative suppressor pruning, 4-model Champion–Challenger benchmark with leak-free Optuna 5-Fold CV, permutation importance & ablation study, SHAP/PDP/ICE explainability, PD calibration benchmark, cost-sensitive Expected Loss cutoff optimization, macroeconomic stress testing, and honest thin-file fairness audit.
  3. **Reproducible Research & CI/CD:** Authored and executed 4 research Jupyter notebooks, the technical Data Science report, unit/integration/quality-gate tests, and automated GitHub Actions CI/CD.
