# Credit Risk Scorecard — Applied Data Science, Statistical Validation & Banking Decisioning

A scientific **Credit Risk Scorecard** research and validation project built on **Python 3.13**, demonstrating first-principles mathematical understanding (`NumPy`/`SciPy`), rigorous statistical inference (`statsmodels`, `scipy`, paired DeLong & `B=2,000` bootstrap), SQL portfolio analytics (`DuckDB`), 6-model Champion–Challenger benchmarking (including leak-free Optuna 5-Fold CV), Explainable AI (`SHAP`, separate `PDP`/`ICE`, verified Reason Codes), PD calibration, prior correction, and cost-sensitive credit policy optimization.

> **Scientific Honesty & Governance Notice:** Evaluated on the public **FICO HELOC** credit bureau dataset (OpenML `#45026`, 10,000 applications, 50% balanced sample). No application timestamps exist for true Out-of-Time (OOT) validation, no loan exposure/LGD/margin columns exist, and no protected demographic attributes exist. Because the 20% Test partition was observed across iterative development cycles, it is treated transparently as a **regression evaluation benchmark**, not an untouched blind holdout. **No claim of Basel or IFRS 9 regulatory compliance is made.**

---

## Executive Findings (6-Model Benchmark — FICO HELOC Test Benchmark, `n = 2,000`)

Strict **60% Train / 20% Validation / 20% Test** protocol — all EDA, hypothesis testing, binning, WoE, IV/correlation/suppressor selection, and 5-Fold CV Optuna tuning run **strictly inside `X_train`**; calibration and cost-sensitive cutoff policy (`Approve-All`, `Reject-All`, score thresholds) are locked on `X_val` prior to Test evaluation.

| Model | Train AUC | Val AUC | Test AUC | Overfit Gap | Test Gini | Test KS | Test AP | Test Brier | Test ECE | DeLong $p$ vs Champion |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Raw LR (L2 + Specials) | 0.8061 | 0.7787 | 0.7959 | 0.0102 | 0.5917 | 0.4540 | 0.7819 | 0.1843 | 0.0193 | 0.8047 (NS) |
| Raw LR (L1 CV + Specials) | 0.8056 | 0.7783 | 0.7954 | 0.0102 | 0.5909 | 0.4570 | 0.7813 | 0.1846 | 0.0235 | 0.8942 (NS) |
| **Champion WoE Scorecard (Pruned)** | **0.8097** | **0.7825** | **0.7950** | **0.0147** | **0.5900** | **0.4570** | **0.7740** | **0.1845** | **0.0182** | — |
| WoE LR (Non-Neg Constrained) | 0.8096 | 0.7825 | 0.7950 | 0.0146 | 0.5899 | 0.4570 | 0.7739 | 0.1845 | 0.0205 | 0.3931 (NS) |
| Challenger XGBoost (Optuna CV) | 0.8237 | 0.7803 | 0.7933 | 0.0304 | 0.5865 | 0.4510 | 0.7695 | 0.1851 | 0.0171 | 0.5361 (NS) |
| Challenger LightGBM (Optuna CV) | 0.8340 | 0.7791 | 0.7921 | 0.0419 | 0.5843 | 0.4420 | 0.7722 | 0.1854 | 0.0153 | 0.3674 (NS) |

- **Statistical Honesty:** Paired DeLong and `B = 2,000` paired bootstrap tests show **no statistically significant AUC difference between any pair of models (`p > 0.36`)**. The **Monotonic WoE Scorecard** is selected as Champion based on parsimony, lower overfitting (`0.0147` vs `0.0304–0.0419`), strong expected profit (`$85.91/app` at Val-locked cutoff `640`), natural calibration (`CITL = -0.011`, `Slope = 0.946`, `ECE = 0.0182`), low multicollinearity (`max VIF = 4.297`), non-overlapping Risk-Grade Wilson 95% CIs (Grades A–E), and exact SHAP additivity (`2.22e-16`).
- **Thin-File Risk Discovery:** Standard credit files achieve `AUC = 0.8030` (`n = 1,887`), whereas `-9` No-Bureau-Record applicants achieve `AUC = 0.5159` (`n = 113`) — proving quantitatively why retail banks require a separate **Alternative Data / Cash-Flow Underwriting Track** for thin-file/NTB customers.

Full scientific analysis & business implications: **[reports/credit_risk_research_report.md](reports/credit_risk_research_report.md)**.

---

## First-Principles Mathematical Reference Implementations

To demonstrate deep mathematical understanding beyond calling library APIs, [`src/credit_scorecard/math_reference.py`](src/credit_scorecard/math_reference.py) implements 11 core credit risk methods from scratch in NumPy/SciPy and verifies equivalence against `scikit-learn` and `statsmodels` in [`tests/test_math_reference.py`](tests/test_math_reference.py):

- **WoE & IV** (Jeffreys divergence, zero-bin smoothing, sign invariance)
- **Logistic Regression MLE** (numerically stable sigmoid, log-likelihood, gradient, Fisher Hessian, Newton–Raphson IRLS — matches `statsmodels.Logit` to `< 1e-6`)
- **ROC-AUC, Gini, KS, Average Precision vs Trapezoidal PR-AUC** (tie-aware mid-rank Mann-Whitney $U$ — matches `scikit-learn` to `< 1e-10`)
- **PSI** (explicit constant-distribution shift & zero-bin protection)
- **VIF** (exact auxiliary OLS — matches `statsmodels` to `< 1e-3`)
- **Brier Score (Murphy decomposition), ECE, CITL Intercept & Cox Calibration Slope**
- **PDO Scorecard Scaling**, **Bayes / King-Zeng PD Prior Correction**, **Expected Loss / Break-Even PD**, **Exact Paired DeLong Test (Sun & Xu 2014)**, and **Stratified Paired Bootstrap (`B = 2,000`)**.

---

## Executed Scientific Jupyter Notebooks

All 4 notebooks follow the scientific workflow (*Research Question → Business Motivation → Math & Assumptions → Implementation → Results → Interpretation & Limitations*) and contain real executed outputs and figures:

1. **[`notebooks/01_eda_sql_and_statistics.ipynb`](notebooks/01_eda_sql_and_statistics.ipynb)** — Train-only anti-leakage EDA, data integrity & sentinel-code audit (`557` all-`-9` rows, `MaxDelq2PublicRecLast12M` ordinal code `9`), 5 DuckDB SQL queries (applicant-weighted window bad rates & tie-safe tiers), first-principles WoE/IV check, Mann-Whitney U + Rank-Biserial effect size + 2-sample KS with BH-FDR.
2. **[`notebooks/02_feature_engineering_and_scorecard.ipynb`](notebooks/02_feature_engineering_and_scorecard.ipynb)** — Monotonic binning, suppressor pruning vs L-BFGS-B non-negative constrained WoE LR, Newton-Raphson MLE & OLS VIF equivalence vs `statsmodels`, **leak-free Repeated Stratified 5×2 CV** stability audit (addressing post-selection inference), Permutation Importance (Val), Ablation Study (`ExternalRiskEstimate` dominance), and Score–PD rounding audit.
3. **[`notebooks/03_champion_challenger_and_xai.ipynb`](notebooks/03_champion_challenger_and_xai.ipynb)** — 6-model Champion–Challenger benchmark, Paired DeLong & `B=2,000` Paired Bootstrap tests, Bias–Variance Learning Curves, exact SHAP additivity check (`~1e-16`), **separate PDP/ICE for Champion AND Challenger**, and 3 local applicant case studies.
4. **[`notebooks/04_calibration_decisioning_and_stress_testing.ipynb`](notebooks/04_calibration_decisioning_and_stress_testing.ipynb)** — PD calibration (Raw vs Platt vs Isotonic + Murphy decomposition + Cox intercept/slope), Risk-Grade Wilson 95% CIs, Val-locked cutoff policy (incl. `Approve-All` & `Reject-All`), cross-model Expected Profit comparison, PD prior correction (`50% → 15% → 5%`), LGD × Margin sensitivity grid, feature-level deterioration sensitivity, and thin-file segment audit.

---

## Project Structure

```text
├── configs/scorecard_config.yaml             # Reproducible config (binning, IV/corr, PDO, Optuna, B=2000, business params)
├── data/raw/fico_heloc.csv.gz                # FICO HELOC dataset (OpenML #45026, 10,000 rows, 22 features)
├── notebooks/                                # 4 executed scientific Jupyter notebooks
├── reports/credit_risk_research_report.md    # Full scientific & business validation report
├── sql/credit_risk_analytics.sql             # DuckDB SQL analytics (CTEs, weighted window rates, tie-safe tiers, cutoffs)
├── src/
│   ├── credit_scorecard/                     # Independently developed DS research & validation package
│   │   ├── math_reference.py                 # 11 first-principles NumPy/SciPy reference implementations
│   │   ├── data.py                           # Pre-cast target validation, stratified split, integrity audit
│   │   ├── sql_analytics.py                  # DuckDB SQL suite runner
│   │   ├── statistics.py                     # Hypothesis tests + effect sizes, VIF, MLE, DeLong, Bootstrap, Repeated CV
│   │   ├── metrics.py                        # AUC, Gini, KS, AP vs PR-Trapz, Brier, ECE, Cox Cal, constant-safe PSI
│   │   ├── modeling.py                       # 6-model Champion-Challenger, non-neg constrained LR, Optuna CV, ablation, learning curves
│   │   ├── explainability.py                 # SHAP additivity check, separate Champion/Challenger PDP/ICE, local cases
│   │   ├── decisioning.py                    # Calibration, prior correction, Val-locked cutoff, sensitivity, thin-file audit
│   │   ├── reporting.py                      # Automated Markdown report + Plotly diagnostics
│   │   └── cli.py                            # Reproducible CLI & quality gates
│   └── skorecard/                            # Upstream bucketing/scorecard engine (ING Bank, MIT License — modernized & bug-fixed)
├── tests/
│   ├── test_math_reference.py                # Mathematical correctness & library-equivalence tests
│   ├── test_credit_scorecard_pipeline.py     # SQL equivalence, anti-leakage, Score-PD, XAI, decisioning & E2E tests
│   └── core/                                 # Core engine unit & sklearn-1.6 compatibility tests
└── .github/workflows/ci.yml                  # CI: Ruff lint/format → Matrix Pytest (3.12/3.13) → Model Validation Gate
```

---

## Upstream Attribution, License & Independent Contributions

| Category | Components | Provenance & Attribution |
| --- | --- | --- |
| **Original Upstream** | Core bucketers, `BucketMapping`, `BucketingProcess`, `Skorecard` skeleton (`src/skorecard/`, `tests/core/`, `docs/`) | Adapted from [`ing-bank/skorecard`](https://github.com/ing-bank/skorecard) (**MIT License**, `Copyright (c) 2020 ING Bank N.V.`). |
| **Modified Upstream** | `src/skorecard/rescale/rescale.py`, `linear_model/linear_model.py`, `reporting/report.py`, `bucketers/`, `skorecard.py`, `pipeline/` | Fixed critical `ScoreCardPoints` WoE ordinal-key mismatch & added loud unmapped-bucket `ValueError`; fixed Fisher covariance `sample_weight` & regularization warning; fixed IV sign formula; fixed `OrdinalCategoricalBucketer` index misalignment & mutable defaults; migrated to Python 3.13 / `pandas 2.3` / `scikit-learn 1.6`. |
| **Independent Reference Implementations** | `src/credit_scorecard/math_reference.py`, `tests/test_math_reference.py` | 100% original NumPy/SciPy first-principles implementations + library equivalence tests (WoE/IV, Newton-Raphson MLE, tie-aware AUC/KS/AP/PR-Trapz, constant-safe PSI, VIF, Murphy Brier/Cox calibration, PDO, prior correction, EL/EP, DeLong, paired bootstrap). |
| **Original DS Research, Stats & Banking Analytics** | `src/credit_scorecard/*`, `sql/credit_risk_analytics.sql`, `notebooks/01–04`, `reports/credit_risk_research_report.md`, `tests/test_credit_scorecard_pipeline.py` | 100% original: anti-leakage Train-only EDA, DuckDB SQL with weighted rates & SQL-vs-Pandas tests, 6-model Champion–Challenger with active-bagging Optuna CV, non-negative constrained WoE LR, Repeated 5×2 CV stability, paired DeLong/Bootstrap (`B=2000`), SHAP additivity & separate PDP/ICE, Val-locked cutoff policy, PD prior correction, feature sensitivity testing, and thin-file audit. |
| **Dataset** | `data/raw/fico_heloc.csv.gz` | Public **FICO Explainable Machine Learning Challenge — HELOC** via OpenML (`data_id=45026`). |

---

## Reproducibility

Requires [uv](https://docs.astral.sh/uv/) and Python `3.11`–`3.13`:

```bash
# 1. Install environment (Python 3.13 + dev & notebook dependencies)
uv sync --python 3.13 --extra dev

# 2. Run mathematical equivalence, SQL equivalence, anti-leakage & E2E tests
uv run pytest tests/test_math_reference.py tests/test_credit_scorecard_pipeline.py -v

# 3. Run full test suite (including core skorecard & sklearn 1.6 checks)
uv run pytest --ignore=tests/core/test_docstring.py --ignore=tests/core/test_manual_bucketer_app.py

# 4. Run full 6-model training, DeLong/Bootstrap (B=2000) & scientific validation report
uv run python -m credit_scorecard.cli train --config configs/scorecard_config.yaml

# 5. Lint & format verification
uv run ruff check src/credit_scorecard tests/test_credit_scorecard_pipeline.py tests/test_math_reference.py
uv run ruff format --check src/credit_scorecard tests/test_credit_scorecard_pipeline.py tests/test_math_reference.py
```
