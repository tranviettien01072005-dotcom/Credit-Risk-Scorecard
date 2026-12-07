# Credit Risk Scorecard — Modeling, Validation & Governance

An end-to-end **Credit Risk Scorecard** modeling and validation framework designed for retail banking credit risk workflows (Basel/IRB-aligned), built on **Python 3.13**, `scikit-learn`, `optbinning`, `LightGBM`, and automated **GitHub Actions CI/CD**.

## Highlights

- **Real Credit Bureau Dataset (`FICO HELOC`):** 10,000 home equity credit line applications across 22 bureau features, including real credit bureau special codes (`-9` No Bureau Record, `-8` No Usable Trades, `-7` Condition Not Met) handled explicitly via dedicated special bins.
- **2-Stage Monotonic Binning & Feature Selection:** Decision Tree pre-bucketing followed by constrained `OptimalBucketer` (enforcing monotonic event rates and minimum bin size), paired with **Information Value (IV)** and **WoE multicollinearity** filtering.
- **Interpretable Champion vs Challenger Benchmark:** Compares a transparent **WoE + Logistic Regression Scorecard** (with statistical `Std.Err`, `z`, and `p-values`) against a regularized **LightGBM** challenger across Train / Validation / Test splits.
- **PDO Master Scale & Reason Codes:** Converts log-odds into a Master Scale credit score (`PDO=20`, `ref_score=600`, `ref_odds=1:1`), assigns **Risk Grades (A–E)** and credit decisions (`Approve` / `Manual Review` / `Reject`), and generates per-applicant **Adverse Reason Codes**.
- **Banking Validation & Governance Artifacts:** Automatically outputs `model_validation_report.md`, `buckets.yml` (binning audit trail), `scorecard_points.csv`, `validation_metrics.json`, and interactive Plotly diagnostic charts (ROC, KS Curve, Score Distribution, Decile Calibration).
- **Automated CI/CD Quality Gates:** GitHub Actions enforces Ruff lint/formatting, cross-version unit & integration tests (Python 3.12 & 3.13), and automated model quality gates (`Test AUC >= 0.74`, `Test KS >= 0.35`, `Score PSI < 0.25`).

---

## Architecture

```text
data/fico_heloc.csv.gz + configs/scorecard_config.yaml
  │
  ▼
1. Data & Stratified Split (60% Train / 20% Val / 20% Test)  [credit_scorecard/data.py]
   └─ Extracts credit bureau special codes (-9, -8, -7) & data quality summary
  │
  ▼
2. Feature Selection & 2-Stage Monotonic Bucketing           [credit_scorecard/modeling.py]
   ├─ DecisionTreeBucketer (pre-bins) → OptimalBucketer (monotonic final bins)
   └─ Filters low-IV (< 0.02) and high-WoE-correlation (> 0.75) variables
  │
  ▼
3. Champion vs Challenger Modeling                           [credit_scorecard/modeling.py]
   ├─ Champion: WOEEncoder → LogisticRegression(p-values) → ScoreCardPoints (PDO)
   └─ Challenger: LightGBM with early stopping on Validation set
  │
  ▼
4. Validation, Governance Export & Quality Gates             [credit_scorecard/metrics.py, reporting.py, cli.py]
   ├─ Metrics: ROC-AUC, Gini, KS, Brier, Feature & Score PSI, Decile Calibration, Cutoff Table
   └─ Outputs: artifacts/reports/model_validation_report.md, buckets.yml, scorecard_points.csv, plots/*.html
```

---

## Benchmark Results (FICO HELOC Held-Out Test Set)

| Model | Test ROC-AUC | Test Gini | Test KS | Brier Score | Score PSI (Train vs Test) | Interpretability |
| --- | :---: | :---: | :---: | :---: | :---: | --- |
| **Champion (WoE Scorecard)** | **0.7941** | **0.5882** | **0.4550** | **0.1849** | **0.0058 (`Stable`)** | Full (Monotonic bins + PDO points + Reason Codes) |
| Challenger (LightGBM) | 0.7960 | 0.5919 | 0.4530 | 0.1840 | N/A | Black-box (requires post-hoc SHAP) |

- The Champion Scorecard matches LightGBM's out-of-sample discrimination (**KS 0.455 vs 0.453**) while remaining fully monotonic, auditable via `buckets.yml`, and compliant with regulatory explainability requirements.

---

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python `3.11`–`3.13`.

```bash
# 1. Install dependencies (Python 3.13 + dev tools)
uv sync --python 3.13 --extra dev

# 2. Run end-to-end training, benchmarking & validation report generation
uv run python -m credit_scorecard.cli train --config configs/scorecard_config.yaml

# 3. Run unit, integration & model quality tests
uv run pytest --ignore=tests/test_docstring.py --ignore=tests/test_manual_bucketer_app.py

# 4. Run linter & formatter check
uv run ruff check credit_scorecard tests/test_credit_scorecard.py
uv run ruff format --check credit_scorecard tests/test_credit_scorecard.py
```

Or use the included `Makefile`:

```bash
make install
make train
make test
make lint
```

---

## Project Structure

```text
├── .github/
│   ├── workflows/ci.yml           # CI/CD: Lint → Matrix Pytest (3.12/3.13) → Model Quality Gate
│   └── dependabot.yml             # Weekly dependency & action security updates
├── configs/
│   └── scorecard_config.yaml      # Reproducible YAML config (binning, IV/corr, PDO, risk grades, gates)
├── credit_scorecard/              # End-to-end modeling, validation, reporting & CLI package
│   ├── data.py
│   ├── metrics.py
│   ├── modeling.py
│   ├── reporting.py
│   └── cli.py
├── data/
│   └── fico_heloc.csv.gz          # FICO HELOC credit bureau dataset (10,000 rows, 22 features)
├── skorecard/                     # Modernized & bug-fixed bucketing/scorecard engine (Python 3.13, sklearn 1.6, pandas 2.3)
├── tests/                         # Unit tests, sklearn compatibility checks & model quality tests
├── docs/                          # API docs, how-tos, and tutorials
├── pyproject.toml                 # Packaging, Ruff, and Pytest configuration
└── Makefile
```

---

## CI/CD Pipeline

Every push or pull request to `main` triggers three automated quality gates in `.github/workflows/ci.yml`:

1. **Lint & Format (`lint`):** Runs `ruff check` and `ruff format --check`.
2. **Test Matrix (`test`):** Runs the full `pytest` suite with coverage on **Python 3.12** and **Python 3.13**.
3. **Model Validation Gate (`model-validation`):** Executes the end-to-end training pipeline on `FICO HELOC`, fails the build if any risk threshold regresses (`AUC`, `KS`, `PSI`), and uploads the Markdown validation report, `buckets.yml`, `scorecard_points.csv`, and Plotly charts as CI artifacts.
