# Credit Risk Scorecard — Technical Data Science Report

## 1. Executive Summary

This study develops, validates, and stress-tests an interpretable **Retail Credit Risk Scorecard** on the **FICO HELOC** credit bureau dataset (10,000 applications, 22 bureau features, 50.0% default rate) under a strict anti-leakage **60% Train / 20% Validation / 20% Locked Test** protocol.

**Headline Finding:** The **Champion Monotonic WoE Scorecard** achieves **Test ROC-AUC = 0.7950** (`95% CI: [0.7757, 0.8146]`), **Gini = 0.5900**, **KS = 0.4570**, **Brier Score = 0.1845**, and **ECE = 0.0182** — outperforming both the raw-feature Logistic Regression baseline (`AUC = 0.7916`) and Optuna-tuned gradient boosted trees (**XGBoost `0.7933`**, **LightGBM `0.7912`**) with **less than half the overfitting gap** (`0.0147` vs `0.0304–0.0389`), while preserving 100% monotonicity, zero multicollinearity (`max VIF = 4.30`), and exact per-applicant Reason Codes.

---

## 2. Data Quality, Special Codes & SQL Risk Profiling

- **Source:** FICO Explainable Machine Learning Challenge — Home Equity Line of Credit (`OpenML #45026`, 10,000 rows, 22 numerical credit bureau features). Target inverted from `RiskPerformance` (`1 = Good`) to standard banking convention (`1 = Default / Bad`).
- **Special Bureau Codes (`11.09%` of all cells):** `-9` (No Bureau Record, 5.67% of applicants), `-8` (No Usable Trades), `-7` (Condition Not Met). Treating these as dedicated special bins rather than imputing medians prevents severe distortion of monotonic risk curves.
- **SQL Portfolio Analytics (`sql/credit_risk_analytics.sql` via DuckDB):** CTE, JOIN, and Window Function (`NTILE`, `LAG`, `DENSE_RANK`, cumulative `SUM() OVER`) queries confirm strong monotonic default separation across `ExternalRiskEstimate` deciles and compounding risk when high revolving utilization (`60%+`) coincides with historical delinquency (`<85%` trades never delinquent).
- **Univariate Inference:** Mann-Whitney U and 2-sample KS tests (with Benjamini-Hochberg FDR correction) confirm statistically significant separation (`p_FDR < 0.05`) on 21 of 22 bureau features, led by `ExternalRiskEstimate` (`IV = 0.9575`) and `NetFractionRevolvingBurden` (`IV = 0.5843`).

---

## 3. Feature Selection, Statistical Diagnostics & Ablation

1. **IV & Multicollinearity Filtering (Train-only):** Dropped 2 weak features (`IV < 0.02`) and 4 highly correlated peers (`|corr| > 0.75`: `MSinceMostRecentDelq`, `NumTrades90Ever2DerogPubRec`, `NumInqLast6Mexcl7days`, `NumTotalTrades`).
2. **Suppressor Pruning:** Iterative pruning removed 3 features with inverted (negative) WoE coefficients (`NetFractionInstallBurden`, `NumTrades60Ever2DerogPubRec`, `PercentTradesWBalance`), ensuring all 13 retained scorecard features have **strictly positive WoE coefficients** and **VIF < 5.0** (max `4.297`).
3. **Statsmodels Exact MLE Diagnostics:** `Log-Likelihood = -3199.35` vs `Null = -4158.88`, `McFadden Pseudo-R² = 0.2307`, `Likelihood Ratio = 1919.07 (p < 1e-300)`.
4. **Ablation Study (`notebooks/02_feature_engineering_and_scorecard.ipynb`):** Dropping `ExternalRiskEstimate` or Utilization features causes the largest validation AUC drop, confirming they are the primary predictive pillars.

---

## 4. Champion–Challenger Benchmark (Locked Test Set)

All Optuna hyperparameter searches (XGBoost & LightGBM) were executed strictly via **5-Fold Stratified CV inside `X_train`** — neither `X_val` nor `X_test` was touched during tuning.

| Model | Train AUC | Val AUC | Test AUC | Overfit Gap | Test Gini | Test KS | Test PR-AUC | Test Brier | Test ECE |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline (Raw Logistic) | 0.8008 | 0.7757 | 0.7916 | 0.0092 | 0.5832 | 0.4420 | 0.7789 | 0.1863 | 0.0275 |
| **Champion (WoE Scorecard)** | **0.8097** | **0.7825** | **0.7950** | **0.0147** | **0.5900** | **0.4570** | **0.7740** | **0.1845** | **0.0182** |
| Challenger (XGBoost Optuna) | 0.8237 | 0.7803 | 0.7933 | 0.0304 | 0.5865 | 0.4510 | 0.7695 | 0.1851 | 0.0171 |
| Challenger (LightGBM Optuna) | 0.8301 | 0.7797 | 0.7912 | 0.0389 | 0.5824 | 0.4470 | 0.7698 | 0.1859 | 0.0131 |

**Key Trade-off Analysis:** On structured credit bureau data with monotonic risk relationships, constrained WoE binning acts as a strong domain-informed regularizer. Tree ensembles overfit `X_train` (`+0.030` to `+0.039` AUC gap) without beating the Scorecard out-of-sample, while sacrificing direct auditability and simple point-table deployment.

---

## 5. Explainability (SHAP, PDP, ICE & Reason Codes)

- **Global Agreement:** Both Champion Linear SHAP (`shap.LinearExplainer`) and Challenger Tree SHAP (`shap.TreeExplainer`) identify the same top risk drivers: `ExternalRiskEstimate`, `MSinceMostRecentInqexcl7days`, `NetFractionRevolvingBurden`, `AverageMInFile`, and `PercentTradesNeverDelq`.
- **PDP & ICE (`notebooks/03_champion_challenger_and_xai.ipynb`):** ICE curves reveal smooth, largely homogeneous monotonic PD responses across individuals, validating the linear additive WoE assumption.
- **Local Governance:** Every applicant receives an additive PDO score (`PDO=20`, `ref_score=600`, `ref_odds=1:1`) plus exact top-3 **Adverse Reason Codes** (point deficit vs best achievable bin).

---

## 6. PD Calibration, Cost-Sensitive Cutoff & Stress Testing

- **PD Calibration:** Uncalibrated WoE Logit (`Brier = 0.1845`, `ECE = 0.0182`, `Hosmer-Lemeshow p = 0.4415`) outperforms both Platt (`ECE = 0.0279`) and Isotonic (`ECE = 0.0247`) fitted on `X_val` — confirming no extra post-hoc calibrator is needed.
- **Cost-Sensitive Cutoff (`EAD = $10,000`, `LGD = 45%`, `Net Good Margin = 12%` — transparent illustrative assumptions):**
  - Break-even score lies near **615** (`approved bad rate ≈ 20%`).
  - Profit-maximizing cutoff is **640** (`17.65%` approval rate, `13.88%` bad rate, `+$85.70` expected / `+$72.15` realized profit per applicant).
- **Macroeconomic Stress Testing:**
  - *Mild Recession* (`ERE -5`, `Util +10%`, `NeverDelq -3%`, `LGD 50%`): Mean PD rises `+583 bps` (`0.502 → 0.560`), Expected Loss per loan increases **+24.01%** (`PSI = 0.0629`, Stable).
  - *Severe Recession* (`ERE -10`, `Util +20%`, `NeverDelq -7%`, `LGD 55%`): Mean PD rises `+1,226 bps` (`0.502 → 0.625`), Expected Loss increases **+52.08%**, and Score PSI reaches **`0.2737` (`Drift`)** — triggering automatic model recalibration review.

---

## 7. Limitations, Fairness & Business Recommendations

1. **No True Out-of-Time (OOT) Validation:** FICO HELOC lacks an application timestamp; Train/Test stability (`PSI = 0.0048`) reflects random stratified stability, not macroeconomic temporal stability. Production deployment at a bank requires true OOT validation across at least 12–24 months.
2. **Balanced Sample Prior (`50%` Bad Rate):** Real retail portfolios typically have `2%–8%` default rates; before live deployment, the intercept must be recalibrated to the true portfolio prior odds ($\Delta \beta_0 = \ln\frac{\text{odds}_{\text{prod}}}{\text{odds}_{\text{sample}}}$).
3. **Fairness Scope:** No protected demographic attributes exist in FICO HELOC (so demographic parity is not fabricated). However, thin-file (`-9` No Bureau Record) applicants (`5.65%` of test) receive `0%` auto-approval at cutoff `610` despite `55.8%` bad rate — **Recommendation:** route thin-file applicants to a dedicated **Alternative Data / Manual Underwriting track** (e.g., cash-flow, telco, or salary-account history) rather than hard auto-rejection.
4. **Portfolio Strategy:** Deploy a 3-tier decision policy (`Score >= 640`: Auto-Approve; `600–639`: Risk-Based Pricing / Manual Review; `< 600`: Decline with automated Reason Codes) and monitor monthly Score PSI with `0.10` (warning) and `0.25` (recalibration trigger) thresholds.
