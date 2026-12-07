# Credit Risk Scorecard — Scientific Research & Independent Validation Report

> **Methodological & Governance Disclosure:** This research study evaluates retail credit default modeling on the public **FICO HELOC** dataset (OpenML `#45026`, 10,000 applications, 22 credit bureau variables, balanced 50% default sample). Because the dataset contains **no application timestamp**, **no loan exposure/LGD/margin columns**, and **no protected demographic attributes**, no true Out-of-Time (OOT) validation, no regulatory macroeconomic stress test (ICAAP/CCAR), no Vintage/Roll-Rate/DPD analysis, and no demographic fairness parity test can be claimed. Furthermore, because the 20% Test partition was observed during iterative development, it is transparently reported as a **regression evaluation benchmark** rather than an untouched blind holdout. **No claim of Basel II/III IRB or IFRS 9 compliance is made.**

---

## 1. Problem Formulation & Data Dictionary

We study binary credit default risk estimation $P(Y = 1 \mid X)$, where $Y = 1$ denotes **Default / Bad** (inverted from OpenML `RiskPerformance = 1` meaning Good; empirically verified via monotonic default-rate decline across `ExternalRiskEstimate`: `78.1%` in bottom quartile vs `18.8%` in top quartile).

### FICO HELOC Data Audit (10,000 rows × 22 features)

| Domain Group | Key Variables | Special Codes | Key Audit Finding |
| --- | --- | :---: | --- |
| **External Bureau Score** | `ExternalRiskEstimate` (`33–94`) | `-9` | Consolidated bureau composite score (`IV = 0.9575` on Train); tested in Ablation Study for over-reliance risk |
| **Utilization & Balances** | `NetFractionRevolvingBurden` (`0–232`), `NetFractionInstallBurden` (`0–471`), `NumBank2NatlTradesWHighUtilization`, `PercentTradesWBalance` | `-9, -8` | Skewed distributions; `NetFractionRevolvingBurden` is #2 predictor (`IV = 0.5843`) |
| **Delinquency History** | `PercentTradesNeverDelq` (`0–100`), `MSinceMostRecentDelq`, `MaxDelq2PublicRecLast12M` (`0–7, 9`), `NumTrades60/90Ever2DerogPubRec` | `-9, -8, -7` | `MaxDelq2PublicRecLast12M = 9` (`n=6`, bad rate `66.7%`) is an ordinal unknown-delinquency code, not numeric `> 7` |
| **Credit Depth & Inquiries** | `AverageMInFile`, `MSinceOldestTradeOpen`, `NumSatisfactoryTrades`, `MSinceMostRecentInqexcl7days`, `NumInqLast6M` | `-9, -8, -7` | `557` rows have `-9` across **all 22 features** (`52.4%` default rate, zero bureau signal); only `1` other non-special duplicate feature row |

- **SQL Portfolio Profiling (`sql/credit_risk_analytics.sql` via DuckDB, executed strictly on `X_train`):** Verified against Pandas (`test_sql_exact_equivalence_with_pandas`) using applicant-weighted tier bad rates and tie-safe non-overlapping bureau tiers (`max_ere[i] < min_ere[i+1]`).
- **Univariate Inference (Train-only, Benjamini-Hochberg FDR):** Mann-Whitney U + **Rank-Biserial effect size** $r = 2U/(n_1 n_0) - 1$ and 2-sample KS confirm statistically significant separation on non-special values, led by `ExternalRiskEstimate` ($r \approx -0.57$), `NetFractionRevolvingBurden` ($r \approx +0.43$), and `PercentTradesNeverDelq` ($r \approx -0.35$).

---

## 2. Mathematical Foundations & First-Principles Verification

To ensure full transparency beyond high-level library calls, `src/credit_scorecard/math_reference.py` implements 11 core algorithms from first principles in NumPy/SciPy and verifies numerical equivalence in `tests/test_math_reference.py`:

| Method | Mathematical Basis | Verified Equivalence Target | Verified Tolerance |
| --- | --- | --- | :---: |
| **WoE & IV** | $\text{WoE}_i = \ln(p_{b,i}/p_{g,i})$, $\text{IV} = \sum (p_{b,i}-p_{g,i})\text{WoE}_i$ | Analytical ground truth + sign invariance | `< 1e-10` |
| **Logistic MLE (IRLS)** | Numerically stable $\sigma(z)$, $\nabla \ell = X^T(p-y)$, $H = X^T W X$, $\text{Cov} = H^{-1}$ | `statsmodels.Logit` ($\hat{\beta}, \text{SE}, z, p, \ell$) | `< 1e-6` |
| **ROC-AUC, Gini, KS** | Mid-rank Mann-Whitney $U$, $\text{Gini} = 2\text{AUC}-1$, $\text{KS}=\max(\text{TPR}-\text{FPR})$ | `sklearn.metrics.roc_auc_score` | `< 1e-10` |
| **AP vs Trapezoidal PR-AUC** | Stepwise $\sum (R_k-R_{k-1})P_k$ vs trapezoidal $\int P(R)\,dR$ | `average_precision_score` & `auc(rec, prec)` | `< 1e-10` |
| **PSI (Edge-Case Safe)** | $\sum (q_i-p_i)\ln(q_i/p_i)$ with constant-shift & zero-bin protection | Constant shift (`600→700`) triggers `Drift` | Verified |
| **VIF** | Auxiliary OLS $1/(1-R_j^2)$ | `statsmodels.variance_inflation_factor` | `< 1e-3` |
| **Brier, Murphy & Cox Cal.** | $\text{BS} = \text{Rel} - \text{Res} + \text{Unc}$, ECE, CITL intercept & Cox slope | `brier_score_loss` + calibrated synthetic | `< 1e-10` |
| **PDO Scaling** | $S = \text{Offset} + \frac{\text{PDO}}{\ln 2}\ln\frac{1-p}{p}$ | Exact doubling (+20 pts per 2× odds) | `< 1e-9` |
| **PD Prior Correction** | Bayes / King-Zeng log-odds shift $\Delta \beta_0 = \ln\frac{\pi_p/(1-\pi_p)}{\pi_s/(1-\pi_s)}$ | Exact rank preservation + prior shift | Verified |
| **Expected Loss & Profit** | $\text{EL} = \text{PD}\cdot\text{LGD}\cdot\text{EAD}$, break-even $\text{PD}^* = \frac{m}{m+\text{LGD}}$ | Zero expected profit at $\text{PD}^*$ | `< 1e-9` |
| **Paired DeLong & Bootstrap** | Sun–Xu structural placement covariance & stratified paired bootstrap ($B=2000$) | Exact $H_0$ / alternative separation | Verified |

---

## 3. Experimental Design & Anti-Leakage Protocol

- **Stratified 60% Train (`6,000`) / 20% Validation (`2,000`) / 20% Test Benchmark (`2,000`)**:
  - EDA, hypothesis tests, supervised binning, WoE encoding, IV/correlation filtering, suppressor pruning, L1 CV tuning, and Optuna 5-Fold CV tuning (`15` trials each for XGBoost and LightGBM with active bagging `subsample_freq=1`) run **strictly inside `X_train`**.
  - Post-hoc PD calibrators (Platt, Isotonic) and the cost-sensitive approval cutoff policy (including `Approve-All` and `Reject-All`) are fitted/selected **strictly on `X_val`**, then locked before evaluating on `X_test`.
  - **Repeated Stratified 5×2 CV** (`notebooks/02_feature_engineering_and_scorecard.ipynb`) re-fits ALL supervised preprocessing strictly inside each fold to measure true out-of-fold variance, feature selection stability, and coefficient stability — addressing **post-selection inference**, where naive `statsmodels` Wald p-values on `X_train` are anti-conservative.

---

## 4. Champion–Challenger Benchmark & Statistical Evidence

### 4.1 Six-Model Performance on Test Benchmark (`n = 2,000`)

| Model | Train AUC | Val AUC | Test AUC | Overfit Gap | Test Gini | Test KS | Test AP | Test PR-Trapz | Test Brier | Test ECE | Cal. Intercept | Cal. Slope |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Raw LR (L2 + Specials) | 0.8061 | 0.7787 | 0.7959 | 0.0102 | 0.5917 | 0.4540 | 0.7819 | 0.7823 | 0.1843 | 0.0193 | -0.0197 | 0.9621 |
| Raw LR (L1 CV + Specials) | 0.8056 | 0.7783 | 0.7954 | 0.0102 | 0.5909 | 0.4570 | 0.7813 | 0.7816 | 0.1846 | 0.0235 | -0.0192 | 0.9900 |
| **Champion WoE Scorecard (Pruned)** | **0.8097** | **0.7825** | **0.7950** | **0.0147** | **0.5900** | **0.4570** | **0.7740** | **0.7744** | **0.1845** | **0.0182** | **-0.0110** | **0.9461** |
| WoE LR (Non-Neg Constrained) | 0.8096 | 0.7825 | 0.7950 | 0.0146 | 0.5899 | 0.4570 | 0.7739 | 0.7744 | 0.1845 | 0.0205 | -0.0108 | 0.9466 |
| Challenger XGBoost (Optuna CV) | 0.8237 | 0.7803 | 0.7933 | 0.0304 | 0.5865 | 0.4510 | 0.7695 | 0.7693 | 0.1851 | 0.0171 | -0.0134 | 0.9564 |
| Challenger LightGBM (Optuna CV) | 0.8340 | 0.7791 | 0.7921 | 0.0419 | 0.5843 | 0.4420 | 0.7722 | 0.7724 | 0.1854 | 0.0153 | -0.0111 | 0.9864 |

### 4.2 Paired DeLong & Paired Bootstrap Tests (`B = 2,000`, Champion vs Challengers)

| Comparison | $\Delta\text{AUC}$ | DeLong 95% CI | DeLong $p$ | $\Delta\text{KS}$ (95% CI) | $\Delta\text{Brier}$ (95% CI) | Significant (5%)? |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| Champion vs Raw LR (L2+Specials) | -0.0008 | `[-0.0076, +0.0059]` | 0.8047 | `+0.0032 [-0.016, +0.023]` | `+0.0002 [-0.0028, +0.0031]` | **No** |
| Champion vs Raw LR (L1 CV+Specials) | -0.0004 | `[-0.0067, +0.0058]` | 0.8942 | `+0.0005 [-0.018, +0.020]` | `-0.0001 [-0.0030, +0.0025]` | **No** |
| Champion vs Non-Neg Constrained WoE | +0.0001 | `[-0.0001, +0.0002]` | 0.3931 | `-0.0001 [-0.002, +0.002]` | `+0.0000 [-0.0000, +0.0000]` | **No** |
| Champion vs XGBoost (Optuna CV) | +0.0018 | `[-0.0038, +0.0073]` | 0.5361 | `+0.0067 [-0.011, +0.024]` | `-0.0007 [-0.0033, +0.0020]` | **No** |
| Champion vs LightGBM (Optuna CV) | +0.0029 | `[-0.0034, +0.0091]` | 0.3674 | `+0.0120 [-0.006, +0.030]` | `-0.0010 [-0.0038, +0.0017]` | **No** |

- **Champion Bootstrap 95% CIs (`B = 2,000`):** `ROC-AUC = 0.7947 [0.7737, 0.8146]`, `Gini = 0.5895 [0.5475, 0.6292]`, `KS = 0.4624 [0.4250, 0.5000]`, `AP = 0.7740 [0.7487, 0.7999]`, `Brier = 0.1846 [0.1756, 0.1940]`.
- **Scientific Verdict:** **No statistically significant discrimination difference exists among the 6 models (`p > 0.36` everywhere).** When raw Logistic Regression is given proper per-special-code indicators (`-9`, `-8`, `-7`), its AUC (`0.7959`) matches the WoE Scorecard (`0.7950`). Selecting the **Monotonic WoE Scorecard** as Champion is justified on **statistical parsimony, lower overfitting (`0.0147` vs `0.0304–0.0419`), highest expected economic profit (`$85.91/app`), guaranteed monotonicity, exact additive PDO explainability, and low multicollinearity (`max VIF = 4.297`)** — not on an unsupported claim of higher AUC.
- **Suppressor Pruning vs Non-Negative Constraints:** Iterative pruning and explicit L-BFGS-B non-negative bounds produce statistically indistinguishable models (`ΔAUC = +0.0001`, `p = 0.3931`).

---

## 5. Explainable AI & Score–PD Mathematical Integrity

- **SHAP Additivity Verified:** `Champion LinearExplainer` recovers exact PD with max error `2.22e-16`; `Challenger TreeExplainer` recovers exact PD with max error `3.33e-16`.
- **Separate Champion vs Challenger PDP/ICE (`notebooks/03_champion_challenger_and_xai.ipynb`):** Champion exhibits strictly monotonic step responses (reflecting optimal bin boundaries), whereas LightGBM exhibits local non-monotonic fluctuations on sparse tails.
- **Score–PD Rounding Control:** Integer PDO Scorecard scores correlate `0.999837` with exact continuous PDO scores (`mean diff = -0.40 pts`, `max |diff| = 2.90 pts`, within the theoretical `±6.5 pts` bound across 13 features), and `ScoreCardPoints.transform()` now raises a loud `ValueError` if an unmapped bucket is ever encountered.
- **Causal Disclaimer:** IV, regression coefficients, permutation importance, SHAP, and ablation measure **predictive association** — never causal intervention effects.

---

## 6. Calibration, Policy Optimization, Sensitivity & Thin-File Audit

- **PD Calibration:** Uncalibrated Champion WoE Logit (`Brier = 0.1845`, `ECE = 0.0182`, `CITL = -0.011`, `Slope = 0.946`, `HL p = 0.4415`) outperforms Platt (`ECE = 0.0279`) and Isotonic (`ECE = 0.0247`) fitted on `X_val`. *(Note: HL `p = 0.44` means we fail to reject good fit; it does not prove perfect calibration and is evaluated jointly with calibration slope and ECE.)*
- **Risk-Grade Separation (Non-Overlapping Wilson 95% CIs):**
  - Grade A (`640–703`): `13.88% [10.66%, 17.88%]` | Grade B (`610–639`): `27.63% [23.65%, 31.99%]` | Grade C (`580–609`): `56.66% [52.61%, 60.61%]` | Grade D (`550–579`): `76.53% [72.19%, 80.38%]` | Grade E (`483–549`): `86.45% [81.22%, 90.40%]`.
- **Val-Locked Economic Policy (`EAD = $10k`, `LGD = 45%`, `Net Good Margin = 12%`):**
  - Optimal policy selected strictly on `X_val` (with `Approve-All` & `Reject-All` included): **`Score >= 640`** (`Approve-All` loses `-$1,650/app`, `Reject-All` yields `$0/app`).
  - On Test: Champion achieves `+$85.91/app` expected (`+$75.75/app` realized) at `17.95%` approval / `13.65%` approved bad rate, outperforming Baseline Raw LR (`+$67.95/app`), L1 LR (`+$55.05/app`), and XGBoost (`+$73.20/app`), and closely matching LightGBM (`+$76.65/app`).
- **PD Prior Correction (`50% → 5%` Retail Prior):** Under Bayes/King-Zeng log-odds shift (assuming stable $P(X \mid Y)$), break-even PD (`21.05%`) expands optimal approval from `18.8%` to `87.8%` with `5.93%` approved mean PD and `$266.89` EL per approved loan.
- **Feature-Level Sensitivity Testing (Not Macroeconomic Stress Testing):** Moderate bureau deterioration (`ERE -5`, `Util +10%`, `NeverDelq -3%`, `LGD 50%`) raises portfolio EL `+24.01%` (`PSI = 0.0629`); Severe deterioration (`ERE -10`, `Util +20%`, `NeverDelq -7%`, `LGD 55%`) raises EL `+52.08%` and drives Score PSI to `0.2737` (`Drift`).
- **Thin-File (`-9`) Segment Discovery:**
  - Standard Credit File (`n = 1,887`): `AUC = 0.8030`, `KS = 0.4779`, `Brier = 0.1808`, `approval = 18.71%`.
  - Thin / No Bureau Record `-9` (`n = 113`): **`AUC = 0.5159`**, `KS = 0.0317`, `Brier = 0.2458`, `approval = 0.0%` — proving quantitatively that a credit bureau scorecard cannot rank-order thin-file applicants and motivating a dedicated **Alternative Data / Cash-Flow / Payroll Underwriting Track** at TPBank.

---

## 7. Upstream Attribution vs Independent Contributions

- **Original Upstream (`src/skorecard/`):** Adapted from `ing-bank/skorecard` (**MIT License**, `Copyright (c) 2020 ING Bank N.V.`).
- **Modified Upstream:** Fixed critical `ScoreCardPoints` WoE ordinal-key mismatch & added unmapped-bucket `ValueError` guard; fixed `LogisticRegression` Fisher matrix `sample_weight` & regularization warning; fixed `report.py` IV formula & log guard; fixed `OrdinalCategoricalBucketer` index misalignment & mutable defaults; migrated to Python 3.13, `pandas 2.3`, and `scikit-learn 1.6` (`__sklearn_tags__` & MRO).
- **Independently Developed:** `src/credit_scorecard/math_reference.py` (11 first-principles NumPy/SciPy reference implementations), `sql/credit_risk_analytics.sql` + `sql_analytics.py`, `statistics.py`, `modeling.py` (6-model suite, non-negative constrained WoE LR, active-bagging Optuna CV, ablation, learning curves), `explainability.py`, `decisioning.py`, `tests/test_math_reference.py`, `tests/test_credit_scorecard_pipeline.py`, and all 4 executed scientific Jupyter notebooks.
