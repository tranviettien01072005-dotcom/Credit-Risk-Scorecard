---
hide:
  - toc
---

# Credit Risk Scorecard

A scikit-learn compatible Python toolkit for end-to-end **Credit Risk Scorecard** development, validation, and model governance.

Scorecards are interpretable Logistic Regression models built on top of binned (bucketed) features and Weight-of-Evidence (WoE) encoding, widely used in retail and corporate banking for credit decisioning under Basel/IRB standards.

## Features

- Two-stage automated bucketing (`BucketingProcess`) inside scikit-learn pipelines with monotonic optimal binning, special values, and missing value treatments.
- Extended `LogisticRegression` with coefficient standard errors, z-statistics, and p-values.
- Master Scale (PDO) scorecard point conversion and per-applicant Reason Codes.
- Automated Model Validation pipeline: AUC, Gini, KS Statistic, PSI (Feature & Score), Calibration, Cutoff Strategy, and Champion vs Challenger benchmarking.
- Plots, YAML bucket governance export, and automated Markdown/HTML validation reports.

## Quick Demo

```python
import pandas as pd
from skorecard.bucketers import EqualWidthBucketer

df = pd.DataFrame({"column": range(100)})

ewb = EqualWidthBucketer(n_bins=5)
ewb.fit_transform(df)
ewb.bucket_table("column")
```

## Installation

```shell
uv sync --extra dev
```
