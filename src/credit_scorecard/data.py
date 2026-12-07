"""Data loading, strict validation, stratified splitting, and credit-bureau special value handling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


@dataclass
class DatasetSplit:
    """Container for stratified Train / Validation / Test splits."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def load_dataset(
    path: str | Path,
    target_col: str,
    *,
    invert_target: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Load credit risk dataset and strictly validate target BEFORE casting to int."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at {file_path}")

    df = pd.read_csv(file_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset columns: {list(df.columns)}")

    raw_y = df[target_col]
    if raw_y.isna().any():
        raise ValueError(f"Target column '{target_col}' contains {int(raw_y.isna().sum())} missing values.")
    if not pd.api.types.is_numeric_dtype(raw_y):
        raise ValueError(f"Target column '{target_col}' must be numeric binary {{0, 1}}, got dtype {raw_y.dtype}.")
    unique_raw = set(raw_y.unique().tolist())
    if not unique_raw.issubset({0, 1, 0.0, 1.0}) or len({int(v) for v in unique_raw}) < 2:
        raise ValueError(
            f"Target column '{target_col}' must contain strictly binary values {{0, 1}}, got {unique_raw}."
        )

    y = raw_y.astype(int)
    if invert_target:
        y = 1 - y

    X = df.drop(columns=[target_col]).copy()
    return X, y


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    val_size: float = 0.20,
    test_size: float = 0.20,
    random_state: int = 42,
) -> DatasetSplit:
    """Create stratified train / validation / test splits."""
    if not (0.0 < val_size < 0.5 and 0.0 < test_size < 0.5 and val_size + test_size < 0.9):
        raise ValueError(f"Invalid split ratios: val_size={val_size}, test_size={test_size}")

    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=relative_val_size, stratify=y_dev, random_state=random_state
    )

    return DatasetSplit(
        X_train=X_train.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        X_val=X_val.reset_index(drop=True),
        y_val=y_val.reset_index(drop=True),
        X_test=X_test.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
    )


def build_specials_dict(
    X: pd.DataFrame,
    special_codes: dict[str, list[Any]] | None,
) -> dict[str, dict[str, list[Any]]]:
    """Build skorecard-compatible per-column specials dictionary using only codes present in X (fit on train only)."""
    if not special_codes:
        return {}

    specials: dict[str, dict[str, list[Any]]] = {}
    for col in X.columns:
        col_specials: dict[str, list[Any]] = {}
        col_values = set(X[col].dropna().unique().tolist())
        for label, codes in special_codes.items():
            present = [c for c in codes if c in col_values]
            if present:
                col_specials[label] = present
        if col_specials:
            specials[col] = col_specials
    return specials


def summarize_data_quality(
    X: pd.DataFrame,
    y: pd.Series,
    special_codes: dict[str, list[Any]] | None = None,
) -> dict[str, Any]:
    """Compute banking data quality & integrity audit (duplicates, missing, known & unseen negative codes)."""
    flat_specials = [v for vals in (special_codes or {}).values() for v in vals]
    known_special_set = set(flat_specials)
    special_rate = float(X.isin(flat_specials).to_numpy().mean()) if flat_specials else 0.0
    missing_rate = float(X.isna().to_numpy().mean())

    num_vals = X.select_dtypes(include=[np.number]).to_numpy()
    unseen_negatives = sorted({float(v) for v in num_vals[num_vals < 0] if v not in known_special_set})

    all_neg9_mask = (X == -9).all(axis=1)
    n_all_neg9 = int(all_neg9_mask.sum())
    n_dup_non_neg9 = int(X.loc[~all_neg9_mask].duplicated().sum())

    return {
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "default_rate": float(np.mean(y)),
        "missing_cell_rate": missing_rate,
        "special_code_cell_rate": special_rate,
        "all_neg9_no_bureau_rows": n_all_neg9,
        "non_special_duplicate_feature_rows": n_dup_non_neg9,
        "unseen_negative_codes": unseen_negatives,
    }
