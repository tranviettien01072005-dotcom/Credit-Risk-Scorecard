"""Data loading, stratified splitting, and credit-bureau special value handling."""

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
    """Load credit risk dataset from CSV or gzipped CSV and validate binary target (1 = Default/Bad)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found at {file_path}")

    df = pd.read_csv(file_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset columns: {list(df.columns)}")

    y = df[target_col].astype(int)
    unique_vals = set(y.unique())
    if not unique_vals.issubset({0, 1}) or len(unique_vals) < 2:
        raise ValueError(f"Target column '{target_col}' must be binary {{0, 1}}, got {unique_vals}")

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


def build_specials_dict(X: pd.DataFrame, special_codes: dict[str, list[Any]] | None) -> dict[str, dict[str, list[Any]]]:
    """Build skorecard-compatible per-column specials dictionary for codes present in X."""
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
    """Compute basic banking data quality statistics."""
    flat_specials = [v for vals in (special_codes or {}).values() for v in vals]
    special_rate = float(X.isin(flat_specials).to_numpy().mean()) if flat_specials else 0.0
    missing_rate = float(X.isna().to_numpy().mean())

    return {
        "n_rows": int(len(X)),
        "n_features": int(X.shape[1]),
        "default_rate": float(np.mean(y)),
        "missing_cell_rate": missing_rate,
        "special_code_cell_rate": special_rate,
    }
