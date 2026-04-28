"""
Data ingestion — load CSV, do basic sanity checks, return a clean raw_df.
Not doing any feature engineering here, just getting data into a usable state.
"""
import logging
from pathlib import Path
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)


def load_csv(filepath: str | Path, target_col: Optional[str] = None) -> pd.DataFrame:
    """
    Load a CSV and do the bare minimum to make it usable.
    Returns raw_df — callers downstream will do the heavy lifting.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found at {filepath}")

    raw_df = pd.read_csv(filepath)
    logger.info(f"Loaded {len(raw_df)} rows × {len(raw_df.columns)} cols from {filepath.name}")

    if raw_df.empty:
        raise ValueError("Loaded an empty dataframe — check your CSV")

    # warn but don't crash on duplicate rows — user might know something we don't
    n_dupes = raw_df.duplicated().sum()
    if n_dupes > 0:
        logger.warning(f"{n_dupes} duplicate rows found — keeping them for now")

    if target_col and target_col not in raw_df.columns:
        raise ValueError(
            f"Target column '{target_col}' not in dataset. "
            f"Available columns: {list(raw_df.columns)}"
        )

    return raw_df


def split_features_target(df: pd.DataFrame, target_col: str):
    """Split into X and y. Simple but keeping it as a function so callers
    don't have to remember the column-dropping pattern."""
    if target_col not in df.columns:
        raise ValueError(f"'{target_col}' not found in dataframe")

    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def infer_column_types(df: pd.DataFrame) -> dict:
    """
    Figure out which columns are numerical vs categorical.
    Pandas dtypes are a decent starting point but object cols with
    low cardinality are almost always categorical even if they look numeric.
    """
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    # also catch integer columns that are really binary flags / categories
    binary_cols = [c for c in num_cols if df[c].dropna().isin([0, 1]).all() and df[c].nunique() <= 2]
    # don't remove binary cols from num_cols — encoders handle them fine as-is

    col_info = {
        "numerical": num_cols,
        "categorical": cat_cols,
        "binary": binary_cols,
        "n_rows": len(df),
        "n_cols": len(df.columns),
    }
    logger.info(f"Column types → numerical: {len(num_cols)}, categorical: {len(cat_cols)}, binary: {len(binary_cols)}")
    return col_info
