"""
Data profiler — generates summary stats, missing value analysis, distributions.
This is the "data health check" step before we touch any features.
"""
import logging
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """
    Full profile of the dataset. Returns a dict the UI can render directly.
    Tries to be fast — no heavy operations here.
    """
    profile = {}

    # basic shape
    profile["n_rows"] = len(df)
    profile["n_cols"] = len(df.columns)
    profile["memory_mb"] = round(df.memory_usage(deep=True).sum() / 1e6, 2)

    # missing values — often the most important thing to know upfront
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    profile["missing"] = {
        col: {"count": int(missing[col]), "pct": float(missing_pct[col])}
        for col in df.columns
        if missing[col] > 0
    }
    profile["total_missing_cells"] = int(missing.sum())
    profile["missing_pct_overall"] = round(missing.sum() / (len(df) * len(df.columns)) * 100, 2)

    # per-column stats
    col_stats = {}
    for col in df.columns:
        series = df[col].dropna()
        dtype = str(df[col].dtype)
        n_unique = int(df[col].nunique())

        stat: dict[str, Any] = {
            "dtype": dtype,
            "n_unique": n_unique,
            "n_missing": int(df[col].isnull().sum()),
        }

        if pd.api.types.is_numeric_dtype(df[col]):
            stat.update({
                "mean": round(float(series.mean()), 4) if len(series) else None,
                "std": round(float(series.std()), 4) if len(series) else None,
                "min": round(float(series.min()), 4) if len(series) else None,
                "max": round(float(series.max()), 4) if len(series) else None,
                "p25": round(float(series.quantile(0.25)), 4) if len(series) else None,
                "p50": round(float(series.quantile(0.50)), 4) if len(series) else None,
                "p75": round(float(series.quantile(0.75)), 4) if len(series) else None,
                "skewness": round(float(stats.skew(series)), 4) if len(series) > 2 else None,
                "kurtosis": round(float(stats.kurtosis(series)), 4) if len(series) > 2 else None,
            })
            # flag potential outliers using IQR — simple but effective
            if len(series) > 0:
                q1, q3 = series.quantile(0.25), series.quantile(0.75)
                iqr = q3 - q1
                n_outliers = int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())
                stat["n_outliers_iqr"] = n_outliers
        else:
            # categorical column — show top values
            val_counts = series.value_counts()
            stat["top_values"] = val_counts.head(5).to_dict()
            stat["top_value"] = str(val_counts.index[0]) if len(val_counts) > 0 else None
            stat["top_value_freq"] = round(float(val_counts.iloc[0] / len(series) * 100), 2) if len(val_counts) > 0 else None

        col_stats[col] = stat

    profile["columns"] = col_stats

    # correlation matrix for numeric cols — useful for feature selection hints
    num_cols = df.select_dtypes(include="number").columns.tolist()
    if len(num_cols) >= 2:
        corr_matrix = df[num_cols].corr().round(3)
        profile["correlation_matrix"] = corr_matrix.to_dict()

        # flag highly correlated pairs (>0.85) — potential multicollinearity
        high_corr_pairs = []
        for i, c1 in enumerate(num_cols):
            for c2 in num_cols[i + 1:]:
                val = abs(corr_matrix.loc[c1, c2])
                if val > 0.85:
                    high_corr_pairs.append({"col1": c1, "col2": c2, "correlation": round(float(val), 3)})
        profile["high_correlation_pairs"] = high_corr_pairs

    logger.info(f"Profiling complete: {len(df)} rows, {profile['missing_pct_overall']}% missing overall")
    return profile
