"""
Drift detection — KS test and PSI for numerical features.
scipy's ks_2samp is surprisingly fast for this even on large arrays.

Reference: https://www.sciencedirect.com/science/article/pii/S2213716521000928
PSI formula from banking/insurance industry standard practice.
"""
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import stats

from config.settings import KS_THRESHOLD, PSI_THRESHOLD

logger = logging.getLogger(__name__)


@dataclass
class FeatureDriftResult:
    feature: str
    ks_statistic: float
    ks_pvalue: float
    psi: float
    ks_drift_detected: bool
    psi_drift_detected: bool
    drift_detected: bool  # True if either test flags it


def compute_psi(reference: np.ndarray, production: np.ndarray, n_bins: int = 10) -> float:
    """
    Population Stability Index — industry standard for detecting covariate shift.
    PSI < 0.1: no drift
    0.1 < PSI < 0.2: mild drift, monitor
    PSI > 0.2: significant drift, retrain

    Using equal-width bins based on reference distribution.
    """
    ref = reference[~np.isnan(reference)]
    prod = production[~np.isnan(production)]

    if len(ref) == 0 or len(prod) == 0:
        return 0.0

    # define bin edges from reference — not production!
    # this is the right approach since reference is the "expected" distribution
    min_val = ref.min()
    max_val = ref.max()

    if min_val == max_val:
        return 0.0  # constant column, can't compute PSI meaningfully

    bin_edges = np.linspace(min_val, max_val, n_bins + 1)
    bin_edges[0] -= 1e-9  # ensure min is included
    bin_edges[-1] += 1e-9  # ensure max is included

    ref_counts, _ = np.histogram(ref, bins=bin_edges)
    prod_counts, _ = np.histogram(prod, bins=bin_edges)

    # normalize to proportions — add small epsilon to avoid log(0)
    ref_pct = ref_counts / len(ref) + 1e-8
    prod_pct = prod_counts / len(prod) + 1e-8

    psi = np.sum((prod_pct - ref_pct) * np.log(prod_pct / ref_pct))
    return round(float(psi), 5)


def detect_drift(
    reference_df: pd.DataFrame,
    production_df: pd.DataFrame,
    feature_cols: Optional[list[str]] = None,
) -> tuple[list[FeatureDriftResult], bool]:
    """
    Run KS test + PSI on each numeric feature.
    Returns (per_feature_results, overall_drift_detected).

    overall_drift_detected = True if more than 20% of features show drift.
    That threshold prevents false alarms from a single noisy feature.
    """
    if feature_cols is None:
        # only check numeric columns — cat drift needs different approach
        feature_cols = reference_df.select_dtypes(include="number").columns.tolist()

    if not feature_cols:
        logger.warning("No numeric features to check for drift")
        return [], False

    results: list[FeatureDriftResult] = []

    for feat in feature_cols:
        if feat not in reference_df.columns or feat not in production_df.columns:
            logger.warning(f"Feature '{feat}' not in both dataframes — skipping")
            continue

        ref_vals = reference_df[feat].dropna().values
        prod_vals = production_df[feat].dropna().values

        if len(ref_vals) < 20 or len(prod_vals) < 20:
            logger.debug(f"Not enough data for '{feat}' drift check — skipping")
            continue

        # KS test — two-sample, non-parametric, fast
        ks_stat, ks_pval = stats.ks_2samp(ref_vals, prod_vals)
        psi_val = compute_psi(ref_vals, prod_vals)

        ks_drift = ks_pval < KS_THRESHOLD
        psi_drift = psi_val > PSI_THRESHOLD
        any_drift = ks_drift or psi_drift

        results.append(FeatureDriftResult(
            feature=feat,
            ks_statistic=round(float(ks_stat), 5),
            ks_pvalue=round(float(ks_pval), 5),
            psi=psi_val,
            ks_drift_detected=ks_drift,
            psi_drift_detected=psi_drift,
            drift_detected=any_drift,
        ))

        if any_drift:
            logger.warning(
                f"Drift detected in '{feat}': KS p={ks_pval:.4f}, PSI={psi_val:.4f}"
            )

    # overall flag — don't panic on one feature, but if >20% show drift, act
    n_drifted = sum(r.drift_detected for r in results)
    drift_ratio = n_drifted / len(results) if results else 0
    overall_drift = drift_ratio > 0.20

    if overall_drift:
        logger.warning(
            f"OVERALL DRIFT DETECTED: {n_drifted}/{len(results)} features ({drift_ratio:.1%})"
        )

    return results, overall_drift


def summarize_drift(results: list[FeatureDriftResult]) -> pd.DataFrame:
    """Turn drift results into a display-ready DataFrame."""
    rows = []
    for r in results:
        rows.append({
            "Feature": r.feature,
            "KS Statistic": r.ks_statistic,
            "KS p-value": r.ks_pvalue,
            "PSI": r.psi,
            "KS Drift": "⚠️ YES" if r.ks_drift_detected else "✓ NO",
            "PSI Drift": "⚠️ YES" if r.psi_drift_detected else "✓ NO",
            "Overall": "🚨 DRIFT" if r.drift_detected else "✓ OK",
        })
    return pd.DataFrame(rows)
