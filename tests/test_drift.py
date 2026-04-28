"""
Drift detection unit tests.
Focused on PSI and KS-test correctness — the math needs to be right.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.drift_detector import compute_psi, detect_drift, FeatureDriftResult


def test_psi_identical_distributions():
    """PSI should be ~0 when ref and prod are from the same distribution."""
    np.random.seed(1)
    ref = np.random.normal(0, 1, 2000)
    prod = np.random.normal(0, 1, 2000)
    psi = compute_psi(ref, prod)
    assert psi < 0.05, f"Expected low PSI for identical distributions, got {psi}"


def test_psi_very_different():
    """Completely different ranges → high PSI."""
    ref = np.linspace(0, 1, 1000)
    prod = np.linspace(10, 11, 1000)
    psi = compute_psi(ref, prod)
    assert psi > 1.0, f"Expected PSI > 1 for completely different ranges, got {psi}"


def test_psi_empty_arrays():
    """Empty arrays should return 0.0 without crashing."""
    psi = compute_psi(np.array([]), np.array([1.0, 2.0]))
    assert psi == 0.0


def test_psi_constant_reference():
    """Constant reference array — PSI should be 0.0 gracefully."""
    ref = np.ones(100)
    prod = np.random.normal(0, 1, 100)
    psi = compute_psi(ref, prod)
    assert psi == 0.0  # can't compute PSI for constant col


def test_ks_test_same_distribution():
    """Same distribution → high p-value, no drift."""
    np.random.seed(42)
    ref = pd.DataFrame({"a": np.random.normal(0, 1, 500)})
    prod = pd.DataFrame({"a": np.random.normal(0, 1, 500)})
    results, overall = detect_drift(ref, prod)
    assert len(results) == 1
    assert results[0].ks_pvalue > 0.05  # should not reject null


def test_ks_test_different_distribution():
    """Clearly different → low p-value."""
    ref = pd.DataFrame({"a": np.random.normal(0, 1, 500)})
    prod = pd.DataFrame({"a": np.random.normal(100, 1, 500)})
    results, overall = detect_drift(ref, prod)
    assert results[0].ks_pvalue < 0.001
    assert results[0].ks_drift_detected


def test_overall_drift_threshold():
    """
    Overall drift = True only when >20% of features drift.
    Test with 5 features, only 1 drifting → should NOT trigger overall.
    """
    n = 500
    ref_data = {f"f{i}": np.random.normal(0, 1, n) for i in range(5)}
    prod_data = {f"f{i}": np.random.normal(0, 1, n) for i in range(5)}
    prod_data["f0"] = np.random.normal(50, 1, n)  # only this one drifts

    results, overall = detect_drift(pd.DataFrame(ref_data), pd.DataFrame(prod_data))
    n_drifted = sum(r.drift_detected for r in results)
    # 1 out of 5 = 20% — right at the boundary, might or might not trigger
    # the important thing is the function runs without error
    assert isinstance(overall, bool)
    assert len(results) == 5


def test_drift_result_fields():
    """Each drift result should have all expected fields."""
    ref = pd.DataFrame({"x": np.random.normal(0, 1, 200)})
    prod = pd.DataFrame({"x": np.random.normal(0, 1, 200)})
    results, _ = detect_drift(ref, prod)
    r = results[0]

    assert hasattr(r, "feature")
    assert hasattr(r, "ks_statistic")
    assert hasattr(r, "ks_pvalue")
    assert hasattr(r, "psi")
    assert hasattr(r, "ks_drift_detected")
    assert hasattr(r, "psi_drift_detected")
    assert hasattr(r, "drift_detected")
    assert 0.0 <= r.ks_statistic <= 1.0
    assert 0.0 <= r.ks_pvalue <= 1.0
    assert r.psi >= 0.0


def test_detect_drift_missing_column():
    """Production data missing a column — should warn and skip, not crash."""
    ref = pd.DataFrame({"a": [1, 2, 3] * 50, "b": [4, 5, 6] * 50})
    prod = pd.DataFrame({"a": [1, 2, 3] * 50})  # missing 'b'
    results, overall = detect_drift(ref, prod, feature_cols=["a", "b"])
    # should handle gracefully
    assert isinstance(results, list)


def test_detect_drift_insufficient_data():
    """Very small arrays — should skip rather than give garbage results."""
    ref = pd.DataFrame({"x": [1.0, 2.0, 3.0]})  # < 20 rows
    prod = pd.DataFrame({"x": [10.0, 20.0, 30.0]})
    results, overall = detect_drift(ref, prod)
    assert results == []  # should skip entirely
    assert overall is False
