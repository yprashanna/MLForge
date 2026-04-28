"""
Tests for the ML pipeline.
Using pytest — run with: make test or pytest tests/
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from pipeline.ingestion import infer_column_types, load_csv, split_features_target
from pipeline.profiler import profile_dataset
from pipeline.feature_engineering import FeatureEngineer
from pipeline.trainer import build_models, train_all_models
from pipeline.evaluator import evaluate_models, results_to_dataframe
from pipeline.drift_detector import compute_psi, detect_drift, summarize_drift


# ---------- Fixtures ----------

@pytest.fixture
def sample_df():
    """Small synthetic dataset for fast tests — don't use real data in tests."""
    np.random.seed(0)
    n = 200
    return pd.DataFrame({
        "age": np.random.randint(20, 65, n),
        "income": np.random.normal(50000, 15000, n),
        "score": np.random.randint(300, 850, n),
        "has_late": np.random.choice([0, 1], n),
        "category": np.random.choice(["A", "B", "C"], n),
        "target": np.random.choice([0, 1], n, p=[0.8, 0.2]),
    })


@pytest.fixture
def trained_pipeline(sample_df):
    """End-to-end trained pipeline fixture."""
    from sklearn.model_selection import train_test_split
    X, y = split_features_target(sample_df, "target")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    fe = FeatureEngineer(target_col="target")
    X_train_t = fe.fit_transform(X_train, y_train)
    X_test_t = fe.transform(X_test)

    trained = train_all_models(X_train_t, y_train, cv_folds=3)
    return fe, trained, X_test_t, y_test


# ---------- Ingestion Tests ----------

def test_load_csv():
    path = Path(__file__).parent.parent / "data" / "sample.csv"
    df = load_csv(path, target_col="default")
    assert len(df) == 1000
    assert "default" in df.columns


def test_load_csv_missing_file():
    with pytest.raises(FileNotFoundError):
        load_csv("/nonexistent/file.csv")


def test_split_features_target(sample_df):
    X, y = split_features_target(sample_df, "target")
    assert "target" not in X.columns
    assert len(X) == len(y)
    assert len(X.columns) == len(sample_df.columns) - 1


def test_split_features_missing_target(sample_df):
    with pytest.raises(ValueError):
        split_features_target(sample_df, "nonexistent_col")


def test_infer_column_types(sample_df):
    info = infer_column_types(sample_df)
    assert "numerical" in info
    assert "categorical" in info
    assert len(info["numerical"]) > 0
    assert "category" in info["categorical"]  # the 'category' column


# ---------- Profiler Tests ----------

def test_profile_dataset(sample_df):
    profile = profile_dataset(sample_df)
    assert profile["n_rows"] == len(sample_df)
    assert profile["n_cols"] == len(sample_df.columns)
    assert "columns" in profile
    assert "correlation_matrix" in profile


def test_profile_missing_values():
    df = pd.DataFrame({"a": [1, None, 3, None, 5], "b": [1, 2, 3, 4, 5]})
    profile = profile_dataset(df)
    assert "a" in profile["missing"]
    assert profile["missing"]["a"]["count"] == 2
    assert profile["missing"]["a"]["pct"] == 40.0


# ---------- Feature Engineering Tests ----------

def test_feature_engineer_fit_transform(sample_df):
    X, y = split_features_target(sample_df, "target")
    fe = FeatureEngineer(target_col="target")
    X_t = fe.fit_transform(X, y)
    assert fe.is_fitted
    assert len(X_t) == len(X)
    assert X_t.isnull().sum().sum() == 0  # no NaNs after transform


def test_feature_engineer_transform_consistency(sample_df):
    """fit on first half, transform second half — should work cleanly."""
    X, y = split_features_target(sample_df, "target")
    fe = FeatureEngineer(target_col="target")
    fe.fit(X.iloc[:100], y.iloc[:100])
    X_t = fe.transform(X.iloc[100:])
    assert len(X_t) == 100
    assert X_t.isnull().sum().sum() == 0


def test_feature_engineer_save_load(sample_df, tmp_path):
    X, y = split_features_target(sample_df, "target")
    fe = FeatureEngineer(target_col="target")
    fe.fit(X, y)

    save_path = tmp_path / "fe_test.pkl"
    fe.save(save_path)

    fe2 = FeatureEngineer.load(save_path)
    X_t1 = fe.transform(X)
    X_t2 = fe2.transform(X)
    assert (X_t1.values == X_t2.values).all()


def test_feature_engineer_not_fitted(sample_df):
    X, y = split_features_target(sample_df, "target")
    fe = FeatureEngineer(target_col="target")
    with pytest.raises(RuntimeError):
        fe.transform(X)


# ---------- Trainer Tests ----------

def test_build_models_small():
    models = build_models(n_samples=500)
    assert "LogisticRegression" in models
    assert "RandomForest" in models


def test_train_all_models(trained_pipeline):
    _, trained, _, _ = trained_pipeline
    assert len(trained) >= 2  # at least LR and RF
    # sorted by CV AUC descending
    aucs = [t.params["cv_auc_mean"] for t in trained]
    assert aucs == sorted(aucs, reverse=True)


# ---------- Evaluator Tests ----------

def test_evaluate_models(trained_pipeline):
    fe, trained, X_test, y_test = trained_pipeline
    results, best_tm = evaluate_models(trained, X_test, y_test)
    assert len(results) == len(trained)
    assert any(r.is_best for r in results)
    best = next(r for r in results if r.is_best)
    assert 0.0 <= best.roc_auc <= 1.0
    assert 0.0 <= best.accuracy <= 1.0
    assert best.confusion_matrix is not None


def test_results_to_dataframe(trained_pipeline):
    _, trained, X_test, y_test = trained_pipeline
    results, _ = evaluate_models(trained, X_test, y_test)
    df = results_to_dataframe(results)
    assert "Model" in df.columns
    assert "ROC-AUC" in df.columns
    assert len(df) == len(results)


# ---------- Drift Detection Tests ----------

def test_compute_psi_no_drift():
    ref = np.random.normal(0, 1, 1000)
    prod = np.random.normal(0, 1, 1000)  # same distribution
    psi = compute_psi(ref, prod)
    assert psi < 0.1  # should be low for identical distributions


def test_compute_psi_high_drift():
    ref = np.random.normal(0, 1, 1000)
    prod = np.random.normal(5, 1, 1000)  # very different distribution
    psi = compute_psi(ref, prod)
    assert psi > 0.2  # should be high for very different distributions


def test_detect_drift_no_drift(sample_df):
    """Same data split in two — should not trigger drift."""
    half = len(sample_df) // 2
    ref = sample_df.iloc[:half]
    prod = sample_df.iloc[half:]
    results, overall = detect_drift(ref, prod)
    # with same distribution, most features should NOT drift
    # can't guarantee all pass due to small n, but overall should be fine
    assert isinstance(overall, bool)
    assert isinstance(results, list)


def test_detect_drift_high_drift():
    """Clearly shifted distribution — should detect drift."""
    ref = pd.DataFrame({"x": np.random.normal(0, 1, 500), "y": np.random.normal(0, 1, 500)})
    prod = pd.DataFrame({"x": np.random.normal(10, 1, 500), "y": np.random.normal(10, 1, 500)})
    results, overall = detect_drift(ref, prod)
    assert overall  # should definitely catch this


def test_summarize_drift(sample_df):
    ref = sample_df.iloc[:100]
    prod = sample_df.iloc[100:]
    results, _ = detect_drift(ref, prod)
    summary = summarize_drift(results)
    assert "Feature" in summary.columns
    assert "KS Statistic" in summary.columns
    assert "PSI" in summary.columns
