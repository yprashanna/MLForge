"""
Evaluator — computes accuracy, F1, AUC-ROC, confusion matrix for each model.
Picks the winner based on AUC (more informative than accuracy for imbalanced data).
"""
import logging
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

from pipeline.trainer import TrainedModel

logger = logging.getLogger(__name__)


@dataclass
class EvalResult:
    model_name: str
    accuracy: float
    f1: float
    roc_auc: float
    avg_precision: float
    confusion_matrix: list  # 2d list — JSON serializable
    train_time_sec: float
    cv_auc_mean: float
    cv_auc_std: float
    is_best: bool = False


def evaluate_models(
    trained_models: list[TrainedModel],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[list[EvalResult], TrainedModel]:
    """
    Evaluate all trained models on the held-out test set.
    Returns (all_results, best_model).

    Using AUC-ROC as the primary ranking metric — it handles class imbalance
    better than accuracy and is the standard for credit/churn models.
    """
    results: list[EvalResult] = []

    for tm in trained_models:
        try:
            y_pred = tm.model.predict(X_test)

            # some models expose predict_proba, some don't — fall back to decision function
            if hasattr(tm.model, "predict_proba"):
                y_score = tm.model.predict_proba(X_test)[:, 1]
            elif hasattr(tm.model, "decision_function"):
                y_score = tm.model.decision_function(X_test)
            else:
                y_score = y_pred.astype(float)

            acc = round(float(accuracy_score(y_test, y_pred)), 4)
            f1 = round(float(f1_score(y_test, y_pred, average="binary", zero_division=0)), 4)
            auc = round(float(roc_auc_score(y_test, y_score)), 4)
            ap = round(float(average_precision_score(y_test, y_score)), 4)
            cm = confusion_matrix(y_test, y_pred).tolist()

            r = EvalResult(
                model_name=tm.name,
                accuracy=acc,
                f1=f1,
                roc_auc=auc,
                avg_precision=ap,
                confusion_matrix=cm,
                train_time_sec=tm.train_time_sec,
                cv_auc_mean=tm.params.get("cv_auc_mean", 0.0),
                cv_auc_std=tm.params.get("cv_auc_std", 0.0),
            )
            results.append(r)
            logger.info(
                f"{tm.name}: acc={acc:.4f}  f1={f1:.4f}  auc={auc:.4f}  ap={ap:.4f}"
            )

        except Exception as e:
            logger.error(f"Evaluation failed for {tm.name}: {e}")

    if not results:
        raise RuntimeError("All model evaluations failed")

    # rank by AUC — if tie, prefer higher F1 (better at minority class)
    results.sort(key=lambda r: (r.roc_auc, r.f1), reverse=True)
    best_result = results[0]
    best_result.is_best = True

    # find the corresponding TrainedModel object
    best_tm = next(tm for tm in trained_models if tm.name == best_result.model_name)

    logger.info(f"Best model: {best_tm.name} (AUC={best_result.roc_auc:.4f})")
    return results, best_tm


def results_to_dataframe(results: list[EvalResult]) -> pd.DataFrame:
    """Convert evaluation results to a pandas DataFrame for display."""
    rows = []
    for r in results:
        rows.append({
            "Model": r.model_name,
            "Accuracy": r.accuracy,
            "F1 Score": r.f1,
            "ROC-AUC": r.roc_auc,
            "Avg Precision": r.avg_precision,
            "CV AUC (mean)": r.cv_auc_mean,
            "CV AUC (std)": r.cv_auc_std,
            "Train Time (s)": r.train_time_sec,
            "Best": "✓" if r.is_best else "",
        })
    return pd.DataFrame(rows)
