"""
MLflow manager — handles experiment tracking, logging metrics, and model registry.
All local, all free. Runs against mlflow server on localhost:5000 by default.

If MLflow server isn't running, we fall back to local file-based tracking
so the pipeline still works during development.
"""
import logging
import os
from pathlib import Path
from typing import Any, Optional

import mlflow
import mlflow.sklearn
import pandas as pd

from config.settings import (
    MLFLOW_EXPERIMENT_NAME,
    MLFLOW_MODEL_NAME,
    MLFLOW_TRACKING_URI,
    MODEL_DIR,
)
from pipeline.evaluator import EvalResult

logger = logging.getLogger(__name__)


def setup_mlflow() -> bool:
    """
    Connect to MLflow. Returns True if server is reachable, False if falling
    back to local file tracking. Either way, tracking will work.
    """
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        # quick sanity check — list experiments to see if server responds
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        logger.info(f"Connected to MLflow at {MLFLOW_TRACKING_URI}")
        return True
    except Exception as e:
        # fall back to local ./mlruns directory — this is fine for dev
        local_uri = f"file://{MODEL_DIR}/mlruns"
        logger.warning(f"MLflow server unreachable ({e}), falling back to {local_uri}")
        mlflow.set_tracking_uri(local_uri)
        mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)
        return False


def log_training_run(
    eval_result: EvalResult,
    model: Any,
    feature_engineer: Any,
    dataset_profile: dict,
    tags: Optional[dict] = None,
) -> str:
    """
    Log a single model run to MLflow. Returns the run_id.
    Logs metrics, params, the model artifact, and the feature engineer pickle.
    """
    setup_mlflow()

    with mlflow.start_run(run_name=eval_result.model_name) as run:
        run_id = run.info.run_id

        # log all evaluation metrics
        mlflow.log_metrics({
            "accuracy": eval_result.accuracy,
            "f1_score": eval_result.f1,
            "roc_auc": eval_result.roc_auc,
            "avg_precision": eval_result.avg_precision,
            "cv_auc_mean": eval_result.cv_auc_mean,
            "cv_auc_std": eval_result.cv_auc_std,
            "train_time_sec": eval_result.train_time_sec,
        })

        # dataset metadata as params — helpful for reproducibility
        mlflow.log_params({
            "model_type": eval_result.model_name,
            "n_rows": dataset_profile.get("n_rows", -1),
            "n_cols": dataset_profile.get("n_cols", -1),
            "missing_pct": dataset_profile.get("missing_pct_overall", 0),
        })

        if tags:
            mlflow.set_tags(tags)
        mlflow.set_tag("is_best", str(eval_result.is_best))

        # log the sklearn model
        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            registered_model_name=MLFLOW_MODEL_NAME if eval_result.is_best else None,
        )

        # save and log feature engineer as artifact
        fe_path = MODEL_DIR / f"feature_engineer_{run_id[:8]}.pkl"
        feature_engineer.save(fe_path)
        mlflow.log_artifact(str(fe_path), artifact_path="feature_engineer")

        logger.info(f"Logged run {run_id[:8]} for {eval_result.model_name}")

    return run_id


def log_all_runs(
    eval_results: list[EvalResult],
    trained_models_map: dict,  # {name: model_object}
    feature_engineer: Any,
    dataset_profile: dict,
) -> dict[str, str]:
    """Log all model runs. Returns {model_name: run_id}."""
    run_ids = {}
    for result in eval_results:
        model = trained_models_map.get(result.model_name)
        if model is None:
            logger.warning(f"Model object not found for {result.model_name} — skipping")
            continue
        run_id = log_training_run(
            eval_result=result,
            model=model,
            feature_engineer=feature_engineer,
            dataset_profile=dataset_profile,
            tags={"pipeline_version": "1.0.0"},
        )
        run_ids[result.model_name] = run_id
    return run_ids


def get_best_run() -> Optional[dict]:
    """
    Fetch the best run from the experiment (highest ROC-AUC).
    Returns a dict with run info, or None if no runs exist yet.
    """
    setup_mlflow()
    try:
        client = mlflow.tracking.MlflowClient()
        experiment = mlflow.get_experiment_by_name(MLFLOW_EXPERIMENT_NAME)
        if experiment is None:
            return None

        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            order_by=["metrics.roc_auc DESC"],
            max_results=1,
        )
        if not runs:
            return None

        best = runs[0]
        return {
            "run_id": best.info.run_id,
            "model_name": best.data.tags.get("mlflow.runName", "unknown"),
            "roc_auc": best.data.metrics.get("roc_auc"),
            "f1_score": best.data.metrics.get("f1_score"),
            "accuracy": best.data.metrics.get("accuracy"),
            "artifact_uri": best.info.artifact_uri,
        }
    except Exception as e:
        logger.error(f"Failed to fetch best run: {e}")
        return None
