"""
Model loader — loads the best model artifact from MLflow registry,
or falls back to local pickle if MLflow isn't available.

Called once at FastAPI startup — model stays in memory for low-latency inference.
"""
import logging
import pickle
from pathlib import Path
from typing import Any, Optional, Tuple

import mlflow
import mlflow.sklearn

from config.settings import MLFLOW_MODEL_NAME, MLFLOW_TRACKING_URI, MODEL_DIR
from pipeline.feature_engineering import FeatureEngineer

logger = logging.getLogger(__name__)


def load_model_from_mlflow() -> Tuple[Optional[Any], Optional[FeatureEngineer]]:
    """
    Tries to load the latest production model from MLflow registry.
    Falls back to None, None on failure — caller should handle this.
    """
    try:
        mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
        client = mlflow.tracking.MlflowClient()

        # get the latest version in any stage
        versions = client.get_latest_versions(MLFLOW_MODEL_NAME)
        if not versions:
            logger.warning("No model versions found in MLflow registry")
            return None, None

        # prefer Production stage, else grab latest
        prod_versions = [v for v in versions if v.current_stage == "Production"]
        best_version = prod_versions[0] if prod_versions else versions[-1]

        model_uri = f"models:/{MLFLOW_MODEL_NAME}/{best_version.version}"
        logger.info(f"Loading model from {model_uri}")
        model = mlflow.sklearn.load_model(model_uri)

        # load corresponding feature engineer from the run's artifacts
        run_id = best_version.run_id
        fe = _load_feature_engineer_from_run(client, run_id)

        return model, fe

    except Exception as e:
        logger.error(f"Failed to load from MLflow: {e}")
        return None, None


def _load_feature_engineer_from_run(client, run_id: str) -> Optional[FeatureEngineer]:
    """Download and unpickle the feature engineer artifact for a given run."""
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            local_path = client.download_artifacts(run_id, "feature_engineer", tmpdir)
            # find the .pkl file
            pkl_files = list(Path(local_path).glob("*.pkl"))
            if not pkl_files:
                logger.warning("No feature engineer pkl found in artifacts")
                return None
            with open(pkl_files[0], "rb") as f:
                return pickle.load(f)
    except Exception as e:
        logger.warning(f"Could not load feature engineer from MLflow: {e}")
        return None


def load_model_local() -> Tuple[Optional[Any], Optional[FeatureEngineer]]:
    """
    Last-resort local file loading. Looks for the newest pkl files
    in the models/ directory.
    """
    model_files = sorted(MODEL_DIR.glob("*.pkl"), key=lambda p: p.stat().st_mtime)
    fe_files = sorted(MODEL_DIR.glob("feature_engineer*.pkl"), key=lambda p: p.stat().st_mtime)

    model = None
    fe = None

    # try loading the most recently saved model pkl
    for f in reversed(model_files):
        if "feature_engineer" in f.name:
            continue
        try:
            with open(f, "rb") as fh:
                model = pickle.load(fh)
            logger.info(f"Loaded model from local: {f.name}")
            break
        except Exception:
            continue

    if fe_files:
        try:
            with open(fe_files[-1], "rb") as fh:
                fe = pickle.load(fh)
            logger.info(f"Loaded feature engineer from local: {fe_files[-1].name}")
        except Exception as e:
            logger.warning(f"Could not load local feature engineer: {e}")

    return model, fe


def get_model_and_fe() -> Tuple[Any, FeatureEngineer]:
    """
    Main entry point — tries MLflow first, then local.
    Raises RuntimeError if nothing can be loaded (need to train first).
    """
    model, fe = load_model_from_mlflow()
    if model is None:
        logger.info("MLflow load failed — trying local files")
        model, fe = load_model_local()

    if model is None:
        raise RuntimeError(
            "No trained model found. Run the training pipeline first: make train"
        )
    if fe is None:
        raise RuntimeError(
            "Model loaded but feature engineer missing — pipeline integrity issue"
        )

    return model, fe
