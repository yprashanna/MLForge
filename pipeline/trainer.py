"""
Trainer — fits LogisticRegression, RandomForest, XGBoost, LightGBM.
Returns all fitted models so the evaluator can pick the best one.

Deliberately keeping hyperparams sane but not optimised — add Optuna later
if you want to spend the compute budget.
# TODO: add optuna hyperparameter search as an optional flag
"""
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score

logger = logging.getLogger(__name__)

# lazy imports for optional heavy deps — if user doesn't have xgb/lgbm we
# still want the rest of the platform to work
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    logger.warning("XGBoost not installed — skipping XGBClassifier")

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False
    logger.warning("LightGBM not installed — skipping LGBMClassifier")


@dataclass
class TrainedModel:
    name: str
    model: Any
    train_time_sec: float
    params: dict = field(default_factory=dict)


def build_models(n_samples: int) -> dict[str, Any]:
    """
    Returns a dict of {name: unfitted_model}.
    Tweak params based on dataset size — xgboost tends to overfit
    on small datasets so we cap depth and increase min_child_weight.
    """
    small = n_samples < 2000

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000,
            C=0.1 if small else 1.0,
            solver="lbfgs",
            random_state=42,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=100 if small else 200,
            max_depth=8 if small else 15,
            min_samples_leaf=5 if small else 2,
            n_jobs=-1,
            random_state=42,
        ),
    }

    if HAS_XGB:
        models["XGBoost"] = xgb.XGBClassifier(
            n_estimators=100 if small else 300,
            max_depth=4 if small else 6,  # cap depth to avoid overfitting
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=5 if small else 3,
            eval_metric="logloss",
            use_label_encoder=False,
            verbosity=0,
            random_state=42,
        )

    if HAS_LGB:
        models["LightGBM"] = lgb.LGBMClassifier(
            n_estimators=100 if small else 300,
            max_depth=4 if small else 6,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20 if small else 10,
            verbosity=-1,  # silence the annoying lgbm logs
            random_state=42,
        )

    return models


def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = 5,
) -> list[TrainedModel]:
    """
    Train every model and do a quick CV to surface the best candidate
    before we even get to the evaluator.
    Returns list of TrainedModel sorted by CV AUC descending.
    """
    models = build_models(len(X_train))
    results: list[TrainedModel] = []

    for name, model in models.items():
        logger.info(f"Training {name}...")
        t0 = time.time()

        # stratified CV for reliable AUC estimate — single train/test split
        # is too noisy for small datasets
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=42)
        try:
            cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
            logger.info(f"  {name} CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        except Exception as e:
            logger.warning(f"  CV failed for {name}: {e} — will still train on full set")
            cv_scores = np.array([0.0])

        # fit on the full training set
        model.fit(X_train, y_train)
        elapsed = time.time() - t0

        results.append(
            TrainedModel(
                name=name,
                model=model,
                train_time_sec=round(elapsed, 2),
                params={
                    "cv_auc_mean": round(float(cv_scores.mean()), 4),
                    "cv_auc_std": round(float(cv_scores.std()), 4),
                    "cv_folds": cv_folds,
                    "n_train_samples": len(X_train),
                    "n_features": X_train.shape[1],
                },
            )
        )
        logger.info(f"  {name} trained in {elapsed:.1f}s")

    # sort by CV AUC so evaluator gets them in priority order
    results.sort(key=lambda r: r.params.get("cv_auc_mean", 0), reverse=True)
    return results
