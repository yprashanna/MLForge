"""
Feature engineering pipeline.
Handles: missing value imputation, encoding categorical columns,
         scaling numerical columns, basic feature selection.

Designed to be fit on train, transform on test/production — no leakage.
"""
import logging
import pickle
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OneHotEncoder, StandardScaler

from config.settings import MAX_CARDINALITY_FOR_OHE, MODEL_DIR

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Stateful transformer — fit it on training data, then use transform()
    for validation / production data. Saved as a pickle alongside the model.
    """

    def __init__(self, target_col: str, scale_method: str = "standard"):
        self.target_col = target_col
        self.scale_method = scale_method  # "standard" or "minmax"

        self._num_cols: list[str] = []
        self._cat_ohe_cols: list[str] = []  # low cardinality → one-hot
        self._cat_le_cols: list[str] = []   # high cardinality → label encode

        self._scaler = None
        self._ohe: Optional[OneHotEncoder] = None
        self._label_encoders: dict[str, LabelEncoder] = {}
        self._num_impute_vals: dict[str, float] = {}
        self._cat_impute_vals: dict[str, str] = {}
        self._selected_features: Optional[list[str]] = None
        self._ohe_feature_names: list[str] = []
        self.is_fitted = False

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "FeatureEngineer":
        """Fit everything on training data only."""
        logger.info("Fitting feature engineer...")

        # separate column types
        self._num_cols = X.select_dtypes(include="number").columns.tolist()
        cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        # split cat cols into OHE vs label-encode based on cardinality
        for col in cat_cols:
            n_unique = X[col].nunique()
            if n_unique <= MAX_CARDINALITY_FOR_OHE:
                self._cat_ohe_cols.append(col)
            else:
                # high cardinality — OHE would blow up the feature space
                self._cat_le_cols.append(col)

        # imputation values — median for numeric, mode for cat
        for col in self._num_cols:
            self._num_impute_vals[col] = float(X[col].median())
        for col in cat_cols:
            mode_val = X[col].mode()
            self._cat_impute_vals[col] = str(mode_val.iloc[0]) if len(mode_val) > 0 else "UNKNOWN"

        # fit scaler
        if self.scale_method == "minmax":
            self._scaler = MinMaxScaler()
        else:
            self._scaler = StandardScaler()
        # temporarily impute for fitting the scaler
        X_num = X[self._num_cols].fillna(self._num_impute_vals)
        self._scaler.fit(X_num)

        # fit OHE — handle_unknown='ignore' so prod data with new categories doesn't explode
        if self._cat_ohe_cols:
            self._ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
            X_cat_ohe = X[self._cat_ohe_cols].fillna({c: self._cat_impute_vals[c] for c in self._cat_ohe_cols})
            self._ohe.fit(X_cat_ohe)
            self._ohe_feature_names = list(self._ohe.get_feature_names_out(self._cat_ohe_cols))

        # fit label encoders
        for col in self._cat_le_cols:
            le = LabelEncoder()
            filled = X[col].fillna(self._cat_impute_vals[col]).astype(str)
            le.fit(filled)
            self._label_encoders[col] = le

        # feature selection — mutual info is more robust than f_classif for mixed data
        X_transformed = self._apply_transforms(X)
        selector = SelectKBest(score_func=mutual_info_classif, k="all")
        selector.fit(X_transformed, y)

        feature_names = X_transformed.columns.tolist()
        scores = dict(zip(feature_names, selector.scores_))
        # keep features with score above mean — rough but usually good enough
        mean_score = np.mean(selector.scores_)
        self._selected_features = [f for f, s in scores.items() if s >= mean_score * 0.3]

        # always keep at least 5 features — don't want to throw away too much
        if len(self._selected_features) < 5:
            top5 = sorted(scores, key=scores.get, reverse=True)[:5]
            self._selected_features = top5

        logger.info(f"Selected {len(self._selected_features)} features from {len(feature_names)} total")
        self.is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Apply fitted transforms. Call fit() first."""
        if not self.is_fitted:
            raise RuntimeError("Call fit() before transform()")
        X_t = self._apply_transforms(X)
        # filter to selected features — some might be missing in edge cases
        valid = [f for f in self._selected_features if f in X_t.columns]
        return X_t[valid]

    def fit_transform(self, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
        return self.fit(X, y).transform(X)

    def _apply_transforms(self, X: pd.DataFrame) -> pd.DataFrame:
        parts = []

        # numerical: impute + scale
        if self._num_cols:
            X_num = X[self._num_cols].copy()
            X_num = X_num.fillna(self._num_impute_vals)
            X_num_scaled = pd.DataFrame(
                self._scaler.transform(X_num),
                columns=self._num_cols,
                index=X.index,
            )
            parts.append(X_num_scaled)

        # one-hot encoded categoricals
        if self._cat_ohe_cols and self._ohe:
            X_cat = X[self._cat_ohe_cols].fillna({c: self._cat_impute_vals[c] for c in self._cat_ohe_cols})
            ohe_arr = self._ohe.transform(X_cat)
            ohe_df = pd.DataFrame(ohe_arr, columns=self._ohe_feature_names, index=X.index)
            parts.append(ohe_df)

        # label-encoded high-cardinality cols
        for col in self._cat_le_cols:
            le = self._label_encoders[col]
            filled = X[col].fillna(self._cat_impute_vals[col]).astype(str)
            # unseen labels during transform → map to 0 (the "unknown" bin)
            encoded = filled.map(lambda v: le.transform([v])[0] if v in le.classes_ else 0)
            parts.append(encoded.rename(f"{col}_le"))

        if not parts:
            raise ValueError("No columns to transform — check your dataset")

        return pd.concat(parts, axis=1)

    def save(self, path: Optional[Path] = None) -> Path:
        save_path = path or (MODEL_DIR / "feature_engineer.pkl")
        with open(save_path, "wb") as f:
            pickle.dump(self, f)
        logger.info(f"Feature engineer saved to {save_path}")
        return save_path

    @classmethod
    def load(cls, path: Path) -> "FeatureEngineer":
        with open(path, "rb") as f:
            return pickle.load(f)
