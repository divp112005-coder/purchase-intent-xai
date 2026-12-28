"""Leakage-free scikit-learn preprocessing pipeline and persistence helpers."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, RobustScaler

from src.config.settings import Settings, get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_preprocessor(settings: Settings | None = None) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric and categorical features.

    All categoricals—including integer-coded IDs (OperatingSystems, Browser,
    Region, TrafficType) and Weekend—are one-hot encoded with
    ``handle_unknown="ignore"``. Heavily right-skewed duration and page-value
    columns receive ``log1p`` followed by ``RobustScaler``; remaining numeric
    columns receive ``RobustScaler``.

    Args:
        settings: Optional ``Settings`` instance. Defaults to ``get_settings()``.

    Returns:
        Unfitted ``ColumnTransformer`` ready to be placed inside a ``Pipeline``.
    """
    cfg = settings or get_settings()

    log1p_numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
            ("scaler", RobustScaler()),
        ]
    )

    other_numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )

    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("log1p_num", log1p_numeric_pipe, list(cfg.data.log1p_numeric_columns)),
            ("other_num", other_numeric_pipe, list(cfg.data.other_numeric_columns)),
            ("cat", categorical_pipe, list(cfg.data.categorical_columns)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_preprocessing_pipeline(settings: Settings | None = None) -> Pipeline:
    """Wrap the ColumnTransformer in a scikit-learn Pipeline."""
    return Pipeline(steps=[("preprocessor", build_preprocessor(settings))])


def build_model_pipeline(
    estimator: BaseEstimator,
    settings: Settings | None = None,
) -> Pipeline:
    """Combine the unfitted preprocessor and an estimator into one Pipeline.

    Keeping preprocessing inside the same ``Pipeline`` as the estimator ensures
    that cross-validation fits encoders and scalers strictly per fold, preventing
    any data leakage.

    Args:
        estimator: Unfitted scikit-learn-compatible classifier.
        settings: Optional ``Settings`` instance.

    Returns:
        Unfitted ``Pipeline`` with ``preprocessor`` and ``model`` steps.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(settings)),
            ("model", estimator),
        ]
    )


def save_pipeline(pipeline: Pipeline, path: Path | str) -> Path:
    """Persist a fitted pipeline artifact to disk using joblib.

    Args:
        pipeline: Fitted ``Pipeline`` object.
        path: Destination file path.

    Returns:
        Resolved ``Path`` where the artifact was written.
    """
    resolved_path = Path(path).resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, resolved_path)
    logger.info("Saved pipeline artifact to %s", resolved_path)
    return resolved_path


def load_pipeline(path: Path | str) -> Pipeline:
    """Load a persisted pipeline artifact from disk.

    Args:
        path: Path to the saved joblib artifact.

    Returns:
        Loaded ``Pipeline`` instance.

    Raises:
        FileNotFoundError: If the artifact file does not exist.
    """
    resolved_path = Path(path).resolve()
    if not resolved_path.exists() or not resolved_path.is_file():
        logger.error("Pipeline artifact not found at %s", resolved_path)
        raise FileNotFoundError(f"Pipeline artifact not found: {resolved_path}")

    pipeline = joblib.load(resolved_path)
    logger.info("Loaded pipeline artifact from %s", resolved_path)
    return pipeline
