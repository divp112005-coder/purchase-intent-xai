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
from src.features.engineering import BehaviouralFeatureEngineer
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_preprocessor(
    settings: Settings | None = None,
    include_engineered: bool = True,
) -> ColumnTransformer:
    """Build an unfitted ColumnTransformer for numeric and categorical features.

    All categoricals—including integer-coded IDs (OperatingSystems, Browser,
    Region, TrafficType) and Weekend—are one-hot encoded with
    ``handle_unknown="ignore"``. Heavily right-skewed duration and page-value
    columns receive ``log1p`` followed by ``RobustScaler``; remaining numeric
    columns receive ``RobustScaler``.

    Args:
        settings: Optional ``Settings`` instance. Defaults to ``get_settings()``.
        include_engineered: Whether to include engineered behavioural numeric
            features produced by ``BehaviouralFeatureEngineer``.

    Returns:
        Unfitted ``ColumnTransformer`` ready to be placed inside a ``Pipeline``.
    """
    cfg = settings or get_settings()

    log1p_cols = list(cfg.data.log1p_numeric_columns)
    other_num_cols = list(cfg.data.other_numeric_columns)
    if include_engineered:
        log1p_cols.extend(cfg.data.engineered_log1p_columns)
        other_num_cols.extend(cfg.data.other_engineered_numeric_columns)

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
            ("log1p_num", log1p_numeric_pipe, log1p_cols),
            ("other_num", other_numeric_pipe, other_num_cols),
            ("cat", categorical_pipe, list(cfg.data.categorical_columns)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_preprocessing_pipeline(
    settings: Settings | None = None,
    include_engineered: bool = True,
) -> Pipeline:
    """Wrap feature engineering and ColumnTransformer in a scikit-learn Pipeline."""
    steps: list[tuple[str, BaseEstimator]] = []
    if include_engineered:
        steps.append(("feature_engineer", BehaviouralFeatureEngineer()))
    steps.append(
        ("preprocessor", build_preprocessor(settings, include_engineered=include_engineered))
    )
    return Pipeline(steps=steps)


def build_model_pipeline(
    estimator: BaseEstimator,
    settings: Settings | None = None,
    include_engineered: bool = True,
    sampler: BaseEstimator | None = None,
) -> Pipeline:
    """Combine feature engineering, preprocessing, optional sampler, and estimator.

    Keeping feature engineering, preprocessing, and any resampler (e.g. SMOTE)
    inside a single Pipeline ensures that cross-validation fits encoders,
    scalers, and resamplers strictly per fold, preventing data leakage.

    Args:
        estimator: Unfitted scikit-learn-compatible classifier.
        settings: Optional ``Settings`` instance.
        include_engineered: Whether to include ``BehaviouralFeatureEngineer``.
        sampler: Optional imblearn resampler (e.g. ``SMOTE``) applied only during
            ``fit()`` inside each fold.

    Returns:
        Unfitted ``Pipeline`` (or ``imblearn.pipeline.Pipeline`` if ``sampler`` is
        provided).
    """
    steps: list[tuple[str, object]] = []
    if include_engineered:
        steps.append(("feature_engineer", BehaviouralFeatureEngineer()))
    steps.append(
        ("preprocessor", build_preprocessor(settings, include_engineered=include_engineered))
    )
    if sampler is not None:
        from imblearn.pipeline import Pipeline as ImbPipeline

        steps.append(("sampler", sampler))
        steps.append(("model", estimator))
        return ImbPipeline(steps=steps)

    steps.append(("model", estimator))
    return Pipeline(steps=steps)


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
