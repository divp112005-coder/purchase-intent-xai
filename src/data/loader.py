"""Data ingestion and schema validation for e-commerce session records."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config.settings import Settings, get_settings
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataValidationError(ValueError):
    """Raised when the input session dataset fails schema or dtype validation."""


def _validate_dataframe(df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Validate required columns, missing values, and column dtypes."""
    if df.empty:
        raise DataValidationError("Loaded dataset is empty (0 rows).")

    expected = set(settings.data.expected_columns)
    missing_cols = sorted(expected - set(df.columns))
    if missing_cols:
        raise DataValidationError(f"Dataset is missing required columns: {missing_cols}")

    validated = df.copy()

    # Validate numeric columns (must be numeric and non-null)
    for col in settings.data.numeric_columns:
        if validated[col].isna().any():
            raise DataValidationError(f"Numeric column '{col}' contains null values.")
        if not pd.api.types.is_numeric_dtype(validated[col]):
            raise DataValidationError(
                f"Numeric column '{col}' has non-numeric dtype '{validated[col].dtype}'."
            )

    # Validate integer-coded categorical IDs (must be integer-valued, not floats/strings)
    for col in settings.data.int_categorical_columns:
        if validated[col].isna().any():
            raise DataValidationError(f"Categorical ID column '{col}' contains null values.")
        if not pd.api.types.is_integer_dtype(validated[col]):
            raise DataValidationError(
                f"Categorical ID column '{col}' must have integer dtype, "
                f"got '{validated[col].dtype}'."
            )

    # Validate string categoricals
    string_cats = (
        set(settings.data.categorical_columns)
        - set(settings.data.int_categorical_columns)
        - set(settings.data.boolean_columns)
    )
    for col in sorted(string_cats):
        if validated[col].isna().any():
            raise DataValidationError(f"Categorical column '{col}' contains null values.")
        if not (
            pd.api.types.is_string_dtype(validated[col])
            or pd.api.types.is_object_dtype(validated[col])
        ):
            raise DataValidationError(
                f"Categorical column '{col}' must be string/object dtype, "
                f"got '{validated[col].dtype}'."
            )

    # Validate boolean columns
    for col in settings.data.boolean_columns:
        if validated[col].isna().any():
            raise DataValidationError(f"Boolean column '{col}' contains null values.")
        if not pd.api.types.is_bool_dtype(validated[col]):
            unique_vals = set(validated[col].unique())
            if not unique_vals.issubset({0, 1}):
                raise DataValidationError(
                    f"Boolean column '{col}' contains non-boolean values: {sorted(unique_vals)}"
                )
            validated[col] = validated[col].astype(bool)

    # Validate binary target
    target = settings.data.target
    if validated[target].isna().any():
        raise DataValidationError(f"Target column '{target}' contains null values.")
    if not pd.api.types.is_integer_dtype(validated[target]):
        raise DataValidationError(
            f"Target column '{target}' must be integer binary (0/1), "
            f"got '{validated[target].dtype}'."
        )
    target_values = set(validated[target].unique())
    if not target_values.issubset({0, 1}):
        raise DataValidationError(
            f"Target column '{target}' must contain only 0 and 1, got {sorted(target_values)}."
        )

    return validated


def load_sessions(
    csv_path: Path | str | None = None,
    settings: Settings | None = None,
) -> pd.DataFrame:
    """Load and validate the e-commerce sessions CSV into a DataFrame.

    Args:
        csv_path: Optional path to the sessions CSV. Defaults to
            ``settings.paths.dataset_path``.
        settings: Optional ``Settings`` instance. Defaults to ``get_settings()``.

    Returns:
        Validated ``pd.DataFrame`` containing all expected feature and target columns.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
        DataValidationError: If the CSV is empty, unreadable, or fails schema/dtype checks.
    """
    cfg = settings or get_settings()
    resolved_path = Path(csv_path).resolve() if csv_path is not None else cfg.paths.dataset_path

    if not resolved_path.exists() or not resolved_path.is_file():
        logger.error("Dataset file not found at %s", resolved_path)
        raise FileNotFoundError(f"Dataset CSV not found: {resolved_path}")

    try:
        raw_df = pd.read_csv(resolved_path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        logger.error("Failed to parse CSV at %s: %s", resolved_path, exc)
        raise DataValidationError(f"Malformed CSV file at {resolved_path}: {exc}") from exc

    validated_df = _validate_dataframe(raw_df, cfg)
    n_dupes = int(validated_df.duplicated().sum())
    pos_rate = float(validated_df[cfg.data.target].mean())
    logger.info(
        "Loaded %d sessions x %d columns from %s (duplicates=%d, conversion_rate=%.2f%%)",
        len(validated_df),
        validated_df.shape[1],
        resolved_path.name,
        n_dupes,
        pos_rate * 100.0,
    )
    return validated_df


def split_features_target(
    df: pd.DataFrame,
    settings: Settings | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Separate validated session DataFrame into feature matrix X and target vector y.

    Args:
        df: Validated session DataFrame.
        settings: Optional ``Settings`` instance.

    Returns:
        Tuple ``(X, y)`` where ``X`` has columns in canonical config order.
    """
    cfg = settings or get_settings()
    feature_cols = list(cfg.data.feature_columns)
    X = df[feature_cols].copy()
    y = df[cfg.data.target].copy()
    return X, y
