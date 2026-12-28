"""Unit tests for data loading and schema validation."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config.settings import get_settings
from src.data.loader import DataValidationError, load_sessions, split_features_target


def test_load_sessions_valid_dataset() -> None:
    """Loading the bundled dataset returns 12,000 rows and all expected columns."""
    settings = get_settings()
    df = load_sessions(settings=settings)

    assert len(df) == 12000
    assert set(df.columns) == set(settings.data.expected_columns)
    assert set(df[settings.data.target].unique()) == {0, 1}


def test_load_sessions_missing_file(tmp_path: Path) -> None:
    """Missing CSV raises FileNotFoundError."""
    missing_path = tmp_path / "does_not_exist.csv"
    with pytest.raises(FileNotFoundError):
        load_sessions(csv_path=missing_path)


def test_load_sessions_empty_file(tmp_path: Path) -> None:
    """Empty CSV raises DataValidationError."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")

    with pytest.raises(DataValidationError):
        load_sessions(csv_path=empty_csv)


def test_load_sessions_missing_columns(tmp_path: Path) -> None:
    """CSV missing required columns raises DataValidationError."""
    bad_csv = tmp_path / "missing_cols.csv"
    pd.DataFrame({"Administrative": [1, 2], "Converted": [0, 1]}).to_csv(bad_csv, index=False)

    with pytest.raises(DataValidationError, match="missing required columns"):
        load_sessions(csv_path=bad_csv)


def test_load_sessions_invalid_int_categorical_dtype(tmp_path: Path) -> None:
    """Float values in an integer-coded categorical ID column raise DataValidationError."""
    settings = get_settings()
    sample = load_sessions(settings=settings).head(10).copy()
    sample["Region"] = sample["Region"].astype(float) + 0.5

    bad_csv = tmp_path / "bad_region.csv"
    sample.to_csv(bad_csv, index=False)

    with pytest.raises(DataValidationError, match="Region"):
        load_sessions(csv_path=bad_csv)


def test_load_sessions_invalid_target_values(tmp_path: Path) -> None:
    """Non-binary target values raise DataValidationError."""
    settings = get_settings()
    sample = load_sessions(settings=settings).head(10).copy()
    sample.loc[sample.index[0], settings.data.target] = 2

    bad_csv = tmp_path / "bad_target.csv"
    sample.to_csv(bad_csv, index=False)

    with pytest.raises(DataValidationError, match="Converted"):
        load_sessions(csv_path=bad_csv)


def test_split_features_target() -> None:
    """split_features_target returns canonical feature columns and target Series."""
    settings = get_settings()
    df = load_sessions(settings=settings).head(50)
    X, y = split_features_target(df, settings=settings)

    assert list(X.columns) == list(settings.data.feature_columns)
    assert len(X) == len(y) == 50
    assert y.name == settings.data.target
