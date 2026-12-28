"""Unit tests for the preprocessing and model pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from src.config.settings import get_settings
from src.data.loader import load_sessions, split_features_target
from src.preprocessing.pipeline import (
    build_model_pipeline,
    load_pipeline,
    save_pipeline,
)


def test_pipeline_handles_unseen_categories_and_roundtrips(tmp_path: Path) -> None:
    """Fitted pipeline handles unseen categories and round-trips via joblib."""
    settings = get_settings()
    df = load_sessions(settings=settings).head(200)
    X, y = split_features_target(df, settings=settings)

    estimator = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=settings.project.random_seed,
    )
    pipeline = build_model_pipeline(estimator=estimator, settings=settings)
    pipeline.fit(X, y)

    unseen_row = X.iloc[[0]].copy()
    unseen_row["Region"] = 999
    unseen_row["TrafficType"] = 999
    unseen_row["Month"] = "UnseenMonth"
    unseen_row["VisitorType"] = "VIP_Unseen"

    probs_before = pipeline.predict_proba(unseen_row)
    assert probs_before.shape == (1, 2)
    assert np.isclose(probs_before.sum(), 1.0)

    artifact_path = save_pipeline(pipeline, tmp_path / "test_pipeline.joblib")
    loaded = load_pipeline(artifact_path)
    probs_after = loaded.predict_proba(unseen_row)

    assert np.allclose(probs_before, probs_after)


def test_load_pipeline_missing_file(tmp_path: Path) -> None:
    """Loading a missing joblib artifact raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        load_pipeline(tmp_path / "missing.joblib")
