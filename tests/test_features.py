"""Unit tests for behavioural feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config.settings import get_settings
from src.data.loader import load_sessions, split_features_target
from src.features.engineering import ENGINEERED_FEATURES, BehaviouralFeatureEngineer


def test_behavioural_feature_engineer_adds_expected_columns() -> None:
    """Transformer adds all 7 behavioural features without NaNs or infs."""
    settings = get_settings()
    df = load_sessions(settings=settings).head(50)
    X, _ = split_features_target(df, settings=settings)

    engineer = BehaviouralFeatureEngineer()
    transformed = engineer.fit_transform(X)

    for col in ENGINEERED_FEATURES:
        assert col in transformed.columns
        assert not transformed[col].isna().any()
        assert np.isfinite(transformed[col]).all()

    out_names = list(engineer.get_feature_names_out(X.columns))
    assert out_names == list(X.columns) + list(ENGINEERED_FEATURES)


def test_behavioural_feature_engineer_handles_zero_pages_and_duration() -> None:
    """Zero TotalPages and zero TotalDuration do not produce division-by-zero."""
    row = pd.DataFrame(
        [
            {
                "Administrative": 0,
                "Administrative_Duration": 0.0,
                "Informational": 0,
                "Informational_Duration": 0.0,
                "ProductRelated": 0,
                "ProductRelated_Duration": 0.0,
                "BounceRates": 0.2,
                "ExitRates": 0.2,
                "PageValues": 0.0,
                "SpecialDay": 0.0,
                "OperatingSystems": 1,
                "Browser": 1,
                "Region": 1,
                "TrafficType": 1,
                "Month": "May",
                "VisitorType": "New_Visitor",
                "Weekend": False,
            }
        ]
    )
    transformed = BehaviouralFeatureEngineer().fit_transform(row)

    assert transformed["TotalPages"].iloc[0] == 0
    assert transformed["TotalDuration"].iloc[0] == 0.0
    assert transformed["AvgTimePerPage"].iloc[0] == 0.0
    assert transformed["ProductEngagementRatio"].iloc[0] == 0.0
    assert transformed["ProductTimeShare"].iloc[0] == 0.0
    assert transformed["BounceExitDiff"].iloc[0] == 0.0
    assert transformed["IsReturningVisitor"].iloc[0] == 0


def test_behavioural_feature_engineer_rejects_non_dataframe() -> None:
    """Passing a numpy array instead of a DataFrame raises TypeError."""
    engineer = BehaviouralFeatureEngineer()
    with pytest.raises(TypeError):
        engineer.transform(np.zeros((2, 3)))  # type: ignore[arg-type]
