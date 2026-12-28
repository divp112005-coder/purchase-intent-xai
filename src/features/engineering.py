"""Leakage-free behavioural feature engineering transformer."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

ENGINEERED_FEATURES: tuple[str, ...] = (
    "TotalPages",
    "TotalDuration",
    "AvgTimePerPage",
    "ProductEngagementRatio",
    "ProductTimeShare",
    "BounceExitDiff",
    "IsReturningVisitor",
)


class BehaviouralFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add row-wise behavioural engagement features to session DataFrames.

    All transformations depend strictly on values within a single session row,
    so applying this transformer inside a scikit-learn ``Pipeline`` introduces
    zero data leakage and guarantees identical behaviour at training and
    serving time.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> BehaviouralFeatureEngineer:
        """Fit transformer (stateless; records input feature names)."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(list(X.columns), dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Compute behavioural features and append them to a copy of ``X``.

        Args:
            X: Input session DataFrame containing raw behavioural columns.

        Returns:
            DataFrame with original columns plus the 7 engineered features.
        """
        if not isinstance(X, pd.DataFrame):
            raise TypeError("BehaviouralFeatureEngineer expects a pandas DataFrame.")

        df = X.copy()

        total_pages = df["Administrative"] + df["Informational"] + df["ProductRelated"]
        total_duration = (
            df["Administrative_Duration"]
            + df["Informational_Duration"]
            + df["ProductRelated_Duration"]
        )

        df["TotalPages"] = total_pages
        df["TotalDuration"] = total_duration
        df["AvgTimePerPage"] = np.where(
            total_pages > 0,
            total_duration / np.maximum(total_pages, 1),
            0.0,
        )
        df["ProductEngagementRatio"] = np.where(
            total_pages > 0,
            df["ProductRelated"] / np.maximum(total_pages, 1),
            0.0,
        )
        df["ProductTimeShare"] = np.where(
            total_duration > 0,
            df["ProductRelated_Duration"] / np.maximum(total_duration, 1e-6),
            0.0,
        )
        df["BounceExitDiff"] = df["ExitRates"] - df["BounceRates"]
        df["IsReturningVisitor"] = (df["VisitorType"].astype(str) == "Returning_Visitor").astype(
            int
        )

        return df

    def get_feature_names_out(self, input_features: object = None) -> np.ndarray:
        """Return output feature names for scikit-learn pipeline introspection."""
        if input_features is not None:
            base = list(input_features)
        elif hasattr(self, "feature_names_in_"):
            base = list(self.feature_names_in_)
        else:
            base = []
        return np.asarray(base + list(ENGINEERED_FEATURES), dtype=object)
