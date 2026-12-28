"""Pydantic request/response schemas aligned with config/config.yaml."""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from src.config.settings import get_settings


class SessionFeatures(BaseModel):
    """Validated session payload matching config/config.yaml feature columns."""

    Administrative: int = Field(..., ge=0, description="Administrative pages visited.")
    Administrative_Duration: float = Field(
        ..., ge=0.0, description="Seconds spent on administrative pages."
    )
    Informational: int = Field(..., ge=0, description="Informational pages visited.")
    Informational_Duration: float = Field(
        ..., ge=0.0, description="Seconds spent on informational pages."
    )
    ProductRelated: int = Field(..., ge=0, description="Product-related pages visited.")
    ProductRelated_Duration: float = Field(
        ..., ge=0.0, description="Seconds spent on product-related pages."
    )
    BounceRates: float = Field(..., ge=0.0, le=1.0, description="Average bounce rate (0-1).")
    ExitRates: float = Field(..., ge=0.0, le=1.0, description="Average exit rate (0-1).")
    PageValues: float = Field(..., ge=0.0, description="Average page value metric.")
    SpecialDay: float = Field(..., ge=0.0, le=1.0, description="Closeness to special day (0-1).")
    OperatingSystems: int = Field(..., description="Operating system ID (categorical).")
    Browser: int = Field(..., description="Browser ID (categorical).")
    Region: int = Field(..., description="Geographic region ID (categorical).")
    TrafficType: int = Field(..., description="Traffic source ID (categorical).")
    Month: str = Field(..., min_length=1, description="Month of visit (e.g. 'Nov').")
    VisitorType: str = Field(
        ..., min_length=1, description="Visitor segment (e.g. 'Returning_Visitor')."
    )
    Weekend: bool = Field(..., description="Whether session occurred on a weekend.")

    def to_dataframe(self) -> pd.DataFrame:
        """Convert request payload into a 1-row DataFrame in canonical config order."""
        settings = get_settings()
        record = self.model_dump()
        return pd.DataFrame([record], columns=list(settings.data.feature_columns))


class FeatureContribution(BaseModel):
    """Single-feature SHAP contribution for a predicted session."""

    feature: str
    shap_value: float
    direction: Literal["pushes_toward_purchase", "pushes_away_from_purchase"]


class PredictionResponse(BaseModel):
    """Real-time prediction and local SHAP explanation payload."""

    prediction: int = Field(..., ge=0, le=1)
    predicted_label: Literal["Buyer", "Non-Buyer"]
    conversion_probability: float = Field(..., ge=0.0, le=1.0)
    confidence: Literal["low", "medium", "high"]
    decision_threshold: float = Field(..., ge=0.0, le=1.0)
    top_contributing_features: list[FeatureContribution]


class HealthResponse(BaseModel):
    """Service readiness payload."""

    status: str
    model_name: str
    decision_threshold: float
    explainer_ready: bool
