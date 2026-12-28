"""FastAPI service for real-time purchase-intent prediction and SHAP explanations."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request

from src.api.schemas import (
    FeatureContribution,
    HealthResponse,
    PredictionResponse,
    SessionFeatures,
)
from src.config.settings import get_settings
from src.explain.explainer import SessionExplainer
from src.preprocessing.pipeline import load_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def _compute_confidence(prob: float, threshold: float) -> str:
    """Map distance from decision threshold to a human-readable confidence tier."""
    margin = abs(prob - threshold)
    if margin >= 0.25:
        return "high"
    if margin >= 0.10:
        return "medium"
    return "low"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load model pipeline, metadata, and cached SHAP explainer once at startup."""
    settings = get_settings()
    pipeline = load_pipeline(settings.paths.best_pipeline_path)

    meta_path = settings.paths.model_metadata_path
    if meta_path.exists():
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        model_name = str(metadata.get("best_model_name", "unknown"))
        threshold = float(metadata.get("optimal_threshold", settings.modeling.decision_threshold))
    else:
        model_name = type(pipeline.named_steps["model"]).__name__
        threshold = settings.modeling.decision_threshold

    app.state.pipeline = pipeline
    app.state.explainer = SessionExplainer(
        pipeline=pipeline,
        random_seed=settings.project.random_seed,
    )
    app.state.model_name = model_name
    app.state.threshold = threshold
    logger.info(
        "API startup complete | model=%s | threshold=%.2f",
        model_name,
        threshold,
    )
    yield


app = FastAPI(
    title="E-Commerce Purchase-Intent Prediction API",
    description="Real-time session conversion scoring with cached SHAP explanations.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
def health(request: Request) -> HealthResponse:
    """Readiness check reporting loaded model and decision threshold."""
    return HealthResponse(
        status="ok",
        model_name=str(request.app.state.model_name),
        decision_threshold=float(request.app.state.threshold),
        explainer_ready=request.app.state.explainer is not None,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["prediction"])
def predict(payload: SessionFeatures, request: Request) -> PredictionResponse:
    """Score a single e-commerce session and return top SHAP feature contributors."""
    start = time.perf_counter()
    df = payload.to_dataframe()
    pipeline = request.app.state.pipeline
    explainer: SessionExplainer = request.app.state.explainer
    threshold = float(request.app.state.threshold)

    prob = float(pipeline.predict_proba(df)[0, 1])
    pred = int(prob >= threshold)
    confidence = _compute_confidence(prob, threshold)
    shap_result = explainer.explain_local_shap(df, top_k=5)
    contributors = [FeatureContribution(**item) for item in shap_result["top_contributions"]]

    elapsed_ms = (time.perf_counter() - start) * 1000.0
    logger.info(
        "POST /predict | pred=%d | prob=%.4f | confidence=%s | latency_ms=%.2f",
        pred,
        prob,
        confidence,
        elapsed_ms,
    )

    return PredictionResponse(
        prediction=pred,
        predicted_label="Buyer" if pred == 1 else "Non-Buyer",
        conversion_probability=round(prob, 6),
        confidence=confidence,
        decision_threshold=threshold,
        top_contributing_features=contributors,
    )
