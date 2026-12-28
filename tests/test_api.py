"""Integration tests for the FastAPI prediction service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api.app import app

VALID_PAYLOAD = {
    "Administrative": 2,
    "Administrative_Duration": 45.0,
    "Informational": 1,
    "Informational_Duration": 20.0,
    "ProductRelated": 25,
    "ProductRelated_Duration": 850.0,
    "BounceRates": 0.01,
    "ExitRates": 0.02,
    "PageValues": 35.0,
    "SpecialDay": 0.0,
    "OperatingSystems": 2,
    "Browser": 2,
    "Region": 1,
    "TrafficType": 2,
    "Month": "Nov",
    "VisitorType": "Returning_Visitor",
    "Weekend": False,
}


def test_health_endpoint() -> None:
    """GET /health returns readiness status, model name, and tuned threshold."""
    with TestClient(app) as client:
        resp = client.get("/health")

    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["model_name"] == "XGBoost"
    assert body["explainer_ready"] is True
    assert 0.0 < body["decision_threshold"] < 1.0


def test_predict_valid_payload() -> None:
    """POST /predict returns prediction, probability, confidence, and top SHAP features."""
    with TestClient(app) as client:
        resp = client.post("/predict", json=VALID_PAYLOAD)

    assert resp.status_code == 200
    body = resp.json()
    assert body["prediction"] in {0, 1}
    assert body["predicted_label"] in {"Buyer", "Non-Buyer"}
    assert 0.0 <= body["conversion_probability"] <= 1.0
    assert body["confidence"] in {"low", "medium", "high"}
    assert len(body["top_contributing_features"]) == 5


def test_predict_handles_unseen_categories_gracefully() -> None:
    """Unseen categorical IDs and strings are handled without 500 errors."""
    unseen_payload = {
        **VALID_PAYLOAD,
        "OperatingSystems": 999,
        "Browser": 999,
        "Region": 999,
        "TrafficType": 999,
        "Month": "UnseenMonth",
        "VisitorType": "VIP_Unseen",
    }
    with TestClient(app) as client:
        resp = client.post("/predict", json=unseen_payload)

    assert resp.status_code == 200
    assert 0.0 <= resp.json()["conversion_probability"] <= 1.0


def test_predict_rejects_invalid_payload_with_422() -> None:
    """Out-of-range or negative fields fail Pydantic validation with HTTP 422."""
    bad_payload = {**VALID_PAYLOAD, "BounceRates": 1.5, "Administrative": -3}
    with TestClient(app) as client:
        resp = client.post("/predict", json=bad_payload)

    assert resp.status_code == 422
