"""Interactive 6-section Streamlit dashboard for Purchase-Intent XAI."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config.settings import get_settings  # noqa: E402
from src.data.loader import load_sessions, split_features_target  # noqa: E402
from src.explain.explainer import SessionExplainer  # noqa: E402
from src.models.evaluate import (  # noqa: E402
    compute_classification_metrics,
    compute_expected_business_value,
    tune_value_based_threshold,
)
from src.preprocessing.pipeline import load_pipeline  # noqa: E402
from src.utils.logger import get_logger  # noqa: E402

logger = get_logger(__name__)
API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")

SIX_MODEL_BENCHMARK = [
    {
        "Model": "XGBoost",
        "CV PR-AUC": 0.8486,
        "CV ROC-AUC": 0.9681,
        "CV Recall": 0.9251,
        "Test PR-AUC": 0.8660,
        "Test ROC-AUC": 0.9726,
    },
    {
        "Model": "CatBoost",
        "CV PR-AUC": 0.8478,
        "CV ROC-AUC": 0.9675,
        "CV Recall": 0.8973,
        "Test PR-AUC": 0.8637,
        "Test ROC-AUC": 0.9718,
    },
    {
        "Model": "LightGBM",
        "CV PR-AUC": 0.8477,
        "CV ROC-AUC": 0.9672,
        "CV Recall": 0.9152,
        "Test PR-AUC": 0.8611,
        "Test ROC-AUC": 0.9713,
    },
    {
        "Model": "LogisticRegression",
        "CV PR-AUC": 0.8325,
        "CV ROC-AUC": 0.9660,
        "CV Recall": 0.9244,
        "Test PR-AUC": 0.8409,
        "Test ROC-AUC": 0.9704,
    },
    {
        "Model": "RandomForest",
        "CV PR-AUC": 0.8212,
        "CV ROC-AUC": 0.9605,
        "CV Recall": 0.8887,
        "Test PR-AUC": 0.8314,
        "Test ROC-AUC": 0.9658,
    },
    {
        "Model": "DecisionTree",
        "CV PR-AUC": 0.7914,
        "CV ROC-AUC": 0.9490,
        "CV Recall": 0.9072,
        "Test PR-AUC": 0.8263,
        "Test ROC-AUC": 0.9602,
    },
]


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    """Load validated session dataset once."""
    return load_sessions(settings=get_settings())


@st.cache_data(show_spinner=False)
def get_model_metadata() -> dict[str, Any]:
    """Load persisted model metadata JSON."""
    meta_path = get_settings().paths.model_metadata_path
    if not meta_path.exists():
        return {}
    return dict(json.loads(meta_path.read_text(encoding="utf-8")))


@st.cache_resource(show_spinner=False)
def get_cached_pipeline_and_explainer() -> tuple[Any, SessionExplainer]:
    """Load fitted pipeline and cached SHAP TreeExplainer once."""
    settings = get_settings()
    pipeline = load_pipeline(settings.paths.best_pipeline_path)
    explainer = SessionExplainer(pipeline=pipeline, random_seed=settings.project.random_seed)
    return pipeline, explainer


@st.cache_data(show_spinner=False)
def get_test_predictions() -> tuple[np.ndarray, np.ndarray]:
    """Compute held-out test probabilities once for interactive threshold exploration."""
    settings = get_settings()
    df = get_dataset()
    X, y = split_features_target(df, settings=settings)
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=settings.data.test_size,
        random_state=settings.project.random_seed,
        stratify=y,
    )
    pipeline, _ = get_cached_pipeline_and_explainer()
    probs = pipeline.predict_proba(X_test)[:, 1]
    return y_test.to_numpy(dtype=int), probs


@st.cache_data(show_spinner=False)
def get_global_shap_importance() -> pd.DataFrame:
    """Compute global SHAP feature importance once on a 400-row sample."""
    settings = get_settings()
    df = get_dataset()
    X, _ = split_features_target(df, settings=settings)
    sample = X.sample(min(400, len(X)), random_state=settings.project.random_seed)
    _, explainer = get_cached_pipeline_and_explainer()
    return explainer.global_importance(sample, top_n=15)


def check_api_health() -> tuple[bool, dict[str, Any]]:
    """Query FastAPI /health endpoint with graceful fallback."""
    try:
        resp = requests.get(f"{API_URL}/health", timeout=2.5)
        if resp.status_code == 200:
            return True, dict(resp.json())
        return False, {"error": f"HTTP {resp.status_code}"}
    except requests.RequestException as exc:
        logger.warning("API health check failed for %s: %s", API_URL, exc)
        return False, {"error": str(exc)}


def render_overview(df: pd.DataFrame, metadata: dict[str, Any]) -> None:
    """Section 1: Overview & KPIs."""
    st.header("1. Overview & Business KPIs")
    test_metrics = metadata.get("test_metrics_at_optimal_threshold", {})
    model_name = metadata.get("best_model_name", "XGBoost")
    opt_thr = float(metadata.get("optimal_threshold", 0.35))
    recall = float(test_metrics.get("recall", 0.9629))
    pr_auc = float(test_metrics.get("pr_auc", 0.8660))
    net_val = float(test_metrics.get("net_business_value", 31036.0))

    col1, col2, col3, col4, col5 = st.columns(5)
    col1.metric("Winning Model", model_name)
    col2.metric("Optimal Threshold", f"{opt_thr:.2f}")
    col3.metric("Test Recall", f"{recall:.4f}")
    col4.metric("Test PR-AUC", f"{pr_auc:.4f}")
    col5.metric("Test Net Value", f"${net_val:,.0f}")

    c1, c2 = st.columns(2)
    with c1:
        month_conv = (
            df.groupby("Month", as_index=False)["Converted"]
            .agg(conversion_rate="mean", sessions="count")
            .sort_values("conversion_rate", ascending=False)
        )
        fig_m = px.bar(
            month_conv,
            x="Month",
            y="conversion_rate",
            hover_data=["sessions"],
            title="Conversion Rate by Month",
            color_discrete_sequence=["#4C78A8"],
        )
        fig_m.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_m, width="stretch")

    with c2:
        vis_conv = df.groupby("VisitorType", as_index=False)["Converted"].agg(
            conversion_rate="mean", sessions="count"
        )
        fig_v = px.bar(
            vis_conv,
            x="VisitorType",
            y="conversion_rate",
            hover_data=["sessions"],
            title="Conversion Rate by Visitor Type",
            color_discrete_sequence=["#F58518"],
        )
        fig_v.update_yaxes(tickformat=".0%")
        st.plotly_chart(fig_v, width="stretch")


def render_live_predictor() -> None:
    """Section 2: Live Single-Session Predictor via FastAPI POST /predict."""
    st.header("2. Live Single-Session Predictor")
    api_ok, health_info = check_api_health()
    if api_ok:
        st.success(
            f"Connected to FastAPI at `{API_URL}` | Model: **{health_info.get('model_name')}** "
            f"| Threshold: **{health_info.get('decision_threshold')}**"
        )
    else:
        st.warning(
            f"FastAPI service at `{API_URL}` is currently unreachable "
            f"({health_info.get('error', 'connection failed')}). "
            "Start the API (`uvicorn src.api.app:app --port 8000`) to score sessions live."
        )

    with st.form("session_predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            administrative = st.number_input("Administrative Pages", min_value=0, value=2, step=1)
            admin_dur = st.number_input("Administrative Duration (s)", min_value=0.0, value=45.0)
            informational = st.number_input("Informational Pages", min_value=0, value=1, step=1)
            info_dur = st.number_input("Informational Duration (s)", min_value=0.0, value=20.0)
            product_rel = st.number_input("ProductRelated Pages", min_value=0, value=25, step=1)
            prod_dur = st.number_input("ProductRelated Duration (s)", min_value=0.0, value=850.0)
        with c2:
            bounce_rate = st.slider("BounceRates", 0.0, 1.0, 0.01, 0.005)
            exit_rate = st.slider("ExitRates", 0.0, 1.0, 0.02, 0.005)
            page_values = st.number_input("PageValues", min_value=0.0, value=35.0)
            special_day = st.slider("SpecialDay", 0.0, 1.0, 0.0, 0.2)
            weekend = st.checkbox("Weekend Session", value=False)
        with c3:
            month = st.selectbox(
                "Month",
                ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"],
                index=8,
            )
            visitor_type = st.selectbox(
                "VisitorType",
                ["Returning_Visitor", "New_Visitor", "Other"],
                index=0,
            )
            os_id = st.number_input("OperatingSystems ID", min_value=1, value=2, step=1)
            browser_id = st.number_input("Browser ID", min_value=1, value=2, step=1)
            region_id = st.number_input("Region ID", min_value=1, value=1, step=1)
            traffic_id = st.number_input("TrafficType ID", min_value=1, value=2, step=1)

        submitted = st.form_submit_button("Predict Purchase Intent", type="primary")

    if submitted:
        payload = {
            "Administrative": int(administrative),
            "Administrative_Duration": float(admin_dur),
            "Informational": int(informational),
            "Informational_Duration": float(info_dur),
            "ProductRelated": int(product_rel),
            "ProductRelated_Duration": float(prod_dur),
            "BounceRates": float(bounce_rate),
            "ExitRates": float(exit_rate),
            "PageValues": float(page_values),
            "SpecialDay": float(special_day),
            "OperatingSystems": int(os_id),
            "Browser": int(browser_id),
            "Region": int(region_id),
            "TrafficType": int(traffic_id),
            "Month": month,
            "VisitorType": visitor_type,
            "Weekend": bool(weekend),
        }
        try:
            resp = requests.post(f"{API_URL}/predict", json=payload, timeout=5.0)
            resp.raise_for_status()
            result = resp.json()
        except requests.RequestException as exc:
            logger.error("POST /predict failed: %s", exc)
            st.error(f"Prediction request failed: {exc}")
            return

        prob = float(result["conversion_probability"])
        thr = float(result["decision_threshold"])
        label = result["predicted_label"]
        confidence = result["confidence"]

        r1, r2 = st.columns([1, 1.4])
        with r1:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=prob * 100.0,
                    number={"suffix": "%"},
                    title={"text": f"Conversion Probability ({label} | {confidence} confidence)"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#F58518" if label == "Buyer" else "#4C78A8"},
                        "threshold": {
                            "line": {"color": "green", "width": 3},
                            "thickness": 0.75,
                            "value": thr * 100.0,
                        },
                    },
                )
            )
            st.plotly_chart(fig_gauge, width="stretch")

        with r2:
            contrib_df = pd.DataFrame(result["top_contributing_features"]).sort_values(
                "shap_value", ascending=True
            )
            fig_shap = px.bar(
                contrib_df,
                x="shap_value",
                y="feature",
                orientation="h",
                color="direction",
                color_discrete_map={
                    "pushes_toward_purchase": "#F58518",
                    "pushes_away_from_purchase": "#4C78A8",
                },
                title="Local SHAP Top Contributing Features",
            )
            st.plotly_chart(fig_shap, width="stretch")


def render_global_explainability() -> None:
    """Section 3: Global Model Explainability (SHAP TreeExplainer)."""
    st.header("3. Global Model Explainability (SHAP)")
    imp_df = get_global_shap_importance().sort_values("mean_abs_shap", ascending=True)
    fig = px.bar(
        imp_df,
        x="mean_abs_shap",
        y="feature",
        orientation="h",
        title="Top 15 Global Features by Mean |SHAP| Value",
        color_discrete_sequence=["#4C78A8"],
    )
    fig.update_layout(xaxis_title="Mean |SHAP value|", yaxis_title="")
    st.plotly_chart(fig, width="stretch")


def render_threshold_explorer(metadata: dict[str, Any]) -> None:
    """Section 4: Interactive Threshold & Business Value Explorer."""
    st.header("4. Threshold & Business Value Explorer")
    assumptions = metadata.get("business_assumptions", {})
    default_val = float(assumptions.get("conversion_value", 100.0))
    default_cost = float(assumptions.get("intervention_cost", 8.0))
    default_thr = float(metadata.get("optimal_threshold", 0.35))

    c1, c2, c3 = st.columns(3)
    conv_val = c1.slider("Conversion Value ($)", 20.0, 300.0, default_val, 5.0)
    interv_cost = c2.slider("Intervention Cost ($)", 1.0, 50.0, default_cost, 1.0)
    selected_thr = c3.slider("Decision Threshold", 0.05, 0.95, default_thr, 0.01)

    y_test, probs = get_test_predictions()
    metrics = compute_classification_metrics(y_test, probs, threshold=selected_thr)
    net_val = compute_expected_business_value(
        y_test,
        probs,
        threshold=selected_thr,
        conversion_value=conv_val,
        intervention_cost=interv_cost,
    )
    opt_res = tune_value_based_threshold(
        y_test, probs, conversion_value=conv_val, intervention_cost=interv_cost
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recall @ Threshold", f"{metrics['recall']:.4f}")
    m2.metric("Precision @ Threshold", f"{metrics['precision']:.4f}")
    m3.metric("Net Business Value", f"${net_val:,.0f}")
    m4.metric("Recommended Optimal Threshold", f"{opt_res.optimal_threshold:.2f}")

    fig = px.line(
        opt_res.curve_df,
        x="threshold",
        y="net_value",
        title="Net Business Value Across Decision Thresholds (Held-Out Test)",
        labels={"threshold": "Decision Threshold", "net_value": "Net Value ($)"},
    )
    fig.add_vline(x=selected_thr, line_dash="dash", line_color="#F58518")
    fig.add_vline(x=0.50, line_dash="dot", line_color="gray")
    st.plotly_chart(fig, width="stretch")


def render_model_comparison(metadata: dict[str, Any]) -> None:
    """Section 5: Model Comparison & Evaluation."""
    st.header("5. Model Comparison & Evaluation")
    comp_df = pd.DataFrame(SIX_MODEL_BENCHMARK)
    st.dataframe(comp_df, width="stretch", hide_index=True)

    cm = metadata.get("test_metrics_at_optimal_threshold", {}).get(
        "confusion_matrix", [[1728, 295], [14, 363]]
    )
    fig_cm = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted Non-Buyer", "Predicted Buyer"],
        y=["Actual Non-Buyer", "Actual Buyer"],
        color_continuous_scale="Blues",
        title=f"Held-Out Test Confusion Matrix ({metadata.get('best_model_name', 'XGBoost')} "
        f"@ Threshold={metadata.get('optimal_threshold', 0.35)})",
    )
    st.plotly_chart(fig_cm, width="stretch")


def render_model_card() -> None:
    """Section 6: Model Card & Limitations."""
    st.header("6. Model Card & Limitations")
    card_path = PROJECT_ROOT / "docs" / "model_card.md"
    if card_path.exists():
        st.markdown(card_path.read_text(encoding="utf-8"))
    else:
        st.info("Model card not found at docs/model_card.md.")


def main() -> None:
    """Entrypoint for the Streamlit application."""
    st.set_page_config(
        page_title="Purchase-Intent XAI Dashboard",
        page_icon="🛒",
        layout="wide",
    )
    st.title("E-Commerce Purchase-Intent Prediction with Explainable AI")

    df = get_dataset()
    metadata = get_model_metadata()

    section = st.sidebar.radio(
        "Navigation",
        [
            "1. Overview & KPIs",
            "2. Live Session Predictor",
            "3. Global Explainability",
            "4. Threshold Explorer",
            "5. Model Comparison",
            "6. Model Card & Limitations",
        ],
    )

    if section.startswith("1."):
        render_overview(df, metadata)
    elif section.startswith("2."):
        render_live_predictor()
    elif section.startswith("3."):
        render_global_explainability()
    elif section.startswith("4."):
        render_threshold_explorer(metadata)
    elif section.startswith("5."):
        render_model_comparison(metadata)
    else:
        render_model_card()


if __name__ == "__main__":
    main()
