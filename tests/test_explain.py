"""Unit tests for SHAP and LIME explainability wrappers."""

from __future__ import annotations

from src.config.settings import get_settings
from src.data.loader import load_sessions, split_features_target
from src.explain.explainer import SessionExplainer
from src.preprocessing.pipeline import load_pipeline


def test_session_explainer_shap_and_lime() -> None:
    """SessionExplainer produces global SHAP, local SHAP, and local LIME outputs."""
    settings = get_settings()
    pipeline = load_pipeline(settings.paths.best_pipeline_path)
    df = load_sessions(settings=settings).head(100)
    X, _ = split_features_target(df, settings=settings)

    explainer = SessionExplainer(
        pipeline=pipeline,
        background_X=X,
        random_seed=settings.project.random_seed,
    )

    global_imp = explainer.global_importance(X.head(20), top_n=10)
    assert len(global_imp) == 10
    assert list(global_imp.columns) == ["feature", "mean_abs_shap"]
    assert (global_imp["mean_abs_shap"] >= 0).all()

    single_row = X.iloc[[0]]
    local_shap = explainer.explain_local_shap(single_row, top_k=5)
    assert isinstance(local_shap["base_value"], float)
    assert len(local_shap["top_contributions"]) == 5

    local_lime = explainer.explain_local_lime(single_row, num_features=5)
    assert len(local_lime) == 5
    assert all("feature_rule" in item and "weight" in item for item in local_lime)
