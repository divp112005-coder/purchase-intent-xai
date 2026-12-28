"""Thin-slice baseline script: train LogisticRegression, save artifact, and predict."""

from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.config.settings import get_settings
from src.data.loader import load_sessions, split_features_target
from src.preprocessing.pipeline import build_model_pipeline, load_pipeline, save_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_baseline() -> dict[str, float]:
    """Run the Week 1 thin-slice baseline end-to-end.

    Loads ``ecommerce_sessions.csv``, performs a stratified train/test split,
    runs stratified cross-validation with zero-leakage per-fold preprocessing,
    fits on the training split, evaluates on the held-out test split, saves the
    fitted pipeline to ``models/baseline_pipeline.joblib``, reloads it, and logs
    a one-line sample prediction.

    Returns:
        Dictionary of held-out test metrics.
    """
    settings = get_settings()
    df = load_sessions(settings=settings)
    X, y = split_features_target(df, settings=settings)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=settings.data.test_size,
        random_state=settings.project.random_seed,
        stratify=y,
    )

    estimator = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=settings.project.random_seed,
    )
    pipeline = build_model_pipeline(estimator=estimator, settings=settings)

    cv = StratifiedKFold(
        n_splits=settings.modeling.cv_folds,
        shuffle=True,
        random_state=settings.project.random_seed,
    )
    cv_results = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "pr_auc": "average_precision",
            "roc_auc": "roc_auc",
            "recall": "recall",
            "f1": "f1",
        },
        n_jobs=-1,
    )
    logger.info(
        "5-fold CV (train) | PR-AUC=%.4f | ROC-AUC=%.4f | Recall=%.4f | F1=%.4f",
        float(cv_results["test_pr_auc"].mean()),
        float(cv_results["test_roc_auc"].mean()),
        float(cv_results["test_recall"].mean()),
        float(cv_results["test_f1"].mean()),
    )

    pipeline.fit(X_train, y_train)
    y_prob = pipeline.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= settings.modeling.decision_threshold).astype(int)

    metrics = {
        "pr_auc": float(average_precision_score(y_test, y_prob)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "recall": float(recall_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
    }
    logger.info(
        "Test split | PR-AUC=%.4f | ROC-AUC=%.4f | Recall=%.4f | Precision=%.4f | F1=%.4f",
        metrics["pr_auc"],
        metrics["roc_auc"],
        metrics["recall"],
        metrics["precision"],
        metrics["f1"],
    )

    artifact_path = save_pipeline(pipeline, settings.paths.baseline_pipeline_path)
    loaded_pipeline = load_pipeline(artifact_path)

    sample_row = X_test.iloc[[0]]
    sample_prob = float(loaded_pipeline.predict_proba(sample_row)[0, 1])
    sample_pred = int(sample_prob >= settings.modeling.decision_threshold)
    actual = int(y_test.iloc[0])
    logger.info(
        "Sample prediction | predicted=%d | conversion_prob=%.4f | actual=%d",
        sample_pred,
        sample_prob,
        actual,
    )
    return metrics


if __name__ == "__main__":
    run_baseline()
