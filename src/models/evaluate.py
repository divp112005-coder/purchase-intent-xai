"""Evaluation metrics, imbalance benchmarking, and value-based threshold tuning."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate

from src.config.settings import Settings, get_settings
from src.preprocessing.pipeline import build_model_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class ThresholdOptimizationResult:
    """Result of sweeping decision thresholds against business value."""

    optimal_threshold: float
    max_net_value: float
    curve_df: pd.DataFrame


def compute_classification_metrics(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute imbalance-aware classification metrics at a given threshold.

    Args:
        y_true: Ground-truth binary labels (0/1).
        y_prob: Predicted positive-class probabilities.
        threshold: Decision threshold applied to ``y_prob``.

    Returns:
        Dictionary containing PR-AUC, ROC-AUC, Recall, Precision, F1, Accuracy,
        and the 2x2 confusion matrix.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    return {
        "pr_auc": float(average_precision_score(y_true_arr, y_prob_arr)),
        "roc_auc": float(roc_auc_score(y_true_arr, y_prob_arr)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true_arr, y_pred)),
        "confusion_matrix": cm.tolist(),
    }


def compute_expected_business_value(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    conversion_value: float,
    intervention_cost: float,
) -> float:
    """Compute net expected business value for a threshold.

    Each predicted positive triggers an intervention costing ``intervention_cost``.
    Each true positive captures ``conversion_value``.
    Net value = ``TP * conversion_value - (TP + FP) * intervention_cost``.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    tp = int(np.sum((y_true_arr == 1) & (y_pred == 1)))
    predicted_pos = int(np.sum(y_pred == 1))
    return float(tp * conversion_value - predicted_pos * intervention_cost)


def tune_value_based_threshold(
    y_true: pd.Series | np.ndarray,
    y_prob: np.ndarray,
    conversion_value: float,
    intervention_cost: float,
    thresholds: np.ndarray | None = None,
) -> ThresholdOptimizationResult:
    """Sweep thresholds to maximize net expected business value.

    Args:
        y_true: Ground-truth binary labels.
        y_prob: Predicted positive-class probabilities (ideally out-of-fold).
        conversion_value: Business value of a captured conversion.
        intervention_cost: Cost of triggering an intervention on a session.
        thresholds: Optional 1D array of candidate thresholds.

    Returns:
        ``ThresholdOptimizationResult`` with optimal threshold, max net value,
        and full sweep DataFrame.
    """
    grid = thresholds if thresholds is not None else np.linspace(0.05, 0.95, 91)
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)

    rows: list[dict[str, float | int]] = []
    for thr in grid:
        y_pred = (y_prob_arr >= thr).astype(int)
        tp = int(np.sum((y_true_arr == 1) & (y_pred == 1)))
        fp = int(np.sum((y_true_arr == 0) & (y_pred == 1)))
        fn = int(np.sum((y_true_arr == 1) & (y_pred == 0)))
        net_val = float(tp * conversion_value - (tp + fp) * intervention_cost)
        rows.append(
            {
                "threshold": float(round(thr, 4)),
                "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "interventions": tp + fp,
                "net_value": net_val,
            }
        )

    curve_df = pd.DataFrame(rows)
    best_idx = curve_df.sort_values(
        by=["net_value", "f1", "threshold"],
        ascending=[False, False, True],
    ).index[0]
    best_row = curve_df.loc[best_idx]
    return ThresholdOptimizationResult(
        optimal_threshold=float(best_row["threshold"]),
        max_net_value=float(best_row["net_value"]),
        curve_df=curve_df,
    )


def benchmark_imbalance_strategies(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    estimator_factory: Callable[[bool], BaseEstimator],
    settings: Settings | None = None,
) -> pd.DataFrame:
    """Benchmark SMOTE, class_weight='balanced', and plain threshold tuning inside CV.

    All preprocessing and resampling happen strictly inside each CV fold.

    Args:
        X_train: Training feature DataFrame.
        y_train: Training target Series.
        estimator_factory: Callable taking ``balanced: bool`` and returning an
            unfitted estimator.
        settings: Optional ``Settings`` instance.

    Returns:
        DataFrame comparing CV PR-AUC, ROC-AUC, Recall, Precision, F1, and
        expected business value across the three strategies.
    """
    cfg = settings or get_settings()
    cv = StratifiedKFold(
        n_splits=cfg.modeling.cv_folds,
        shuffle=True,
        random_state=cfg.project.random_seed,
    )

    strategies = [
        (
            "smote_in_pipeline",
            estimator_factory(False),
            SMOTE(random_state=cfg.project.random_seed),
            cfg.modeling.decision_threshold,
        ),
        (
            "class_weight_balanced",
            estimator_factory(True),
            None,
            cfg.modeling.decision_threshold,
        ),
        (
            "plain_threshold_tuning",
            estimator_factory(False),
            None,
            None,
        ),
    ]

    results: list[dict[str, Any]] = []
    for name, estimator, sampler, fixed_thr in strategies:
        pipe = build_model_pipeline(
            estimator=estimator,
            settings=cfg,
            include_engineered=True,
            sampler=sampler,
        )
        cv_scores = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring={
                "pr_auc": "average_precision",
                "roc_auc": "roc_auc",
                "recall": "recall",
                "precision": "precision",
                "f1": "f1",
            },
            n_jobs=-1,
        )
        oof_probs = cross_val_predict(
            pipe,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]

        if fixed_thr is None:
            thr_res = tune_value_based_threshold(
                y_train,
                oof_probs,
                conversion_value=cfg.business.conversion_value,
                intervention_cost=cfg.business.intervention_cost,
            )
            used_thr = thr_res.optimal_threshold
            oof_metrics = compute_classification_metrics(y_train, oof_probs, used_thr)
            recall_val = oof_metrics["recall"]
            precision_val = oof_metrics["precision"]
            f1_val = oof_metrics["f1"]
        else:
            used_thr = fixed_thr
            recall_val = float(cv_scores["test_recall"].mean())
            precision_val = float(cv_scores["test_precision"].mean())
            f1_val = float(cv_scores["test_f1"].mean())

        net_val = compute_expected_business_value(
            y_train,
            oof_probs,
            threshold=used_thr,
            conversion_value=cfg.business.conversion_value,
            intervention_cost=cfg.business.intervention_cost,
        )

        results.append(
            {
                "strategy": name,
                "threshold": used_thr,
                "cv_pr_auc": float(cv_scores["test_pr_auc"].mean()),
                "cv_roc_auc": float(cv_scores["test_roc_auc"].mean()),
                "cv_recall": recall_val,
                "cv_precision": precision_val,
                "cv_f1": f1_val,
                "oof_net_value": net_val,
            }
        )

    df_res = pd.DataFrame(results).sort_values(by="cv_pr_auc", ascending=False).reset_index(drop=True)
    logger.info("Imbalance benchmark winner by PR-AUC: %s", df_res.iloc[0]["strategy"])
    return df_res
