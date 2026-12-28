"""Unit tests for evaluation metrics, threshold tuning, and ModelTrainer."""

from __future__ import annotations

import numpy as np

from src.models.evaluate import (
    compute_classification_metrics,
    compute_expected_business_value,
    tune_value_based_threshold,
)
from src.models.trainer import ModelTrainer


def test_compute_classification_metrics_and_business_value() -> None:
    """Metric suite and expected business value match exact hand-calculated values."""
    y_true = np.array([0, 0, 1, 1])
    y_prob = np.array([0.1, 0.4, 0.7, 0.9])

    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.5)
    assert metrics["recall"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["f1"] == 1.0
    assert metrics["confusion_matrix"] == [[2, 0], [0, 2]]

    net_val = compute_expected_business_value(
        y_true,
        y_prob,
        threshold=0.5,
        conversion_value=100.0,
        intervention_cost=10.0,
    )
    assert net_val == 180.0


def test_tune_value_based_threshold_selects_optimal_cutoff() -> None:
    """Threshold optimizer selects a value-maximizing threshold away from 0.5 when beneficial."""
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.15, 0.25, 0.35, 0.80])

    result = tune_value_based_threshold(
        y_true,
        y_prob,
        conversion_value=100.0,
        intervention_cost=10.0,
    )
    assert result.optimal_threshold <= 0.25
    assert result.max_net_value == 270.0
    assert not result.curve_df.empty


def test_model_trainer_builds_all_six_candidates() -> None:
    """ModelTrainer instantiates all six required algorithms."""
    trainer = ModelTrainer()
    candidates = trainer.build_candidate_models(scale_pos_weight=5.0)
    expected_names = {
        "LogisticRegression",
        "DecisionTree",
        "RandomForest",
        "XGBoost",
        "LightGBM",
        "CatBoost",
    }
    assert set(candidates.keys()) == expected_names
