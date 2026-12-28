"""OOP multi-model trainer with CV, hyperparameter tuning, and MLflow tracking."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from mlflow.models import infer_signature
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config.settings import PROJECT_ROOT, Settings, get_settings
from src.data.loader import load_sessions, split_features_target
from src.models.evaluate import (
    ThresholdOptimizationResult,
    compute_classification_metrics,
    compute_expected_business_value,
    tune_value_based_threshold,
)
from src.preprocessing.pipeline import build_model_pipeline, save_pipeline
from src.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class ModelRunResult:
    """Container for a single model's CV and held-out test evaluation."""

    model_name: str
    pipeline: Pipeline
    cv_pr_auc: float
    cv_roc_auc: float
    cv_recall: float
    cv_precision: float
    cv_f1: float
    cv_accuracy: float
    oof_probs: np.ndarray
    test_probs: np.ndarray
    test_metrics_default: dict[str, Any]
    best_params: dict[str, Any]
    mlflow_run_id: str


class ModelTrainer:
    """Train, tune, compare, log, and persist classification pipelines."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.seed = self.settings.project.random_seed

    def build_candidate_models(self, scale_pos_weight: float) -> dict[str, BaseEstimator]:
        """Instantiate the 6 required classification algorithms."""
        return {
            "LogisticRegression": LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=self.seed,
            ),
            "DecisionTree": DecisionTreeClassifier(
                max_depth=8,
                min_samples_leaf=20,
                class_weight="balanced",
                random_state=self.seed,
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                class_weight="balanced",
                random_state=self.seed,
                n_jobs=-1,
            ),
            "XGBoost": XGBClassifier(
                n_estimators=200,
                max_depth=5,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=self.seed,
                n_jobs=-1,
            ),
            "LightGBM": LGBMClassifier(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.05,
                num_leaves=31,
                class_weight="balanced",
                random_state=self.seed,
                verbosity=-1,
                n_jobs=-1,
            ),
            "CatBoost": CatBoostClassifier(
                iterations=300,
                depth=6,
                learning_rate=0.05,
                auto_class_weights="Balanced",
                random_seed=self.seed,
                verbose=0,
            ),
        }

    def _param_distributions(self) -> dict[str, dict[str, list[Any]]]:
        """Light hyperparameter search spaces for top boosting/tree models."""
        return {
            "RandomForest": {
                "model__n_estimators": [150, 250, 350],
                "model__max_depth": [8, 12, 16, None],
                "model__min_samples_leaf": [1, 5, 15],
            },
            "XGBoost": {
                "model__n_estimators": [150, 250, 350],
                "model__max_depth": [4, 5, 6],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__subsample": [0.8, 0.9, 1.0],
            },
            "LightGBM": {
                "model__n_estimators": [150, 250, 350],
                "model__num_leaves": [15, 31, 63],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__subsample": [0.8, 0.9, 1.0],
            },
            "CatBoost": {
                "model__iterations": [200, 350, 500],
                "model__depth": [4, 6, 8],
                "model__learning_rate": [0.03, 0.05, 0.1],
            },
        }

    def _maybe_tune_pipeline(
        self,
        model_name: str,
        pipeline: Pipeline,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        cv: StratifiedKFold,
        tune_models: set[str],
        n_iter: int,
    ) -> tuple[Pipeline, dict[str, Any]]:
        """Run RandomizedSearchCV on selected models; otherwise return cloned pipeline."""
        param_spaces = self._param_distributions()
        if model_name not in tune_models or model_name not in param_spaces:
            return clone(pipeline), {}

        logger.info("Tuning %s via RandomizedSearchCV (%d iterations)...", model_name, n_iter)
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=param_spaces[model_name],
            n_iter=n_iter,
            scoring="average_precision",
            cv=cv,
            random_state=self.seed,
            n_jobs=-1,
            refit=False,
        )
        search.fit(X_train, y_train)
        tuned_pipeline = clone(pipeline).set_params(**search.best_params_)
        logger.info("Best params for %s: %s", model_name, search.best_params_)
        return tuned_pipeline, dict(search.best_params_)

    def train_and_compare(
        self,
        tune_top_k: int = 3,
        n_iter: int = 6,
        register_best: bool = True,
    ) -> tuple[pd.DataFrame, ModelRunResult, ThresholdOptimizationResult]:
        """Train all 6 models, log to MLflow, tune threshold, and persist best artifact.

        Args:
            tune_top_k: Number of top boosting/ensemble models to lightly tune.
            n_iter: Number of RandomizedSearchCV parameter samples per tuned model.
            register_best: Whether to register the winning model in MLflow Model Registry.

        Returns:
            Tuple of ``(comparison_df, best_result, threshold_result)``.
        """
        df = load_sessions(settings=self.settings)
        X, y = split_features_target(df, settings=self.settings)

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.settings.data.test_size,
            random_state=self.seed,
            stratify=y,
        )

        pos_count = int((y_train == 1).sum())
        neg_count = int((y_train == 0).sum())
        scale_pos_weight = float(neg_count / max(pos_count, 1))

        cv = StratifiedKFold(
            n_splits=self.settings.modeling.cv_folds,
            shuffle=True,
            random_state=self.seed,
        )

        os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
        mlflow.set_tracking_uri(self.settings.paths.mlflow_tracking_uri.as_uri())
        mlflow.set_experiment(self.settings.modeling.mlflow_experiment_name)

        candidates = self.build_candidate_models(scale_pos_weight=scale_pos_weight)
        tune_targets = set(list(self._param_distributions().keys())[:tune_top_k])

        run_results: list[ModelRunResult] = []
        for model_name, estimator in candidates.items():
            base_pipeline = build_model_pipeline(
                estimator=estimator,
                settings=self.settings,
                include_engineered=True,
            )
            pipeline, best_params = self._maybe_tune_pipeline(
                model_name=model_name,
                pipeline=base_pipeline,
                X_train=X_train,
                y_train=y_train,
                cv=cv,
                tune_models=tune_targets,
                n_iter=n_iter,
            )

            cv_scores = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring={
                    "pr_auc": "average_precision",
                    "roc_auc": "roc_auc",
                    "recall": "recall",
                    "precision": "precision",
                    "f1": "f1",
                    "accuracy": "accuracy",
                },
                n_jobs=-1,
            )
            oof_probs = cross_val_predict(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                method="predict_proba",
                n_jobs=-1,
            )[:, 1]

            pipeline.fit(X_train, y_train)
            test_probs = pipeline.predict_proba(X_test)[:, 1]
            test_metrics = compute_classification_metrics(
                y_test,
                test_probs,
                threshold=self.settings.modeling.decision_threshold,
            )

            with mlflow.start_run(run_name=model_name) as run:
                mlflow.log_param("model_name", model_name)
                mlflow.log_param("random_seed", self.seed)
                mlflow.log_param("cv_folds", self.settings.modeling.cv_folds)
                for k, v in best_params.items():
                    mlflow.log_param(k, v)

                mlflow.log_metrics(
                    {
                        "cv_pr_auc": float(cv_scores["test_pr_auc"].mean()),
                        "cv_roc_auc": float(cv_scores["test_roc_auc"].mean()),
                        "cv_recall": float(cv_scores["test_recall"].mean()),
                        "cv_precision": float(cv_scores["test_precision"].mean()),
                        "cv_f1": float(cv_scores["test_f1"].mean()),
                        "cv_accuracy": float(cv_scores["test_accuracy"].mean()),
                        "test_pr_auc": test_metrics["pr_auc"],
                        "test_roc_auc": test_metrics["roc_auc"],
                        "test_recall": test_metrics["recall"],
                        "test_precision": test_metrics["precision"],
                        "test_f1": test_metrics["f1"],
                        "test_accuracy": test_metrics["accuracy"],
                    }
                )
                signature = infer_signature(X_train.head(5), test_probs[:5])
                mlflow.sklearn.log_model(
                    sk_model=pipeline,
                    name="model",
                    signature=signature,
                    serialization_format="cloudpickle",
                )
                run_id = run.info.run_id

            result = ModelRunResult(
                model_name=model_name,
                pipeline=pipeline,
                cv_pr_auc=float(cv_scores["test_pr_auc"].mean()),
                cv_roc_auc=float(cv_scores["test_roc_auc"].mean()),
                cv_recall=float(cv_scores["test_recall"].mean()),
                cv_precision=float(cv_scores["test_precision"].mean()),
                cv_f1=float(cv_scores["test_f1"].mean()),
                cv_accuracy=float(cv_scores["test_accuracy"].mean()),
                oof_probs=oof_probs,
                test_probs=test_probs,
                test_metrics_default=test_metrics,
                best_params=best_params,
                mlflow_run_id=run_id,
            )
            run_results.append(result)
            logger.info(
                "%s | CV PR-AUC=%.4f | CV Recall=%.4f | Test PR-AUC=%.4f | Test ROC-AUC=%.4f",
                model_name,
                result.cv_pr_auc,
                result.cv_recall,
                test_metrics["pr_auc"],
                test_metrics["roc_auc"],
            )

        run_results.sort(key=lambda r: (r.cv_pr_auc, r.cv_recall), reverse=True)
        best_result = run_results[0]

        # Value-based threshold optimization on out-of-fold probabilities (no test leakage)
        threshold_result = tune_value_based_threshold(
            y_true=y_train,
            y_prob=best_result.oof_probs,
            conversion_value=self.settings.business.conversion_value,
            intervention_cost=self.settings.business.intervention_cost,
        )
        optimal_thr = threshold_result.optimal_threshold
        test_metrics_tuned = compute_classification_metrics(
            y_test,
            best_result.test_probs,
            threshold=optimal_thr,
        )
        test_net_value = compute_expected_business_value(
            y_test,
            best_result.test_probs,
            threshold=optimal_thr,
            conversion_value=self.settings.business.conversion_value,
            intervention_cost=self.settings.business.intervention_cost,
        )

        # Log tuned threshold & test net value to the winning MLflow run
        with mlflow.start_run(run_id=best_result.mlflow_run_id):
            mlflow.log_param("optimal_threshold", optimal_thr)
            mlflow.log_metrics(
                {
                    "tuned_test_recall": test_metrics_tuned["recall"],
                    "tuned_test_precision": test_metrics_tuned["precision"],
                    "tuned_test_f1": test_metrics_tuned["f1"],
                    "tuned_test_accuracy": test_metrics_tuned["accuracy"],
                    "tuned_test_net_value": test_net_value,
                }
            )

        if register_best:
            model_uri = f"runs:/{best_result.mlflow_run_id}/model"
            mlflow.register_model(
                model_uri=model_uri,
                name=self.settings.modeling.mlflow_registered_model_name,
            )
            logger.info(
                "Registered best model '%s' in MLflow Registry as '%s'",
                best_result.model_name,
                self.settings.modeling.mlflow_registered_model_name,
            )

        save_pipeline(best_result.pipeline, self.settings.paths.best_pipeline_path)

        preprocessor = best_result.pipeline.named_steps["preprocessor"]
        transformed_feature_names = [str(f) for f in preprocessor.get_feature_names_out()]

        metadata = {
            "best_model_name": best_result.model_name,
            "mlflow_run_id": best_result.mlflow_run_id,
            "optimal_threshold": optimal_thr,
            "business_assumptions": {
                "conversion_value": self.settings.business.conversion_value,
                "intervention_cost": self.settings.business.intervention_cost,
            },
            "cv_metrics": {
                "pr_auc": best_result.cv_pr_auc,
                "roc_auc": best_result.cv_roc_auc,
                "recall": best_result.cv_recall,
                "precision": best_result.cv_precision,
                "f1": best_result.cv_f1,
                "accuracy": best_result.cv_accuracy,
            },
            "test_metrics_at_optimal_threshold": {
                **test_metrics_tuned,
                "net_business_value": test_net_value,
            },
            "raw_feature_columns": list(self.settings.data.feature_columns),
            "transformed_feature_names": transformed_feature_names,
            "best_params": best_result.best_params,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        meta_path = self.settings.paths.model_metadata_path
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        logger.info("Saved model metadata to %s", meta_path)

        comparison_rows = [
            {
                "model_name": r.model_name,
                "cv_pr_auc": r.cv_pr_auc,
                "cv_roc_auc": r.cv_roc_auc,
                "cv_recall": r.cv_recall,
                "cv_precision": r.cv_precision,
                "cv_f1": r.cv_f1,
                "cv_accuracy": r.cv_accuracy,
                "test_pr_auc": r.test_metrics_default["pr_auc"],
                "test_roc_auc": r.test_metrics_default["roc_auc"],
                "test_recall": r.test_metrics_default["recall"],
                "test_precision": r.test_metrics_default["precision"],
                "test_f1": r.test_metrics_default["f1"],
                "test_accuracy": r.test_metrics_default["accuracy"],
                "mlflow_run_id": r.mlflow_run_id,
            }
            for r in run_results
        ]
        comparison_df = pd.DataFrame(comparison_rows)
        return comparison_df, best_result, threshold_result


def _update_config_threshold(optimal_threshold: float, config_path: Path | None = None) -> None:
    """Persist the tuned decision threshold back into config/config.yaml."""
    path = config_path or (PROJECT_ROOT / "config" / "config.yaml")
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    updated = []
    for line in lines:
        if line.strip().startswith("decision_threshold:"):
            updated.append(f"  decision_threshold: {optimal_threshold}")
        else:
            updated.append(line)
    path.write_text("\n".join(updated) + "\n", encoding="utf-8")
    logger.info("Updated decision_threshold=%s in %s", optimal_threshold, path)


if __name__ == "__main__":
    trainer = ModelTrainer()
    comp_df, best_res, thr_res = trainer.train_and_compare()
    _update_config_threshold(thr_res.optimal_threshold)
    logger.info(
        "Winner: %s | Optimal threshold: %.2f | Max OOF net value: $%.2f",
        best_res.model_name,
        thr_res.optimal_threshold,
        thr_res.max_net_value,
    )
