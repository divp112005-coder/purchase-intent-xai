"""SHAP (global & local) and LIME explainability wrappers for session predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.pipeline import Pipeline

from src.utils.logger import get_logger

logger = get_logger(__name__)


class SessionExplainer:
    """Cached SHAP TreeExplainer and LIME wrapper for a fitted model Pipeline."""

    def __init__(
        self,
        pipeline: Pipeline,
        background_X: pd.DataFrame | None = None,
        random_seed: int = 42,
    ) -> None:
        """Initialize and cache the SHAP explainer once.

        Args:
            pipeline: Fitted scikit-learn ``Pipeline`` with ``preprocessor``
                and ``model`` steps (and optional ``feature_engineer``).
            background_X: Optional raw background DataFrame used to initialize
                ``LimeTabularExplainer`` lazily or at startup.
            random_seed: Random seed for LIME sampling reproducibility.
        """
        self.pipeline = pipeline
        self.random_seed = random_seed
        self.model = pipeline.named_steps["model"]
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.feature_engineer = pipeline.named_steps.get("feature_engineer")
        self.feature_names: list[str] = [str(f) for f in self.preprocessor.get_feature_names_out()]

        self._shap_explainer = self._build_shap_explainer()
        self._lime_explainer: LimeTabularExplainer | None = None
        if background_X is not None:
            self._init_lime(background_X)

    def _build_shap_explainer(self) -> Any:
        """Build and cache SHAP TreeExplainer for tree models."""
        try:
            explainer = shap.TreeExplainer(self.model)
            logger.info("Initialized cached SHAP TreeExplainer for %s", type(self.model).__name__)
            return explainer
        except Exception as exc:
            logger.warning(
                "TreeExplainer unavailable for %s (%s); falling back to shap.Explainer.",
                type(self.model).__name__,
                exc,
            )
            return shap.Explainer(self.model)

    def transform_features(self, X: pd.DataFrame) -> np.ndarray:
        """Run feature engineering and preprocessing on raw session rows."""
        df = self.feature_engineer.transform(X) if self.feature_engineer is not None else X
        transformed = self.preprocessor.transform(df)
        return np.asarray(transformed, dtype=float)

    def _extract_positive_shap(self, shap_values: Any) -> np.ndarray:
        """Normalize SHAP output across binary/list/3D array shapes to (n_rows, n_features)."""
        if isinstance(shap_values, list):
            arr = np.asarray(shap_values[1], dtype=float)
        else:
            arr = np.asarray(shap_values, dtype=float)
            if arr.ndim == 3:
                arr = arr[:, :, 1]
        return arr

    def _extract_base_value(self) -> float:
        expected = getattr(self._shap_explainer, "expected_value", 0.0)
        if isinstance(expected, (list, np.ndarray)):
            arr = np.asarray(expected, dtype=float).ravel()
            return float(arr[1] if len(arr) > 1 else arr[0])
        return float(expected)

    def global_importance(self, X_sample: pd.DataFrame, top_n: int = 15) -> pd.DataFrame:
        """Compute global SHAP feature importance (mean |SHAP|) over a sample."""
        X_mat = self.transform_features(X_sample)
        raw_shap = self._shap_explainer.shap_values(X_mat)
        shap_mat = self._extract_positive_shap(raw_shap)
        mean_abs = np.mean(np.abs(shap_mat), axis=0)
        df_imp = (
            pd.DataFrame({"feature": self.feature_names, "mean_abs_shap": mean_abs})
            .sort_values(by="mean_abs_shap", ascending=False)
            .head(top_n)
            .reset_index(drop=True)
        )
        return df_imp

    def explain_local_shap(self, X_single: pd.DataFrame, top_k: int = 5) -> dict[str, Any]:
        """Compute local SHAP explanation for a single session row."""
        if len(X_single) != 1:
            raise ValueError(f"explain_local_shap expects 1 row, got {len(X_single)}.")

        X_mat = self.transform_features(X_single)
        raw_shap = self._shap_explainer.shap_values(X_mat)
        shap_vec = self._extract_positive_shap(raw_shap)[0]
        base_value = self._extract_base_value()

        order = np.argsort(np.abs(shap_vec))[::-1][:top_k]
        top_contributions = [
            {
                "feature": self.feature_names[idx],
                "shap_value": float(shap_vec[idx]),
                "direction": (
                    "pushes_toward_purchase" if shap_vec[idx] >= 0 else "pushes_away_from_purchase"
                ),
            }
            for idx in order
        ]
        return {
            "base_value": base_value,
            "shap_values": shap_vec,
            "transformed_row": X_mat[0],
            "top_contributions": top_contributions,
        }

    def _init_lime(self, background_X: pd.DataFrame) -> None:
        bg_mat = self.transform_features(background_X)
        self._lime_explainer = LimeTabularExplainer(
            training_data=bg_mat,
            feature_names=self.feature_names,
            class_names=["Non-Buyer", "Buyer"],
            mode="classification",
            random_state=self.random_seed,
        )

    def explain_local_lime(
        self,
        X_single: pd.DataFrame,
        background_X: pd.DataFrame | None = None,
        num_features: int = 8,
    ) -> list[dict[str, Any]]:
        """Compute an independent local LIME explanation for a single session row."""
        if len(X_single) != 1:
            raise ValueError(f"explain_local_lime expects 1 row, got {len(X_single)}.")

        if self._lime_explainer is None:
            if background_X is None:
                raise ValueError("background_X must be provided on first LIME call.")
            self._init_lime(background_X)

        assert self._lime_explainer is not None
        row_mat = self.transform_features(X_single)[0]
        exp = self._lime_explainer.explain_instance(
            data_row=row_mat,
            predict_fn=self.model.predict_proba,
            num_features=num_features,
        )
        return [
            {
                "feature_rule": str(rule),
                "weight": float(weight),
                "direction": (
                    "pushes_toward_purchase" if weight >= 0 else "pushes_away_from_purchase"
                ),
            }
            for rule, weight in exp.as_list()
        ]
