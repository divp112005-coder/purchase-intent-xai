"""Typed configuration loader backed by config/config.yaml."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "config" / "config.yaml"


@dataclass(frozen=True)
class ProjectConfig:
    """Global project-level settings."""

    name: str
    random_seed: int


@dataclass(frozen=True)
class PathsConfig:
    """Resolved filesystem paths for data, models, and tracking."""

    dataset_path: Path
    data_dictionary_path: Path
    models_dir: Path
    baseline_pipeline_path: Path
    best_pipeline_path: Path
    model_metadata_path: Path
    mlflow_tracking_uri: Path


@dataclass(frozen=True)
class DataConfig:
    """Dataset schema, split, and feature-group definitions."""

    target: str
    test_size: float
    numeric_columns: tuple[str, ...]
    log1p_numeric_columns: tuple[str, ...]
    engineered_numeric_columns: tuple[str, ...]
    engineered_log1p_columns: tuple[str, ...]
    categorical_columns: tuple[str, ...]
    int_categorical_columns: tuple[str, ...]
    boolean_columns: tuple[str, ...]

    @property
    def other_numeric_columns(self) -> tuple[str, ...]:
        """Raw numeric columns that do not undergo log1p transformation."""
        log1p_set = set(self.log1p_numeric_columns)
        return tuple(col for col in self.numeric_columns if col not in log1p_set)

    @property
    def other_engineered_numeric_columns(self) -> tuple[str, ...]:
        """Engineered numeric columns that do not undergo log1p transformation."""
        log1p_set = set(self.engineered_log1p_columns)
        return tuple(col for col in self.engineered_numeric_columns if col not in log1p_set)

    @property
    def feature_columns(self) -> tuple[str, ...]:
        """All raw input feature columns in canonical order."""
        return self.numeric_columns + self.categorical_columns

    @property
    def expected_columns(self) -> tuple[str, ...]:
        """All expected CSV columns including the target."""
        return self.feature_columns + (self.target,)


@dataclass(frozen=True)
class ModelingConfig:
    """Modeling, cross-validation, and MLflow defaults."""

    decision_threshold: float
    cv_folds: int
    mlflow_experiment_name: str
    mlflow_registered_model_name: str


@dataclass(frozen=True)
class BusinessConfig:
    """Business value assumptions for threshold optimization."""

    conversion_value: float
    intervention_cost: float


@dataclass(frozen=True)
class Settings:
    """Single source of truth for all project configuration."""

    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    modeling: ModelingConfig
    business: BusinessConfig


def _resolve_path(raw_path: str, base_dir: Path = PROJECT_ROOT) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (base_dir / path).resolve()


def _require_mapping(raw: dict[str, Any], section: str) -> dict[str, Any]:
    if section not in raw or not isinstance(raw[section], dict):
        raise ValueError(f"Missing or invalid '{section}' section in config file.")
    return raw[section]


def load_settings(config_path: Path | str | None = None) -> Settings:
    """Load and validate project settings from a YAML file.

    Args:
        config_path: Optional path to a YAML configuration file. Defaults to
            ``config/config.yaml`` at the repository root.

    Returns:
        A frozen ``Settings`` instance with resolved paths.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If required sections or keys are missing or malformed.
    """
    resolved_config_path = (
        Path(config_path).resolve() if config_path is not None else DEFAULT_CONFIG_PATH
    )
    if not resolved_config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {resolved_config_path}")

    with resolved_config_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)

    if not isinstance(raw, dict):
        raise ValueError(f"Configuration file must contain a YAML mapping: {resolved_config_path}")

    project_raw = _require_mapping(raw, "project")
    paths_raw = _require_mapping(raw, "paths")
    data_raw = _require_mapping(raw, "data")
    modeling_raw = _require_mapping(raw, "modeling")
    business_raw = _require_mapping(raw, "business")

    return Settings(
        project=ProjectConfig(
            name=str(project_raw["name"]),
            random_seed=int(project_raw["random_seed"]),
        ),
        paths=PathsConfig(
            dataset_path=_resolve_path(str(paths_raw["dataset_path"])),
            data_dictionary_path=_resolve_path(str(paths_raw["data_dictionary_path"])),
            models_dir=_resolve_path(str(paths_raw["models_dir"])),
            baseline_pipeline_path=_resolve_path(str(paths_raw["baseline_pipeline_path"])),
            best_pipeline_path=_resolve_path(str(paths_raw["best_pipeline_path"])),
            model_metadata_path=_resolve_path(str(paths_raw["model_metadata_path"])),
            mlflow_tracking_uri=_resolve_path(str(paths_raw["mlflow_tracking_uri"])),
        ),
        data=DataConfig(
            target=str(data_raw["target"]),
            test_size=float(data_raw["test_size"]),
            numeric_columns=tuple(str(c) for c in data_raw["numeric_columns"]),
            log1p_numeric_columns=tuple(str(c) for c in data_raw["log1p_numeric_columns"]),
            engineered_numeric_columns=tuple(
                str(c) for c in data_raw["engineered_numeric_columns"]
            ),
            engineered_log1p_columns=tuple(str(c) for c in data_raw["engineered_log1p_columns"]),
            categorical_columns=tuple(str(c) for c in data_raw["categorical_columns"]),
            int_categorical_columns=tuple(str(c) for c in data_raw["int_categorical_columns"]),
            boolean_columns=tuple(str(c) for c in data_raw["boolean_columns"]),
        ),
        modeling=ModelingConfig(
            decision_threshold=float(modeling_raw["decision_threshold"]),
            cv_folds=int(modeling_raw["cv_folds"]),
            mlflow_experiment_name=str(modeling_raw["mlflow_experiment_name"]),
            mlflow_registered_model_name=str(modeling_raw["mlflow_registered_model_name"]),
        ),
        business=BusinessConfig(
            conversion_value=float(business_raw["conversion_value"]),
            intervention_cost=float(business_raw["intervention_cost"]),
        ),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached project settings loaded from the default config path."""
    return load_settings()
