"""Configuration models and loaders for the M5 forecasting project."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.utils import load_yaml_config


@dataclass(frozen=True)
class SubsetConfig:
    """Optional filters for narrowing the working dataset."""

    selected_states: list[str] | None
    selected_stores: list[str] | None
    selected_departments: list[str] | None
    top_n_series_by_total_demand: int | None


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration for the project pipelines."""

    raw_data_dir: Path
    processed_data_dir: Path
    output_panel_path: Path
    subset: SubsetConfig
    modeling: "ModelingConfig"
    training: "TrainingConfig"


@dataclass(frozen=True)
class ModelingConfig:
    """Configuration for stage-2 feature generation and backtesting."""

    date_column_name: str
    target_column_name: str
    series_id_column_name: str
    forecast_horizon: int
    lag_list: list[int]
    rolling_window_list: list[int]
    minimum_history_required: int
    number_of_backtest_folds: int
    step_size_between_folds: int
    feature_dataset_output_path: Path
    split_metadata_output_path: Path
    baseline_metrics_output_path: Path


@dataclass(frozen=True)
class TrainingHyperparameters:
    """Hyperparameters for the stage-3 GBM model."""

    learning_rate: float
    n_estimators: int
    max_depth: int
    min_child_weight: float
    subsample: float
    colsample_bytree: float
    random_state: int


@dataclass(frozen=True)
class TrainingConfig:
    """Configuration for stage-3 fold-by-fold GBM training."""

    model_type: str
    target_column_name: str
    date_column_name: str
    series_id_column_name: str
    modeling_dataset_path: Path
    split_metadata_path: Path
    feature_exclusion_list: list[str]
    categorical_column_list: list[str]
    fold_predictions_output_path: Path
    fold_metrics_output_path: Path
    aggregate_metrics_output_path: Path
    feature_importance_output_path: Path
    hyperparameters: TrainingHyperparameters


def load_project_config(config_path: str | Path) -> ProjectConfig:
    """Load and validate project configuration from a YAML file."""

    config_file = Path(config_path)
    config_dict = load_yaml_config(config_file)

    try:
        raw_data_dir = Path(config_dict["raw_data_dir"])
        processed_data_dir = Path(config_dict["processed_data_dir"])
        output_panel_path = Path(config_dict["output_panel_path"])
    except KeyError as exc:
        raise KeyError(f"Missing required config key: {exc.args[0]}") from exc

    subset_raw = config_dict.get("subset", {})
    if not isinstance(subset_raw, dict):
        raise TypeError("Config key 'subset' must be a mapping when provided.")

    subset = SubsetConfig(
        selected_states=_validate_optional_string_list(
            subset_raw.get("selected_states"),
            field_name="subset.selected_states",
        ),
        selected_stores=_validate_optional_string_list(
            subset_raw.get("selected_stores"),
            field_name="subset.selected_stores",
        ),
        selected_departments=_validate_optional_string_list(
            subset_raw.get("selected_departments"),
            field_name="subset.selected_departments",
        ),
        top_n_series_by_total_demand=_validate_optional_positive_int(
            subset_raw.get("top_n_series_by_total_demand"),
            field_name="subset.top_n_series_by_total_demand",
        ),
    )

    modeling_raw = config_dict.get("modeling", {})
    if not isinstance(modeling_raw, dict):
        raise TypeError("Config key 'modeling' must be a mapping when provided.")

    modeling = ModelingConfig(
        date_column_name=_validate_required_string(
            modeling_raw.get("date_column_name", "date"),
            field_name="modeling.date_column_name",
        ),
        target_column_name=_validate_required_string(
            modeling_raw.get("target_column_name", "y"),
            field_name="modeling.target_column_name",
        ),
        series_id_column_name=_validate_required_string(
            modeling_raw.get("series_id_column_name", "series_id"),
            field_name="modeling.series_id_column_name",
        ),
        forecast_horizon=_validate_required_positive_int(
            modeling_raw.get("forecast_horizon", 28),
            field_name="modeling.forecast_horizon",
        ),
        lag_list=_validate_required_positive_int_list(
            modeling_raw.get("lag_list", [1, 7, 14, 28]),
            field_name="modeling.lag_list",
        ),
        rolling_window_list=_validate_required_positive_int_list(
            modeling_raw.get("rolling_window_list", [7, 28]),
            field_name="modeling.rolling_window_list",
        ),
        minimum_history_required=_validate_required_positive_int(
            modeling_raw.get("minimum_history_required", 56),
            field_name="modeling.minimum_history_required",
        ),
        number_of_backtest_folds=_validate_required_positive_int(
            modeling_raw.get("number_of_backtest_folds", 3),
            field_name="modeling.number_of_backtest_folds",
        ),
        step_size_between_folds=_validate_required_positive_int(
            modeling_raw.get("step_size_between_folds", 28),
            field_name="modeling.step_size_between_folds",
        ),
        feature_dataset_output_path=Path(
            modeling_raw.get(
                "feature_dataset_output_path",
                "data/processed/modeling_dataset_stage2.parquet",
            )
        ),
        split_metadata_output_path=Path(
            modeling_raw.get(
                "split_metadata_output_path",
                "data/processed/backtest_windows_stage2.csv",
            )
        ),
        baseline_metrics_output_path=Path(
            modeling_raw.get(
                "baseline_metrics_output_path",
                "data/processed/baseline_metrics_stage2.csv",
            )
        ),
    )

    training_raw = config_dict.get("training", {})
    if not isinstance(training_raw, dict):
        raise TypeError("Config key 'training' must be a mapping when provided.")

    hyperparameters_raw = training_raw.get("hyperparameters", {})
    if not isinstance(hyperparameters_raw, dict):
        raise TypeError("Config key 'training.hyperparameters' must be a mapping.")

    training = TrainingConfig(
        model_type=_validate_required_string(
            training_raw.get("model_type", "xgboost"),
            field_name="training.model_type",
        ),
        target_column_name=_validate_required_string(
            training_raw.get("target_column_name", modeling.target_column_name),
            field_name="training.target_column_name",
        ),
        date_column_name=_validate_required_string(
            training_raw.get("date_column_name", modeling.date_column_name),
            field_name="training.date_column_name",
        ),
        series_id_column_name=_validate_required_string(
            training_raw.get("series_id_column_name", modeling.series_id_column_name),
            field_name="training.series_id_column_name",
        ),
        modeling_dataset_path=Path(
            training_raw.get(
                "modeling_dataset_path",
                str(modeling.feature_dataset_output_path),
            )
        ),
        split_metadata_path=Path(
            training_raw.get(
                "split_metadata_path",
                str(modeling.split_metadata_output_path),
            )
        ),
        feature_exclusion_list=_validate_optional_string_list(
            training_raw.get("feature_exclusion_list", []),
            field_name="training.feature_exclusion_list",
        )
        or [],
        categorical_column_list=_validate_optional_string_list(
            training_raw.get("categorical_column_list", []),
            field_name="training.categorical_column_list",
        )
        or [],
        fold_predictions_output_path=Path(
            training_raw.get(
                "fold_predictions_output_path",
                "data/processed/xgboost_fold_predictions_stage3.csv",
            )
        ),
        fold_metrics_output_path=Path(
            training_raw.get(
                "fold_metrics_output_path",
                "data/processed/xgboost_fold_metrics_stage3.csv",
            )
        ),
        aggregate_metrics_output_path=Path(
            training_raw.get(
                "aggregate_metrics_output_path",
                "data/processed/xgboost_aggregate_metrics_stage3.csv",
            )
        ),
        feature_importance_output_path=Path(
            training_raw.get(
                "feature_importance_output_path",
                "data/processed/xgboost_feature_importance_stage3.csv",
            )
        ),
        hyperparameters=TrainingHyperparameters(
            learning_rate=_validate_required_float(
                hyperparameters_raw.get("learning_rate", 0.05),
                field_name="training.hyperparameters.learning_rate",
            ),
            n_estimators=_validate_required_positive_int(
                hyperparameters_raw.get("n_estimators", 300),
                field_name="training.hyperparameters.n_estimators",
            ),
            max_depth=_validate_required_positive_int(
                hyperparameters_raw.get("max_depth", 8),
                field_name="training.hyperparameters.max_depth",
            ),
            min_child_weight=_validate_required_positive_float(
                hyperparameters_raw.get("min_child_weight", 1.0),
                field_name="training.hyperparameters.min_child_weight",
            ),
            subsample=_validate_fraction(
                hyperparameters_raw.get("subsample", 0.8),
                field_name="training.hyperparameters.subsample",
            ),
            colsample_bytree=_validate_fraction(
                hyperparameters_raw.get("colsample_bytree", 0.8),
                field_name="training.hyperparameters.colsample_bytree",
            ),
            random_state=_validate_required_int(
                hyperparameters_raw.get("random_state", 42),
                field_name="training.hyperparameters.random_state",
            ),
        ),
    )

    return ProjectConfig(
        raw_data_dir=raw_data_dir,
        processed_data_dir=processed_data_dir,
        output_panel_path=output_panel_path,
        subset=subset,
        modeling=modeling,
        training=training,
    )


def _validate_optional_string_list(value: Any, field_name: str) -> list[str] | None:
    """Validate an optional list of strings from the YAML config."""

    if value is None:
        return None
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise TypeError(f"Config key '{field_name}' must be null or a list of strings.")
    return value


def _validate_optional_positive_int(value: Any, field_name: str) -> int | None:
    """Validate an optional positive integer from the YAML config."""

    if value is None:
        return None
    if not isinstance(value, int) or value <= 0:
        raise TypeError(f"Config key '{field_name}' must be null or a positive integer.")
    return value


def _validate_required_string(value: Any, field_name: str) -> str:
    """Validate a required string from the YAML config."""

    if not isinstance(value, str) or not value.strip():
        raise TypeError(f"Config key '{field_name}' must be a non-empty string.")
    return value


def _validate_required_positive_int(value: Any, field_name: str) -> int:
    """Validate a required positive integer from the YAML config."""

    if not isinstance(value, int) or value <= 0:
        raise TypeError(f"Config key '{field_name}' must be a positive integer.")
    return value


def _validate_required_positive_int_list(value: Any, field_name: str) -> list[int]:
    """Validate a required list of positive integers from the YAML config."""

    if not isinstance(value, list) or not value:
        raise TypeError(f"Config key '{field_name}' must be a non-empty list of integers.")
    if not all(isinstance(item, int) and item > 0 for item in value):
        raise TypeError(
            f"Config key '{field_name}' must contain only positive integers."
        )
    return value


def _validate_required_float(value: Any, field_name: str) -> float:
    """Validate a required float-like configuration value."""

    if not isinstance(value, (int, float)):
        raise TypeError(f"Config key '{field_name}' must be numeric.")
    return float(value)


def _validate_required_positive_float(value: Any, field_name: str) -> float:
    """Validate a required positive float-like configuration value."""

    numeric_value = _validate_required_float(value, field_name)
    if numeric_value <= 0:
        raise TypeError(f"Config key '{field_name}' must be positive.")
    return numeric_value


def _validate_fraction(value: Any, field_name: str) -> float:
    """Validate a fractional float in the interval (0, 1]."""

    numeric_value = _validate_required_positive_float(value, field_name)
    if numeric_value > 1:
        raise TypeError(f"Config key '{field_name}' must be between 0 and 1.")
    return numeric_value


def _validate_required_int(value: Any, field_name: str) -> int:
    """Validate a required integer configuration value."""

    if not isinstance(value, int):
        raise TypeError(f"Config key '{field_name}' must be an integer.")
    return value
