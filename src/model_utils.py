"""Helpers for stage-3 model loading, preparation, and persistence."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import TrainingConfig
from src.utils import ensure_directory


def load_dataframe_with_fallback(path: Path, parse_dates: list[str] | None = None) -> tuple[pd.DataFrame, Path]:
    """Load a dataframe from parquet or csv, falling back to csv when needed."""

    if path.exists():
        return _read_dataframe(path, parse_dates=parse_dates), path

    fallback_csv_path = path.with_suffix(".csv")
    if fallback_csv_path.exists():
        return _read_dataframe(fallback_csv_path, parse_dates=parse_dates), fallback_csv_path

    raise FileNotFoundError(
        f"Expected dataset was not found at {path} or {fallback_csv_path}."
    )


def determine_feature_columns(frame: pd.DataFrame, training_config: TrainingConfig) -> list[str]:
    """Derive feature columns by excluding configured and non-feature fields."""

    excluded_columns = {
        training_config.target_column_name,
        training_config.date_column_name,
        training_config.series_id_column_name,
        "seasonal_naive_pred",
    }
    excluded_columns.update(training_config.feature_exclusion_list)

    feature_columns = [
        column
        for column in frame.columns
        if column not in excluded_columns
    ]

    if not feature_columns:
        raise ValueError("No feature columns remain after applying the exclusion rules.")

    return feature_columns


def prepare_fold_matrices(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    feature_columns: list[str],
    categorical_columns: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prepare fold-specific feature matrices with explicit categorical encoding."""

    train_matrix = train_frame.loc[:, feature_columns].copy()
    validation_matrix = validation_frame.loc[:, feature_columns].copy()

    active_categorical_columns = [
        column for column in categorical_columns if column in feature_columns
    ]

    for column in active_categorical_columns:
        train_matrix[column], validation_matrix[column] = _encode_categorical_column(
            train_matrix[column],
            validation_matrix[column],
        )

    for column in feature_columns:
        if column in active_categorical_columns:
            continue

        if pd.api.types.is_bool_dtype(train_matrix[column]):
            train_matrix[column] = train_matrix[column].astype("int8")
            validation_matrix[column] = validation_matrix[column].astype("int8")
            continue

        if pd.api.types.is_object_dtype(train_matrix[column]) or pd.api.types.is_string_dtype(train_matrix[column]):
            raise ValueError(
                f"Feature column '{column}' is string-like but is not listed in "
                "training.categorical_column_list."
            )

    return train_matrix, validation_matrix


def build_xgboost_regressor(training_config: TrainingConfig):
    """Construct the single supported stage-3 GBM model."""

    if training_config.model_type.lower() != "xgboost":
        raise ValueError(
            "Stage 3 currently supports only model_type='xgboost' because LightGBM "
            "is not part of the current project dependencies."
        )

    try:
        from xgboost import XGBRegressor
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "XGBoost is required for stage 3. Install the project dependencies from "
            "requirements.txt before running the training pipeline."
        ) from exc

    params = training_config.hyperparameters
    return XGBRegressor(
        objective="reg:squarederror",
        learning_rate=params.learning_rate,
        n_estimators=params.n_estimators,
        max_depth=params.max_depth,
        min_child_weight=params.min_child_weight,
        subsample=params.subsample,
        colsample_bytree=params.colsample_bytree,
        random_state=params.random_state,
        n_jobs=-1,
    )


def feature_importance_frame(
    model,
    feature_columns: list[str],
    fold_id: int,
    importance_type: str = "gain",
) -> pd.DataFrame:
    """Extract fold-level XGBoost feature importance as a dataframe."""

    booster = model.get_booster()
    importance_map = booster.get_score(importance_type=importance_type)

    frame = pd.DataFrame(
        {
            "fold_id": fold_id,
            "importance_scope": "fold",
            "importance_type": importance_type,
            "feature_name": feature_columns,
            "importance": [float(importance_map.get(name, 0.0)) for name in feature_columns],
        }
    )
    frame = frame.sort_values("importance", ascending=False).reset_index(drop=True)
    frame["rank"] = range(1, len(frame) + 1)
    return frame


def average_feature_importance(feature_importance: pd.DataFrame) -> pd.DataFrame:
    """Average feature importance across folds."""

    aggregated = (
        feature_importance.groupby(["importance_type", "feature_name"], as_index=False)["importance"]
        .mean()
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    aggregated["fold_id"] = pd.NA
    aggregated["importance_scope"] = "mean_across_folds"
    aggregated["rank"] = range(1, len(aggregated) + 1)

    return aggregated[
        ["fold_id", "importance_scope", "importance_type", "feature_name", "importance", "rank"]
    ]


def save_csv(frame: pd.DataFrame, path: Path) -> Path:
    """Save a dataframe to csv, forcing a csv suffix if needed."""

    output_path = path if path.suffix.lower() == ".csv" else path.with_suffix(".csv")
    ensure_directory(output_path.parent)
    frame.to_csv(output_path, index=False)
    return output_path


def _read_dataframe(path: Path, parse_dates: list[str] | None = None) -> pd.DataFrame:
    """Read a dataframe from parquet or csv based on file suffix."""

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, parse_dates=parse_dates)

    frame = pd.read_parquet(path)
    if parse_dates:
        for column in parse_dates:
            if column in frame.columns:
                frame[column] = pd.to_datetime(frame[column], errors="raise")
    return frame


def _encode_categorical_column(
    train_series: pd.Series,
    validation_series: pd.Series,
) -> tuple[pd.Series, pd.Series]:
    """Encode categorical string values with training-only mappings."""

    train_values = train_series.astype("string").fillna("__missing__")
    validation_values = validation_series.astype("string").fillna("__missing__")

    categories = pd.Index(train_values.unique())
    mapping = {category: code for code, category in enumerate(categories)}

    encoded_train = train_values.map(mapping).astype("int32")
    encoded_validation = validation_values.map(mapping).fillna(-1).astype("int32")

    return encoded_train, encoded_validation
