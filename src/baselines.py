"""Simple forecasting baselines for stage-2 sanity checks."""

from __future__ import annotations

import pandas as pd

from src.backtest import BacktestWindow
from src.evaluate import add_demand_regime, grouped_regression_metrics, summarize_regression_metrics


def add_seasonal_naive_predictions(
    frame: pd.DataFrame,
    lag_feature_column: str = "lag_7",
    prediction_col: str = "seasonal_naive_pred",
) -> pd.DataFrame:
    """Add seasonal naive predictions using a precomputed seven-day lag."""

    if lag_feature_column not in frame.columns:
        raise ValueError(
            f"Seasonal naive baseline requires the feature column '{lag_feature_column}'."
        )

    predictions = frame.copy()
    predictions[prediction_col] = predictions[lag_feature_column]
    return predictions


def evaluate_seasonal_naive_by_fold(
    frame: pd.DataFrame,
    windows: list[BacktestWindow],
    date_col: str,
    target_col: str,
    series_id_col: str,
    prediction_col: str = "seasonal_naive_pred",
) -> pd.DataFrame:
    """Evaluate the seasonal naive baseline separately for each validation fold."""

    if prediction_col not in frame.columns:
        raise ValueError(
            f"Prediction column '{prediction_col}' is not present in the modeling frame."
        )

    results: list[pd.DataFrame] = []

    for window in windows:
        validation_frame = frame[
            (frame[date_col] >= window.validation_start_date)
            & (frame[date_col] <= window.validation_end_date)
        ].copy()

        validation_frame = validation_frame.dropna(subset=[prediction_col])
        if validation_frame.empty:
            continue

        fold_metrics = summarize_regression_metrics(
            validation_frame,
            actual_col=target_col,
            prediction_col=prediction_col,
        )
        fold_rows = [
            {
                "fold_id": window.fold_id,
                "segment_type": "overall",
                "group_column": "overall",
                "group_value": "all",
                "n_rows": int(len(validation_frame)),
                **fold_metrics,
            }
        ]

        group_columns = [column for column in ["is_weekend", "event_flag"] if column in validation_frame.columns]
        regime_frame = add_demand_regime(
            validation_frame,
            series_id_col=series_id_col,
            target_col=target_col,
        )
        group_columns.append("demand_regime")

        for group_column in group_columns:
            metrics_frame = grouped_regression_metrics(
                regime_frame if group_column == "demand_regime" else validation_frame,
                actual_col=target_col,
                prediction_col=prediction_col,
                group_col=group_column,
            )
            metrics_frame["fold_id"] = window.fold_id
            metrics_frame["segment_type"] = "grouped"
            fold_rows.extend(metrics_frame.to_dict(orient="records"))

        results.append(pd.DataFrame(fold_rows))

    if not results:
        return pd.DataFrame(
            columns=[
                "fold_id",
                "segment_type",
                "group_column",
                "group_value",
                "n_rows",
                "mae",
                "rmse",
                "wape",
            ]
        )

    return pd.concat(results, ignore_index=True)
