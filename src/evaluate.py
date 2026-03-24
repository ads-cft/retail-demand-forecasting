"""Evaluation helpers for forecasting baselines and later models."""

from __future__ import annotations

import math

import pandas as pd


def mae(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Compute mean absolute error."""

    paired = _paired_values(y_true, y_pred)
    if paired.empty:
        return math.nan
    return float((paired["y_true"] - paired["y_pred"]).abs().mean())


def rmse(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Compute root mean squared error."""

    paired = _paired_values(y_true, y_pred)
    if paired.empty:
        return math.nan
    squared_error = (paired["y_true"] - paired["y_pred"]) ** 2
    return float(math.sqrt(squared_error.mean()))


def wape(y_true: pd.Series, y_pred: pd.Series) -> float:
    """Compute weighted absolute percentage error."""

    paired = _paired_values(y_true, y_pred)
    if paired.empty:
        return math.nan

    denominator = paired["y_true"].abs().sum()
    if denominator == 0:
        return math.nan

    numerator = (paired["y_true"] - paired["y_pred"]).abs().sum()
    return float(numerator / denominator)


def summarize_regression_metrics(
    frame: pd.DataFrame,
    actual_col: str,
    prediction_col: str,
) -> dict[str, float]:
    """Return a standard metric bundle for a prediction frame."""

    return {
        "mae": mae(frame[actual_col], frame[prediction_col]),
        "rmse": rmse(frame[actual_col], frame[prediction_col]),
        "wape": wape(frame[actual_col], frame[prediction_col]),
    }


def grouped_regression_metrics(
    frame: pd.DataFrame,
    actual_col: str,
    prediction_col: str,
    group_col: str,
) -> pd.DataFrame:
    """Compute standard regression metrics by a grouping column."""

    if group_col not in frame.columns:
        raise ValueError(f"Grouping column '{group_col}' is not present in the frame.")

    results: list[dict[str, object]] = []

    for group_value, group_frame in frame.groupby(group_col, dropna=False):
        metrics = summarize_regression_metrics(group_frame, actual_col, prediction_col)
        results.append(
            {
                "group_column": group_col,
                "group_value": group_value,
                "n_rows": int(len(group_frame)),
                **metrics,
            }
        )

    return pd.DataFrame(results)


def add_demand_regime(
    frame: pd.DataFrame,
    series_id_col: str,
    target_col: str,
    output_col: str = "demand_regime",
    quantile: float = 0.75,
) -> pd.DataFrame:
    """Add a leakage-safe high or low demand regime flag using shifted history."""

    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1.")

    result = frame.copy()
    historical_threshold = (
        result.groupby(series_id_col, sort=False)[target_col]
        .transform(lambda series: series.shift(1).expanding(min_periods=1).quantile(quantile))
    )

    result[output_col] = "unknown"
    has_threshold = historical_threshold.notna()
    result.loc[has_threshold, output_col] = "low"
    result.loc[has_threshold & (result[target_col] >= historical_threshold), output_col] = "high"

    return result


def _paired_values(y_true: pd.Series, y_pred: pd.Series) -> pd.DataFrame:
    """Align actual and predicted values and drop rows missing either value."""

    paired = pd.DataFrame({"y_true": y_true, "y_pred": y_pred}).dropna()
    return paired
