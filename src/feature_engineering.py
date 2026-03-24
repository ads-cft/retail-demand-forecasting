"""Leakage-safe feature engineering for the stage-2 modeling dataset."""

from __future__ import annotations

import pandas as pd

from src.config import ModelingConfig


def build_features(panel: pd.DataFrame, modeling_config: ModelingConfig) -> pd.DataFrame:
    """Create leakage-safe target, calendar, and price history features."""

    date_col = modeling_config.date_column_name
    target_col = modeling_config.target_column_name
    series_col = modeling_config.series_id_column_name

    required_columns = [date_col, target_col, series_col]
    missing_columns = [column for column in required_columns if column not in panel.columns]
    if missing_columns:
        missing_display = ", ".join(missing_columns)
        raise ValueError(
            "Processed panel is missing columns required for feature engineering: "
            f"{missing_display}"
        )

    features = panel.copy()
    features[date_col] = pd.to_datetime(features[date_col], errors="raise")
    features = features.sort_values([series_col, date_col]).reset_index(drop=True)

    features = _add_lag_features(features, modeling_config)
    features = _add_rolling_target_features(features, modeling_config)
    features = _add_calendar_features(features, date_col)
    features = _add_price_features(features, modeling_config)

    return features


def required_history_feature_columns(modeling_config: ModelingConfig) -> list[str]:
    """Return the lag and rolling feature columns required for usable modeling rows."""

    columns: list[str] = []
    for lag in modeling_config.lag_list:
        columns.append(f"lag_{lag}")
    for window in modeling_config.rolling_window_list:
        columns.append(f"rolling_mean_{window}")
        columns.append(f"rolling_std_{window}")
    return columns


def _add_lag_features(frame: pd.DataFrame, modeling_config: ModelingConfig) -> pd.DataFrame:
    """Add per-series lag features for the target column."""

    target_col = modeling_config.target_column_name
    series_col = modeling_config.series_id_column_name

    for lag in modeling_config.lag_list:
        frame[f"lag_{lag}"] = frame.groupby(series_col, sort=False)[target_col].shift(lag)

    return frame


def _add_rolling_target_features(
    frame: pd.DataFrame,
    modeling_config: ModelingConfig,
) -> pd.DataFrame:
    """Add leakage-safe per-series rolling statistics for the target column."""

    target_col = modeling_config.target_column_name
    series_col = modeling_config.series_id_column_name
    grouped_target = frame.groupby(series_col, sort=False)[target_col]

    for window in modeling_config.rolling_window_list:
        shifted_history = grouped_target.shift(1)
        frame[f"rolling_mean_{window}"] = (
            shifted_history.groupby(frame[series_col], sort=False)
            .rolling(window=window, min_periods=window)
            .mean()
            .reset_index(level=0, drop=True)
        )
        frame[f"rolling_std_{window}"] = (
            shifted_history.groupby(frame[series_col], sort=False)
            .rolling(window=window, min_periods=window)
            .std()
            .reset_index(level=0, drop=True)
        )

    return frame


def _add_calendar_features(frame: pd.DataFrame, date_col: str) -> pd.DataFrame:
    """Add simple calendar features derived from the date column."""

    dates = frame[date_col]
    iso_calendar = dates.dt.isocalendar()

    frame["dayofweek"] = dates.dt.dayofweek
    frame["weekofyear"] = iso_calendar.week.astype("int64")
    frame["month"] = dates.dt.month
    frame["quarter"] = dates.dt.quarter
    frame["is_weekend"] = dates.dt.dayofweek.isin([5, 6]).astype("int64")

    return frame


def _add_price_features(frame: pd.DataFrame, modeling_config: ModelingConfig) -> pd.DataFrame:
    """Add simple price history features when the panel includes sell_price."""

    if "sell_price" not in frame.columns:
        return frame

    series_col = modeling_config.series_id_column_name
    grouped_price = frame.groupby(series_col, sort=False)["sell_price"]

    frame["price_lag_1"] = grouped_price.shift(1)
    frame["price_change_1"] = frame["sell_price"] - frame["price_lag_1"]

    shifted_price = grouped_price.shift(1)
    frame["rolling_price_mean_7"] = (
        shifted_price.groupby(frame[series_col], sort=False)
        .rolling(window=7, min_periods=7)
        .mean()
        .reset_index(level=0, drop=True)
    )

    return frame
