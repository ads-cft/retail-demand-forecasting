"""Time-aware backtest window generation for forecasting experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import pandas as pd


@dataclass(frozen=True)
class BacktestWindow:
    """A single rolling-origin train and validation window."""

    fold_id: int
    train_start_date: pd.Timestamp
    train_end_date: pd.Timestamp
    validation_start_date: pd.Timestamp
    validation_end_date: pd.Timestamp
    window_type: str
    forecast_horizon: int


def generate_backtest_windows(
    dates: pd.Series,
    forecast_horizon: int,
    number_of_folds: int,
    step_size: int,
    minimum_history_required: int,
    window_type: str = "expanding",
    rolling_train_size: int | None = None,
) -> list[BacktestWindow]:
    """Generate deterministic backtest windows from sorted calendar dates."""

    unique_dates = pd.Index(pd.to_datetime(dates, errors="raise")).sort_values().unique()
    if len(unique_dates) == 0:
        raise ValueError("Cannot generate backtest windows from an empty date series.")

    if window_type not in {"expanding", "rolling"}:
        raise ValueError("window_type must be either 'expanding' or 'rolling'.")

    windows: list[BacktestWindow] = []

    for fold_offset in range(number_of_folds):
        validation_end_index = len(unique_dates) - 1 - (fold_offset * step_size)
        validation_start_index = validation_end_index - forecast_horizon + 1
        train_end_index = validation_start_index - 1

        if validation_start_index < 0 or train_end_index < 0:
            break

        if window_type == "expanding":
            train_start_index = 0
        else:
            if rolling_train_size is None:
                raise ValueError(
                    "rolling_train_size must be provided when window_type='rolling'."
                )
            train_start_index = max(0, train_end_index - rolling_train_size + 1)

        train_length = train_end_index - train_start_index + 1
        if train_length < minimum_history_required:
            break

        windows.append(
            BacktestWindow(
                fold_id=number_of_folds - fold_offset,
                train_start_date=unique_dates[train_start_index],
                train_end_date=unique_dates[train_end_index],
                validation_start_date=unique_dates[validation_start_index],
                validation_end_date=unique_dates[validation_end_index],
                window_type=window_type,
                forecast_horizon=forecast_horizon,
            )
        )

    windows.reverse()
    for fold_number, window in enumerate(windows, start=1):
        windows[fold_number - 1] = BacktestWindow(
            fold_id=fold_number,
            train_start_date=window.train_start_date,
            train_end_date=window.train_end_date,
            validation_start_date=window.validation_start_date,
            validation_end_date=window.validation_end_date,
            window_type=window.window_type,
            forecast_horizon=window.forecast_horizon,
        )

    return windows


def windows_to_frame(windows: list[BacktestWindow]) -> pd.DataFrame:
    """Convert backtest window metadata into a tabular format."""

    if not windows:
        return pd.DataFrame(
            columns=[
                "fold_id",
                "train_start_date",
                "train_end_date",
                "validation_start_date",
                "validation_end_date",
                "window_type",
                "forecast_horizon",
            ]
        )

    return pd.DataFrame([asdict(window) for window in windows])
