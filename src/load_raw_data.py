"""Load and validate the raw M5 Forecasting Accuracy source tables."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


SALES_REQUIRED_ID_COLUMNS = [
    "id",
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
]

CALENDAR_REQUIRED_COLUMNS = [
    "date",
    "wm_yr_wk",
    "d",
    "weekday",
    "wday",
    "month",
    "year",
    "event_name_1",
    "event_type_1",
    "event_name_2",
    "event_type_2",
    "snap_CA",
    "snap_TX",
    "snap_WI",
]

SELL_PRICES_REQUIRED_COLUMNS = [
    "store_id",
    "item_id",
    "wm_yr_wk",
    "sell_price",
]


def load_sales_train_validation(raw_data_dir: str | Path) -> pd.DataFrame:
    """Load the M5 training sales table and validate its schema."""

    file_path = Path(raw_data_dir) / "sales_train_validation.csv"
    sales = _read_csv(file_path)
    _validate_sales_schema(sales, file_path)
    return sales


def load_calendar(raw_data_dir: str | Path) -> pd.DataFrame:
    """Load the M5 calendar table and validate its schema."""

    file_path = Path(raw_data_dir) / "calendar.csv"
    calendar = _read_csv(file_path)
    _validate_required_columns(calendar, CALENDAR_REQUIRED_COLUMNS, file_path)
    return calendar


def load_sell_prices(raw_data_dir: str | Path) -> pd.DataFrame:
    """Load the M5 sell prices table and validate its schema."""

    file_path = Path(raw_data_dir) / "sell_prices.csv"
    prices = _read_csv(file_path)
    _validate_required_columns(prices, SELL_PRICES_REQUIRED_COLUMNS, file_path)
    return prices


def _read_csv(path: Path) -> pd.DataFrame:
    """Read a CSV file with a helpful missing-file error."""

    if not path.exists():
        raise FileNotFoundError(
            f"Expected raw data file was not found: {path}. "
            "Confirm the Kaggle M5 files are present in the configured raw data directory."
        )

    return pd.read_csv(path)


def _validate_sales_schema(sales: pd.DataFrame, file_path: Path) -> None:
    """Validate the sales table, including the required day columns."""

    _validate_required_columns(sales, SALES_REQUIRED_ID_COLUMNS, file_path)

    day_columns = [column for column in sales.columns if column.startswith("d_")]
    if not day_columns:
        raise ValueError(
            f"Sales file {file_path} does not contain any daily columns like 'd_1', 'd_2', ..."
        )


def _validate_required_columns(
    frame: pd.DataFrame,
    required_columns: list[str],
    file_path: Path,
) -> None:
    """Raise a clear error when a required column is missing."""

    missing_columns = [column for column in required_columns if column not in frame.columns]
    if missing_columns:
        missing_display = ", ".join(missing_columns)
        raise ValueError(f"File {file_path} is missing required columns: {missing_display}")
