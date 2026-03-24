"""Reshape the M5 sales table from wide format into a long panel layout."""

from __future__ import annotations

import pandas as pd


ID_COLUMNS = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]


def reshape_sales_to_long(sales_wide: pd.DataFrame) -> pd.DataFrame:
    """Convert the wide M5 sales table into long format with one row per day."""

    missing_columns = [column for column in ID_COLUMNS if column not in sales_wide.columns]
    if missing_columns:
        missing_display = ", ".join(missing_columns)
        raise ValueError(
            "Sales data is missing columns required for reshaping: "
            f"{missing_display}"
        )

    day_columns = [column for column in sales_wide.columns if column.startswith("d_")]
    if not day_columns:
        raise ValueError("Sales data does not contain any day columns prefixed with 'd_'.")

    sales_long = sales_wide.loc[:, ID_COLUMNS + day_columns].melt(
        id_vars=ID_COLUMNS,
        value_vars=day_columns,
        var_name="d",
        value_name="y",
    )

    sales_long["series_id"] = sales_long["store_id"] + "_" + sales_long["item_id"]

    ordered_columns = [
        "series_id",
        "item_id",
        "dept_id",
        "cat_id",
        "store_id",
        "state_id",
        "d",
        "y",
    ]
    return sales_long.loc[:, ordered_columns]
