"""Build the stage-1 joined panel dataset for the M5 forecasting project."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import ProjectConfig, load_project_config
from src.load_raw_data import load_calendar, load_sales_train_validation, load_sell_prices
from src.reshape_sales import reshape_sales_to_long
from src.utils import ensure_directory, log


def build_panel(config: ProjectConfig) -> Path:
    """Execute the stage-1 data preparation pipeline and return the saved path."""

    log(f"Loading raw data from {config.raw_data_dir}")
    sales_wide = load_sales_train_validation(config.raw_data_dir)
    calendar = load_calendar(config.raw_data_dir)
    sell_prices = load_sell_prices(config.raw_data_dir)

    log("Reshaping sales table to long format")
    sales_long = reshape_sales_to_long(sales_wide)

    log("Joining sales with calendar")
    panel = sales_long.merge(calendar, how="left", on="d", validate="many_to_one")

    log("Joining sell prices")
    panel = panel.merge(
        sell_prices,
        how="left",
        on=["item_id", "store_id", "wm_yr_wk"],
        validate="many_to_one",
    )

    panel["date"] = pd.to_datetime(panel["date"], errors="raise")

    panel = apply_subset_filters(panel, config)
    panel = panel.sort_values(["series_id", "date"]).reset_index(drop=True)

    saved_path = save_panel(panel, config)
    print_summary(panel, saved_path)
    return saved_path


def apply_subset_filters(panel: pd.DataFrame, config: ProjectConfig) -> pd.DataFrame:
    """Apply deterministic Stage-1 subset filters."""

    subset = config.subset
    filtered = panel

    if subset.selected_states is not None:
        filtered = filtered[filtered["state_id"].isin(subset.selected_states)]

    if subset.selected_stores is not None:
        filtered = filtered[filtered["store_id"].isin(subset.selected_stores)]

    if subset.selected_departments is not None:
        filtered = filtered[filtered["dept_id"].isin(subset.selected_departments)]

    if subset.top_n_series_by_total_demand is not None:
        series_rank = (
            filtered.groupby("series_id", as_index=False)["y"]
            .sum()
            .rename(columns={"y": "total_demand"})
            .sort_values(["total_demand", "series_id"], ascending=[False, True])
        )
        allowed_series = (
            series_rank["series_id"]
            .head(subset.top_n_series_by_total_demand)
            .tolist()
        )
        filtered = filtered[filtered["series_id"].isin(allowed_series)]

    return filtered.copy()


def save_panel(panel: pd.DataFrame, config: ProjectConfig) -> Path:
    """Save the processed panel to parquet when available, otherwise csv."""

    ensure_directory(config.processed_data_dir)
    output_path = config.output_panel_path
    ensure_directory(output_path.parent)

    try:
        panel.to_parquet(output_path, index=False)
        return output_path
    except (ImportError, ModuleNotFoundError, ValueError) as exc:
        fallback_path = output_path.with_suffix(".csv")
        log(
            "Parquet support is unavailable in the current environment; "
            f"falling back to CSV at {fallback_path}. Reason: {exc}"
        )
        panel.to_csv(fallback_path, index=False)
        return fallback_path


def print_summary(panel: pd.DataFrame, saved_path: Path) -> None:
    """Print a concise pipeline summary for the built dataset."""

    min_date = panel["date"].min()
    max_date = panel["date"].max()
    missing_counts = panel.isna().sum()

    print()
    print("Build complete")
    print(f"Output path: {saved_path}")
    print(f"Total rows: {len(panel):,}")
    print(f"Unique series_id: {panel['series_id'].nunique():,}")
    print(f"Date range: {min_date} to {max_date}")
    print("Missing values by column:")
    for column, count in missing_counts.items():
        print(f"  {column}: {int(count):,}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the panel build script."""

    parser = argparse.ArgumentParser(description="Build the stage-1 M5 panel dataset.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to the YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    """Command-line entry point for building the stage-1 panel dataset."""

    args = parse_args()
    config = load_project_config(args.config)
    build_panel(config)


if __name__ == "__main__":
    main()
