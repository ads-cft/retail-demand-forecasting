"""Build the stage-2 modeling dataset, backtest metadata, and baseline metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.backtest import generate_backtest_windows, windows_to_frame
from src.baselines import add_seasonal_naive_predictions, evaluate_seasonal_naive_by_fold
from src.config import ProjectConfig, load_project_config
from src.feature_engineering import build_features, required_history_feature_columns
from src.utils import ensure_directory, log


def build_modeling_artifacts(config: ProjectConfig) -> tuple[Path, Path, Path]:
    """Build and save the stage-2 modeling artifacts."""

    panel = load_stage1_panel(config.output_panel_path)
    panel = prepare_event_flag(panel)

    log("Building leakage-safe features")
    features = build_features(panel, config.modeling)

    required_feature_columns = required_history_feature_columns(config.modeling)
    modeling_dataset = features.dropna(subset=required_feature_columns).copy()

    if modeling_dataset.empty:
        raise ValueError(
            "No usable modeling rows remain after dropping rows with insufficient lag and "
            "rolling history. Try lowering minimum history requirements or reviewing the "
            "stage-1 panel dataset."
        )

    modeling_dataset = modeling_dataset.sort_values(
        [config.modeling.series_id_column_name, config.modeling.date_column_name]
    ).reset_index(drop=True)

    windows = generate_backtest_windows(
        dates=modeling_dataset[config.modeling.date_column_name],
        forecast_horizon=config.modeling.forecast_horizon,
        number_of_folds=config.modeling.number_of_backtest_folds,
        step_size=config.modeling.step_size_between_folds,
        minimum_history_required=config.modeling.minimum_history_required,
        window_type="expanding",
    )

    if not windows:
        raise ValueError(
            "No backtest windows could be created from the modeling dataset. "
            "Check the forecast horizon, fold count, step size, and minimum history settings."
        )

    split_metadata = windows_to_frame(windows)
    modeling_dataset = add_seasonal_naive_predictions(modeling_dataset)
    baseline_metrics = evaluate_seasonal_naive_by_fold(
        modeling_dataset,
        windows=windows,
        date_col=config.modeling.date_column_name,
        target_col=config.modeling.target_column_name,
        series_id_col=config.modeling.series_id_column_name,
    )

    feature_dataset_path = save_dataframe(
        modeling_dataset,
        config.modeling.feature_dataset_output_path,
    )
    split_metadata_path = save_dataframe(
        split_metadata,
        config.modeling.split_metadata_output_path,
    )
    baseline_metrics_path = save_dataframe(
        baseline_metrics,
        config.modeling.baseline_metrics_output_path,
    )

    print_summary(
        modeling_dataset,
        windows,
        feature_dataset_path,
        split_metadata_path,
        baseline_metrics_path,
        date_col=config.modeling.date_column_name,
        series_id_col=config.modeling.series_id_column_name,
    )
    return feature_dataset_path, split_metadata_path, baseline_metrics_path


def load_stage1_panel(panel_path: Path) -> pd.DataFrame:
    """Load the processed stage-1 panel dataset from parquet or csv."""

    if panel_path.exists():
        return _read_dataframe(panel_path)

    fallback_csv_path = panel_path.with_suffix(".csv")
    if fallback_csv_path.exists():
        return _read_dataframe(fallback_csv_path)

    raise FileNotFoundError(
        "Processed stage-1 panel dataset was not found. "
        f"Expected either {panel_path} or {fallback_csv_path}. "
        "Run the stage-1 pipeline first."
    )


def prepare_event_flag(panel: pd.DataFrame) -> pd.DataFrame:
    """Create a simple event indicator when calendar event columns are present."""

    event_columns = [column for column in ["event_name_1", "event_name_2"] if column in panel.columns]
    if not event_columns:
        return panel

    prepared = panel.copy()
    prepared["event_flag"] = prepared[event_columns].notna().any(axis=1).astype("int64")
    return prepared


def save_dataframe(frame: pd.DataFrame, output_path: Path) -> Path:
    """Save a dataframe to parquet when requested, otherwise to csv."""

    ensure_directory(output_path.parent)

    if output_path.suffix.lower() == ".csv":
        frame.to_csv(output_path, index=False)
        return output_path

    try:
        frame.to_parquet(output_path, index=False)
        return output_path
    except (ImportError, ModuleNotFoundError, ValueError) as exc:
        fallback_path = output_path.with_suffix(".csv")
        log(
            "Parquet support is unavailable in the current environment; "
            f"falling back to CSV at {fallback_path}. Reason: {exc}"
        )
        frame.to_csv(fallback_path, index=False)
        return fallback_path


def _read_dataframe(path: Path) -> pd.DataFrame:
    """Read a dataframe from parquet or csv based on file suffix."""

    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    return pd.read_parquet(path)


def print_summary(
    modeling_dataset: pd.DataFrame,
    windows: list,
    feature_dataset_path: Path,
    split_metadata_path: Path,
    baseline_metrics_path: Path,
    date_col: str,
    series_id_col: str,
) -> None:
    """Print a concise summary of the stage-2 build outputs."""

    date_min = modeling_dataset[date_col].min()
    date_max = modeling_dataset[date_col].max()

    print()
    print("Stage 2 build complete")
    print(f"Modeling dataset path: {feature_dataset_path}")
    print(f"Split metadata path: {split_metadata_path}")
    print(f"Baseline metrics path: {baseline_metrics_path}")
    print(f"Usable rows: {len(modeling_dataset):,}")
    print(f"Unique series: {modeling_dataset[series_id_col].nunique():,}")
    print(f"Modeling date range: {date_min} to {date_max}")
    print(f"Number of folds: {len(windows)}")
    for window in windows:
        print(
            "  "
            f"Fold {window.fold_id}: "
            f"train {window.train_start_date.date()} to {window.train_end_date.date()}, "
            f"validation {window.validation_start_date.date()} to {window.validation_end_date.date()}"
        )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the stage-2 build script."""

    parser = argparse.ArgumentParser(
        description="Build the stage-2 modeling dataset and backtest artifacts."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to the YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    """Command-line entry point for stage 2."""

    args = parse_args()
    config = load_project_config(args.config)
    build_modeling_artifacts(config)


if __name__ == "__main__":
    main()
