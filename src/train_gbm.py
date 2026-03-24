"""Train and evaluate the stage-3 GBM forecasting model fold by fold."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.config import ProjectConfig, load_project_config
from src.evaluate import grouped_regression_metrics, summarize_regression_metrics
from src.model_utils import (
    average_feature_importance,
    build_xgboost_regressor,
    determine_feature_columns,
    feature_importance_frame,
    load_dataframe_with_fallback,
    prepare_fold_matrices,
    save_csv,
)


def train_and_evaluate(config: ProjectConfig) -> tuple[Path, Path, Path, Path]:
    """Train the configured GBM model fold by fold and save all outputs."""

    training_config = config.training

    modeling_dataset, _ = load_dataframe_with_fallback(
        training_config.modeling_dataset_path,
        parse_dates=[training_config.date_column_name],
    )
    split_metadata, _ = load_dataframe_with_fallback(
        training_config.split_metadata_path,
        parse_dates=[
            "train_start_date",
            "train_end_date",
            "validation_start_date",
            "validation_end_date",
        ],
    )

    feature_columns = determine_feature_columns(modeling_dataset, training_config)

    fold_prediction_frames: list[pd.DataFrame] = []
    fold_metric_frames: list[pd.DataFrame] = []
    feature_importance_frames: list[pd.DataFrame] = []
    fold_summaries: list[dict[str, object]] = []

    for split_row in split_metadata.sort_values("fold_id").itertuples(index=False):
        fold_id = int(split_row.fold_id)
        train_frame = modeling_dataset[
            (modeling_dataset[training_config.date_column_name] >= split_row.train_start_date)
            & (modeling_dataset[training_config.date_column_name] <= split_row.train_end_date)
        ].copy()
        validation_frame = modeling_dataset[
            (modeling_dataset[training_config.date_column_name] >= split_row.validation_start_date)
            & (modeling_dataset[training_config.date_column_name] <= split_row.validation_end_date)
        ].copy()

        if train_frame.empty or validation_frame.empty:
            raise ValueError(
                f"Fold {fold_id} produced an empty training or validation subset."
            )

        x_train, x_validation = prepare_fold_matrices(
            train_frame=train_frame,
            validation_frame=validation_frame,
            feature_columns=feature_columns,
            categorical_columns=training_config.categorical_column_list,
        )
        y_train = train_frame[training_config.target_column_name]

        model = build_xgboost_regressor(training_config)
        model.fit(x_train, y_train)

        predictions = validation_frame[
            [
                training_config.date_column_name,
                training_config.series_id_column_name,
                training_config.target_column_name,
            ]
        ].copy()
        predictions["fold_id"] = fold_id
        predictions["y_pred"] = model.predict(x_validation)

        if "seasonal_naive_pred" in validation_frame.columns:
            predictions["seasonal_naive_pred"] = validation_frame["seasonal_naive_pred"].values

        fold_prediction_frames.append(
            predictions[
                [
                    "fold_id",
                    training_config.date_column_name,
                    training_config.series_id_column_name,
                    training_config.target_column_name,
                    "y_pred",
                ]
                + (["seasonal_naive_pred"] if "seasonal_naive_pred" in predictions.columns else [])
            ]
        )

        fold_metric_frames.append(
            evaluate_fold_predictions(
                validation_frame=validation_frame,
                predictions=predictions,
                fold_id=fold_id,
                config=config,
            )
        )

        feature_importance_frames.append(
            feature_importance_frame(
                model=model,
                feature_columns=feature_columns,
                fold_id=fold_id,
                importance_type="gain",
            )
        )

        fold_summaries.append(
            {
                "fold_id": fold_id,
                "train_rows": int(len(train_frame)),
                "validation_rows": int(len(validation_frame)),
            }
        )

    all_predictions = pd.concat(fold_prediction_frames, ignore_index=True)
    fold_metrics = pd.concat(fold_metric_frames, ignore_index=True)
    fold_feature_importance = pd.concat(feature_importance_frames, ignore_index=True)
    average_importance = average_feature_importance(fold_feature_importance)
    feature_importance = pd.concat(
        [fold_feature_importance, average_importance],
        ignore_index=True,
    )

    aggregate_metrics = build_aggregate_metrics(
        predictions=all_predictions,
        fold_metrics=fold_metrics,
        target_col=training_config.target_column_name,
    )

    predictions_path = save_csv(all_predictions, training_config.fold_predictions_output_path)
    fold_metrics_path = save_csv(fold_metrics, training_config.fold_metrics_output_path)
    aggregate_metrics_path = save_csv(
        aggregate_metrics,
        training_config.aggregate_metrics_output_path,
    )
    feature_importance_path = save_csv(
        feature_importance,
        training_config.feature_importance_output_path,
    )

    print_summary(
        fold_summaries=fold_summaries,
        fold_metrics=fold_metrics,
        aggregate_metrics=aggregate_metrics,
        feature_importance=feature_importance,
        model_name=training_config.model_type,
    )

    return (
        predictions_path,
        fold_metrics_path,
        aggregate_metrics_path,
        feature_importance_path,
    )


def evaluate_fold_predictions(
    validation_frame: pd.DataFrame,
    predictions: pd.DataFrame,
    fold_id: int,
    config: ProjectConfig,
) -> pd.DataFrame:
    """Compute overall and grouped metrics for model and baseline predictions."""

    training_config = config.training
    target_col = training_config.target_column_name

    evaluation_frame = validation_frame.copy()
    evaluation_frame = evaluation_frame.merge(
        predictions[
            [
                "fold_id",
                training_config.date_column_name,
                training_config.series_id_column_name,
                "y_pred",
            ]
            + (["seasonal_naive_pred"] if "seasonal_naive_pred" in predictions.columns else [])
        ],
        how="left",
        on=[
            training_config.date_column_name,
            training_config.series_id_column_name,
        ],
        validate="one_to_one",
    )

    prediction_columns = ["y_pred"]
    if "seasonal_naive_pred" in evaluation_frame.columns:
        prediction_columns.append("seasonal_naive_pred")

    metric_rows: list[dict[str, object]] = []
    group_columns = [column for column in ["is_weekend", "event_flag"] if column in evaluation_frame.columns]

    for prediction_col in prediction_columns:
        model_label = "xgboost" if prediction_col == "y_pred" else "seasonal_naive"
        overall_metrics = summarize_regression_metrics(
            evaluation_frame,
            actual_col=target_col,
            prediction_col=prediction_col,
        )
        metric_rows.append(
            {
                "fold_id": fold_id,
                "model_name": model_label,
                "metric_scope": "overall",
                "group_column": "overall",
                "group_value": "all",
                "n_rows": int(evaluation_frame[prediction_col].notna().sum()),
                **overall_metrics,
            }
        )

        for group_column in group_columns:
            grouped_metrics = grouped_regression_metrics(
                evaluation_frame.dropna(subset=[prediction_col]),
                actual_col=target_col,
                prediction_col=prediction_col,
                group_col=group_column,
            )
            grouped_metrics["fold_id"] = fold_id
            grouped_metrics["model_name"] = model_label
            grouped_metrics["metric_scope"] = "grouped"
            metric_rows.extend(grouped_metrics.to_dict(orient="records"))

    return pd.DataFrame(metric_rows)


def build_aggregate_metrics(
    predictions: pd.DataFrame,
    fold_metrics: pd.DataFrame,
    target_col: str,
) -> pd.DataFrame:
    """Aggregate pooled, mean, and standard deviation metrics across folds."""

    rows: list[dict[str, object]] = []

    pooled_model_metrics = summarize_regression_metrics(
        predictions,
        actual_col=target_col,
        prediction_col="y_pred",
    )
    rows.append(
        {
            "model_name": "xgboost",
            "aggregation_type": "pooled_all_rows",
            "n_rows": int(predictions["y_pred"].notna().sum()),
            **pooled_model_metrics,
        }
    )

    if "seasonal_naive_pred" in predictions.columns:
        pooled_baseline_metrics = summarize_regression_metrics(
            predictions,
            actual_col=target_col,
            prediction_col="seasonal_naive_pred",
        )
        rows.append(
            {
                "model_name": "seasonal_naive",
                "aggregation_type": "pooled_all_rows",
                "n_rows": int(predictions["seasonal_naive_pred"].notna().sum()),
                **pooled_baseline_metrics,
            }
        )

    overall_fold_metrics = fold_metrics[
        (fold_metrics["metric_scope"] == "overall")
        & (fold_metrics["group_column"] == "overall")
    ]
    if not overall_fold_metrics.empty:
        metric_summary = (
            overall_fold_metrics.groupby("model_name")[["mae", "rmse", "wape"]]
            .agg(["mean", "std"])
        )
        fold_counts = overall_fold_metrics.groupby("model_name")["fold_id"].nunique().to_dict()
        row_counts = overall_fold_metrics.groupby("model_name")["n_rows"].sum().to_dict()

        for model_name, stats in metric_summary.iterrows():
            rows.append(
                {
                    "model_name": model_name,
                    "aggregation_type": "mean_across_folds",
                    "n_rows": int(row_counts[model_name]),
                    "n_folds": int(fold_counts[model_name]),
                    "mae": float(stats[("mae", "mean")]),
                    "rmse": float(stats[("rmse", "mean")]),
                    "wape": float(stats[("wape", "mean")]),
                }
            )
            rows.append(
                {
                    "model_name": model_name,
                    "aggregation_type": "std_across_folds",
                    "n_rows": int(row_counts[model_name]),
                    "n_folds": int(fold_counts[model_name]),
                    "mae": float(0.0 if pd.isna(stats[("mae", "std")]) else stats[("mae", "std")]),
                    "rmse": float(0.0 if pd.isna(stats[("rmse", "std")]) else stats[("rmse", "std")]),
                    "wape": float(0.0 if pd.isna(stats[("wape", "std")]) else stats[("wape", "std")]),
                }
            )

    return pd.DataFrame(rows)


def print_summary(
    fold_summaries: list[dict[str, object]],
    fold_metrics: pd.DataFrame,
    aggregate_metrics: pd.DataFrame,
    feature_importance: pd.DataFrame,
    model_name: str,
) -> None:
    """Print a concise training summary."""

    print()
    print("Stage 3 training complete")
    print(f"Number of folds: {len(fold_summaries)}")
    for summary in fold_summaries:
        print(
            f"  Fold {summary['fold_id']}: "
            f"train rows={summary['train_rows']:,}, "
            f"validation rows={summary['validation_rows']:,}"
        )

    print("Fold metrics:")
    overall_metrics = fold_metrics[
        (fold_metrics["metric_scope"] == "overall")
        & (fold_metrics["group_column"] == "overall")
    ].sort_values(["fold_id", "model_name"])
    for row in overall_metrics.itertuples(index=False):
        print(
            f"  Fold {row.fold_id} {row.model_name}: "
            f"MAE={row.mae:.4f}, RMSE={row.rmse:.4f}, WAPE={row.wape:.4f}"
        )

    print("Aggregate metrics:")
    for row in aggregate_metrics.itertuples(index=False):
        print(
            f"  {row.model_name} {row.aggregation_type}: "
            f"MAE={row.mae:.4f}, RMSE={row.rmse:.4f}, WAPE={row.wape:.4f}"
        )

    print("Top feature importances:")
    top_features = feature_importance[
        (feature_importance["importance_scope"] == "mean_across_folds")
        & (feature_importance["importance_type"] == "gain")
    ].head(10)
    for row in top_features.itertuples(index=False):
        print(f"  {model_name} {row.feature_name}: {row.importance:.6f}")


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the stage-3 training script."""

    parser = argparse.ArgumentParser(
        description="Train the stage-3 GBM forecasting model fold by fold."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/base.yaml",
        help="Path to the YAML config file.",
    )
    return parser.parse_args()


def main() -> None:
    """Command-line entry point for stage 3."""

    args = parse_args()
    config = load_project_config(args.config)
    train_and_evaluate(config)


if __name__ == "__main__":
    main()
