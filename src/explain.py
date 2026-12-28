import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from src.evaluate import (
    calculate_metrics,
    calculate_improvement,
)


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "raw"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"
FIGURE_DIR = REPORT_DIR / "figures"
LOCAL_DIR = REPORT_DIR / "local"

TARGET = "delivery_minutes"

RANDOM_STATE = 42


SEGMENT_COLUMNS = [
    "distance_band",
    "weather",
    "courier_vehicle",
    "cuisine",
    "city_zone",
    "day_type",
    "hour",
    "actual_duration_band",
]


def build_error_frame(data, predictions):
    """
    Construct a validation error analysis dataset.
    """

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    if (
        predictions.ndim != 1
        or len(predictions) != len(data)
        or not np.isfinite(predictions).all()
    ):

        raise ValueError(
            "Invalid validation predictions."
        )

    frame = data.copy()

    frame["actual_minutes"] = (
        frame[TARGET].astype(float)
    )

    frame["predicted_minutes"] = predictions

    # Positive residual = underestimation
    # Negative residual = overestimation
    frame["residual"] = (
        frame["actual_minutes"]
        - frame["predicted_minutes"]
    )

    frame["absolute_error"] = (
        frame["residual"].abs()
    )

    timestamps = pd.to_datetime(
        frame["order_placed_at"],
        errors="raise",
    )

    frame["hour"] = timestamps.dt.hour

    frame["day_type"] = np.where(
        timestamps.dt.day_of_week >= 5,
        "Weekend",
        "Weekday",
    )

    frame["weather"] = (
        frame["weather"].fillna("Unknown")
    )

    frame["distance_band"] = pd.cut(

        frame["distance_km"],

        bins=[0, 2, 4, 6, 8, np.inf],

        labels=[
            "0-2 km",
            "2-4 km",
            "4-6 km",
            "6-8 km",
            "8+ km",
        ],

        include_lowest=True,
    )

    frame["actual_duration_band"] = pd.cut(

        frame["actual_minutes"],

        bins=[0, 30, 45, 60, np.inf],

        labels=[
            "<=30 minutes",
            "31-45 minutes",
            "46-60 minutes",
            ">60 minutes",
        ],

        include_lowest=True,
    )

    return frame


def summarize_segment(errors, column):
    """
    Calculate model performance within a feature segment.
    """

    summary = (

        errors.groupby(
            column,
            observed=True,
            dropna=False,
        )

        .agg(

            order_count=(
                "absolute_error", "size"
            ),

            actual_mean=(
                "actual_minutes", "mean"
            ),

            predicted_mean=(
                "predicted_minutes", "mean"
            ),

            mae=(
                "absolute_error", "mean"
            ),

            mean_residual=(
                "residual", "mean"
            ),
        )

        .reset_index()

        .rename(
            columns={column: "group"}
        )
    )

    summary.insert(
        0,
        "segment",
        column,
    )

    summary["group"] = (
        summary["group"].astype(str)
    )

    return summary


def build_segment_report(errors):

    return pd.concat(

        [
            summarize_segment(errors, column)
            for column in SEGMENT_COLUMNS
        ],

        ignore_index=True,
    )


def calculate_feature_importance(model, X, y):
    """
    Assess raw input importance by measuring the increase
    in validation MAE after randomly shuffling a feature.
    """

    result = permutation_importance(

        model,
        X,
        y,

        scoring="neg_mean_absolute_error",

        n_repeats=10,

        random_state=RANDOM_STATE,

        n_jobs=1,
    )

    importance = pd.DataFrame({

        "feature": X.columns,

        "importance_mean": (
            result.importances_mean
        ),

        "importance_std": (
            result.importances_std
        ),
    })

    return importance.sort_values(

        "importance_mean",

        ascending=False,

    ).reset_index(drop=True)


def calculate_model_sensitivity(model, X):
    """
    Measure average model predictions when a single
    original feature is varied.

    These are predictive sensitivities, not causal effects.
    """

    scenarios = {

        "distance_km": [
            1, 3, 5, 8, 10
        ],

        "restaurant_avg_prep_minutes": [
            8, 12, 16, 20
        ],

        "weather": [
            "clear",
            "cloudy",
            "rain",
            "heavy_rain",
        ],

        "courier_vehicle": [
            "bike",
            "scooter",
            "car",
        ],
    }

    results = []

    for feature, values in scenarios.items():

        for value in values:

            modified = X.copy()

            modified[feature] = value

            predictions = model.predict(
                modified
            )

            results.append({

                "feature": feature,

                "scenario_value": str(value),

                "mean_prediction": float(
                    predictions.mean()
                ),
            })

    return pd.DataFrame(results)


def save_plot(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / filename,
        dpi=150,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_feature_importance(importance):

    top = importance.head(10).sort_values(
        "importance_mean"
    )

    fig, ax = plt.subplots(
        figsize=(11, 6)
    )

    ax.barh(

        top["feature"],

        top["importance_mean"],

        xerr=top["importance_std"],

        color="steelblue",
    )

    ax.set_title(
        "Permutation Feature Importance"
    )

    ax.set_xlabel(
        "Increase in MAE after permutation (minutes)"
    )

    save_plot(
        fig,
        "feature_importance.png"
    )


def plot_actual_vs_predicted(errors):

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    ax.scatter(

        errors["actual_minutes"],

        errors["predicted_minutes"],

        alpha=0.35,

        s=20,

        color="steelblue",
    )

    minimum = min(
        errors["actual_minutes"].min(),
        errors["predicted_minutes"].min(),
    )

    maximum = max(
        errors["actual_minutes"].max(),
        errors["predicted_minutes"].max(),
    )

    ax.plot(

        [minimum, maximum],

        [minimum, maximum],

        linestyle="--",

        color="red",

        label="Perfect predictions",
    )

    ax.set_xlabel(
        "Actual delivery time (minutes)"
    )

    ax.set_ylabel(
        "Predicted delivery time (minutes)"
    )

    ax.set_title(
        "Actual vs Predicted Delivery Time"
    )

    ax.legend()

    save_plot(
        fig,
        "actual_vs_predicted.png"
    )


def plot_residual_distribution(errors):

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.hist(

        errors["residual"],

        bins=40,

        color="steelblue",

        edgecolor="white",
    )

    ax.axvline(
        0,
        color="red",
        linestyle="--",
    )

    ax.set_title(
        "Validation Residual Distribution"
    )

    ax.set_xlabel(
        "Actual - Predicted (minutes)"
    )

    ax.set_ylabel(
        "Number of orders"
    )

    save_plot(
        fig,
        "residual_distribution.png"
    )


def plot_segment_errors(
    report,
    segment,
    title,
    filename,
):

    selected = report.loc[
        report["segment"] == segment
    ]

    labels = [

        f"{group}\\n(n={count})"

        for group, count in zip(

            selected["group"],

            selected["order_count"],
        )
    ]

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.bar(
        labels,
        selected["mae"],
        color="steelblue",
    )

    ax.set_title(title)

    ax.set_ylabel(
        "Mean Absolute Error (minutes)"
    )

    ax.tick_params(
        axis="x",
        labelrotation=15,
    )

    save_plot(fig, filename)


def plot_model_sensitivity(sensitivity):

    fig, axes = plt.subplots(
        2, 2,
        figsize=(14, 10),
    )

    for ax, feature in zip(

        axes.flatten(),

        sensitivity["feature"].unique(),
    ):

        selected = sensitivity.loc[
            sensitivity["feature"] == feature
        ]

        if feature in [
            "distance_km",
            "restaurant_avg_prep_minutes",
        ]:

            ax.plot(

                selected["scenario_value"].astype(float),

                selected["mean_prediction"],

                marker="o",

                color="steelblue",
            )

        else:

            ax.bar(

                selected["scenario_value"],

                selected["mean_prediction"],

                color="steelblue",
            )

        ax.set_title(feature)

        ax.set_ylabel(
            "Mean predicted delivery time"
        )

    save_plot(
        fig,
        "model_sensitivity.png"
    )


def main():

    print("=" * 65)
    print("DOORDASH - MODEL EXPLAINABILITY")
    print("=" * 65)

    FIGURE_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    LOCAL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # -----------------------------------------
    # 1. Load the selected development model
    # -----------------------------------------

    model = joblib.load(

        MODEL_DIR
        / "selected_development_model.joblib"
    )

    data = pd.read_csv(

        DATA_DIR
        / "deliveries_train.csv"
    )

    development, validation = train_test_split(

        data,

        test_size=0.2,

        random_state=RANDOM_STATE,
    )

    X_val = validation.drop(
        columns=[TARGET, "order_id"]
    )

    y_val = validation[TARGET]

    predictions = model.predict(
        X_val
    )

    metrics = calculate_metrics(
        y_val,
        predictions,
    )

    # Confirm we are analyzing the correct model
    with open(

        REPORT_DIR / "optimization_summary.json",

        encoding="utf-8",

    ) as file:

        optimization = json.load(file)

    expected_mae = optimization[
        "development_validation"
    ]["metrics"]["mae"]

    if not np.isclose(

        metrics["mae"],

        expected_mae,

        rtol=1e-8,

        atol=1e-6,
    ):

        raise ValueError(
            "Validation MAE does not match "
            "the selected model report."
        )

    print("[PASS] Phase 7 validation MAE reproduced")

    print(
        f"Validation MAE: {metrics['mae']:.4f}"
    )

    # -----------------------------------------
    # 2. Feature importance
    # -----------------------------------------

    print("\nCalculating permutation importance...")

    importance = calculate_feature_importance(
        model,
        X_val,
        y_val,
    )

    importance.to_csv(

        REPORT_DIR / "feature_importance.csv",

        index=False,
    )

    print("\nFEATURE IMPORTANCE")

    print(
        importance.round(4).to_string(
            index=False
        )
    )

    # -----------------------------------------
    # 3. Error analysis
    # -----------------------------------------

    errors = build_error_frame(
        validation,
        predictions,
    )

    segment_report = build_segment_report(
        errors
    )

    segment_report.to_csv(

        REPORT_DIR / "error_by_segment.csv",

        index=False,
    )

    errors.to_csv(

        LOCAL_DIR / "validation_errors.csv",

        index=False,
    )

    # Largest individual prediction errors
    largest_errors = errors.nlargest(
        20,
        "absolute_error",
    )

    largest_errors.to_csv(

        LOCAL_DIR / "largest_errors.csv",

        index=False,
    )

    print("\nERRORS BY ACTUAL DELIVERY DURATION")

    print(

        segment_report.loc[

            segment_report["segment"]
            == "actual_duration_band"

        ].round(4).to_string(index=False)
    )

    print("\nTOP 10 LARGEST PREDICTION ERRORS")

    print(

        largest_errors.head(10)[[

            "order_id",

            "actual_minutes",

            "predicted_minutes",

            "absolute_error",

            "weather",

            "distance_km",

        ]].round(3).to_string(index=False)
    )

    # -----------------------------------------
    # 4. Model sensitivity
    # -----------------------------------------

    sensitivity = calculate_model_sensitivity(
        model,
        X_val,
    )

    sensitivity.to_csv(

        REPORT_DIR / "model_sensitivity.csv",

        index=False,
    )

    print("\nMODEL SENSITIVITY")

    print(
        sensitivity.round(3).to_string(
            index=False
        )
    )

    # -----------------------------------------
    # 5. Generate visualizations
    # -----------------------------------------

    plot_feature_importance(
        importance
    )

    plot_actual_vs_predicted(
        errors
    )

    plot_residual_distribution(
        errors
    )

    plot_segment_errors(

        segment_report,

        "distance_band",

        "Model Error by Delivery Distance",

        "error_by_distance.png",
    )

    plot_segment_errors(

        segment_report,

        "weather",

        "Model Error by Weather Condition",

        "error_by_weather.png",
    )

    plot_segment_errors(

        segment_report,

        "actual_duration_band",

        "Model Error by Actual Delivery Duration",

        "error_by_duration.png",
    )

    plot_model_sensitivity(
        sensitivity
    )

    # -----------------------------------------
    # 6. Save aggregate explainability summary
    # -----------------------------------------

    baseline = calculate_metrics(

        y_val,

        np.full(
            len(y_val),
            development[TARGET].mean(),
        ),
    )

    late_orders = errors.loc[
        errors["actual_minutes"] > 60
    ]

    summary = {

        "validation_metrics": metrics,

        "baseline_mae": baseline["mae"],

        "improvement_pct": calculate_improvement(

            baseline["mae"],

            metrics["mae"],
        ),

        "mean_residual": float(
            errors["residual"].mean()
        ),

        "median_absolute_error": float(
            errors["absolute_error"].median()
        ),

        "p90_absolute_error": float(
            errors["absolute_error"].quantile(0.90)
        ),

        "p95_absolute_error": float(
            errors["absolute_error"].quantile(0.95)
        ),

        "within_5_minutes_pct": float(

            (
                errors["absolute_error"] <= 5
            ).mean() * 100
        ),

        "maximum_absolute_error": float(
            errors["absolute_error"].max()
        ),

        "late_orders_over_60_minutes": {

            "count": len(late_orders),

            "mae": (
                float(
                    late_orders["absolute_error"].mean()
                )
                if not late_orders.empty
                else None
            ),
        },

        "top_5_features": (
            importance.head(5).to_dict(
                orient="records"
            )
        ),
    }

    with open(

        REPORT_DIR
        / "explainability_summary.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    print("\n" + "=" * 65)

    print("MODEL EXPLAINABILITY COMPLETED")

    print("=" * 65)


if __name__ == "__main__":

    main()