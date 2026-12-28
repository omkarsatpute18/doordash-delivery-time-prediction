import numpy as np
import pandas as pd
import pytest

from src.explain import (
    build_error_frame,
    build_segment_report,
    summarize_segment,
    calculate_model_sensitivity,
)


@pytest.fixture
def validation_orders():

    return pd.DataFrame({

        "order_id": [1, 2, 3],

        "order_placed_at": [

            "2025-03-01 12:00:00",

            "2025-03-03 18:00:00",

            "2025-03-04 15:00:00",
        ],

        "distance_km": [2.0, 4.0, 8.0],

        "restaurant_avg_prep_minutes": [
            12.0, 15.0, 18.0
        ],

        "weather": [
            "clear", "rain", None
        ],

        "courier_vehicle": [
            "bike", "car", "scooter"
        ],

        "cuisine": [
            "pizza", "indian", "thai"
        ],

        "city_zone": [
            "downtown", "midtown", "uptown"
        ],

        "delivery_minutes": [
            20, 40, 80
        ],
    })


def test_residual_calculation(validation_orders):

    errors = build_error_frame(

        validation_orders,

        [22, 35, 30],
    )

    assert errors["residual"].tolist() == [
        -2, 5, 50
    ]

    assert errors["absolute_error"].tolist() == [
        2, 5, 50
    ]


def test_extreme_delivery_segment(validation_orders):

    errors = build_error_frame(

        validation_orders,

        [22, 35, 30],
    )

    report = summarize_segment(

        errors,

        "actual_duration_band",
    )

    late = report.loc[

        report["group"] == ">60 minutes"

    ].iloc[0]

    assert late["order_count"] == 1

    assert late["mae"] == 50


def test_missing_weather_segment(validation_orders):

    errors = build_error_frame(

        validation_orders,

        [22, 35, 30],
    )

    report = summarize_segment(
        errors,
        "weather",
    )

    assert "Unknown" in report["group"].tolist()


def test_segment_order_counts(validation_orders):

    errors = build_error_frame(

        validation_orders,

        [22, 35, 30],
    )

    report = build_segment_report(
        errors
    )

    totals = report.groupby(
        "segment"
    )["order_count"].sum()

    assert (totals == 3).all()


@pytest.mark.parametrize(

    "predictions",

    [
        [10, 20],
        [10, np.nan, 30],
    ],
)
def test_invalid_predictions(
    validation_orders,
    predictions,
):

    with pytest.raises(ValueError):

        build_error_frame(

            validation_orders,

            predictions,
        )


def test_model_sensitivity(validation_orders):

    class DistanceModel:

        def predict(self, X):

            return (
                X["distance_km"].to_numpy() * 2
            )

    X = validation_orders.drop(

        columns=[
            "order_id",
            "delivery_minutes",
        ]
    )

    result = calculate_model_sensitivity(

        DistanceModel(),

        X,
    )

    distance_results = result.loc[

        result["feature"] == "distance_km"
    ]

    np.testing.assert_allclose(

        distance_results["mean_prediction"],

        [2, 6, 10, 16, 20],
    )