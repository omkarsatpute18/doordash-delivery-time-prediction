import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    engineer_features,
    build_feature_pipeline,
    ENGINEERED_FEATURES,
)


@pytest.fixture
def sample_orders():

    return pd.DataFrame({
        "order_id": [700001, 700002, 700003],

        "order_placed_at": [
            "2025-03-01 12:30:00",
            "2025-03-03 19:15:00",
            "2025-03-04 15:00:00",
        ],

        "restaurant_id": [1, 2, 3],
        "restaurant_avg_prep_minutes": [12.0, 15.0, 18.0],
        "distance_km": [2.0, 4.0, 6.0],
        "items_count": [2, 4, 3],
        "order_subtotal": [20.0, 40.0, 45.0],
        "courier_trips_completed": [100.0, np.nan, 0.0],
        "cuisine": ["pizza", "indian", "thai"],
        "city_zone": ["downtown", "midtown", "uptown"],
        "courier_vehicle": ["bike", "car", "scooter"],
        "weather": ["rain", "heavy_rain", None],
        "delivery_minutes": [25, 35, 45],
    })


def test_expected_feature_columns(sample_orders):

    result = engineer_features(sample_orders)

    assert list(result.columns) == ENGINEERED_FEATURES
    assert result.shape == (3, 21)

    assert "delivery_minutes" not in result.columns
    assert "order_id" not in result.columns
    assert "order_placed_at" not in result.columns


def test_temporal_features(sample_orders):

    result = engineer_features(sample_orders)

    assert result["hour"].tolist() == [12, 19, 15]

    assert result["day_of_week"].tolist() == [
        5, 0, 1
    ]

    assert result["month"].tolist() == [3, 3, 3]

    assert result["is_weekend"].tolist() == [
        1, 0, 0
    ]


def test_rush_hour_indicators(sample_orders):

    result = engineer_features(sample_orders)

    assert result["is_lunch_rush"].tolist() == [
        1, 0, 0
    ]

    assert result["is_dinner_rush"].tolist() == [
        0, 1, 0
    ]


def test_subtotal_per_item(sample_orders):

    result = engineer_features(sample_orders)

    np.testing.assert_allclose(
        result["subtotal_per_item"],
        [10.0, 10.0, 15.0],
    )


def test_courier_experience_transform(sample_orders):

    result = engineer_features(sample_orders)

    assert np.isclose(
        result.loc[0, "courier_experience_log"],
        np.log1p(100),
    )

    assert pd.isna(
        result.loc[1, "courier_experience_log"]
    )

    assert result.loc[
        2, "courier_experience_log"
    ] == 0


def test_vehicle_distance_interactions(sample_orders):

    result = engineer_features(sample_orders)

    assert result["distance_bike"].tolist() == [
        2.0, 0.0, 0.0
    ]

    assert result["distance_car"].tolist() == [
        0.0, 4.0, 0.0
    ]

    assert result["distance_scooter"].tolist() == [
        0.0, 0.0, 6.0
    ]


def test_weather_distance_interaction(sample_orders):

    result = engineer_features(sample_orders)

    assert result["distance_rain"].tolist() == [
        2.0, 4.0, 0.0
    ]


def test_original_dataset_not_modified(sample_orders):

    original = sample_orders.copy(deep=True)

    engineer_features(sample_orders)

    pd.testing.assert_frame_equal(
        sample_orders,
        original,
    )


def test_zero_items_rejected(sample_orders):

    sample_orders.loc[0, "items_count"] = 0

    with pytest.raises(ValueError):

        engineer_features(sample_orders)


def test_integrated_feature_pipeline(sample_orders):

    pipeline = build_feature_pipeline()

    training = pipeline.fit_transform(
        sample_orders
    )

    unseen = sample_orders.iloc[[0]].copy()

    unseen["restaurant_id"] = 999
    unseen["cuisine"] = "new_cuisine"

    transformed = pipeline.transform(
        unseen
    )

    assert np.isfinite(training).all()
    assert np.isfinite(transformed).all()

    assert (
        training.shape[1]
        == transformed.shape[1]
    )