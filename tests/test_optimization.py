import numpy as np
import pandas as pd
import pytest

from sklearn.dummy import DummyRegressor

from src.optimize import (
    FEATURE_CONFIGS,
    COURIER_DEPENDENT_FEATURES,
    build_candidate_pipeline,
    chronological_split,
)


@pytest.fixture
def orders():

    return pd.DataFrame({

        "order_id": [700001, 700002, 700003],

        "order_placed_at": [
            "2025-03-01 12:00:00",
            "2025-07-01 19:00:00",
            "2025-08-01 15:00:00",
        ],

        "restaurant_id": [1, 2, 3],

        "restaurant_avg_prep_minutes": [
            12.0, 15.0, 18.0
        ],

        "distance_km": [2.0, 4.0, 6.0],

        "items_count": [1, 2, 3],

        "order_subtotal": [15.0, 25.0, 35.0],

        "courier_trips_completed": [
            10.0, 30.0, np.nan
        ],

        "cuisine": ["pizza", "indian", "thai"],

        "city_zone": [
            "downtown", "midtown", "uptown"
        ],

        "courier_vehicle": [
            "bike", "car", "scooter"
        ],

        "weather": ["clear", "rain", None],

        "delivery_minutes": [25, 35, 45],
    })


def test_feature_configurations():

    assert len(FEATURE_CONFIGS) == 6


def test_invalid_feature_configuration():

    with pytest.raises(ValueError):

        build_candidate_pipeline(
            DummyRegressor(),
            "invalid_feature_set",
        )


def test_raw_pipeline(orders):

    pipeline = build_candidate_pipeline(
        DummyRegressor(),
        "raw",
    )

    X = orders.drop(
        columns="delivery_minutes"
    )

    y = orders["delivery_minutes"]

    pipeline.fit(X, y)

    predictions = pipeline.predict(X)

    assert np.isfinite(predictions).all()


def test_courier_features_excluded():

    numerical, categorical = FEATURE_CONFIGS[
        "without_courier"
    ]

    selected = set(
        numerical + categorical
    )

    assert not (
        selected & COURIER_DEPENDENT_FEATURES
    )


def test_without_courier_pipeline(orders):

    pipeline = build_candidate_pipeline(
        DummyRegressor(),
        "without_courier",
    )

    features = pipeline.named_steps["features"]

    original = features.fit_transform(orders)

    without_courier = orders.drop(
        columns=[
            "courier_vehicle",
            "courier_trips_completed",
        ]
    )

    transformed = features.transform(
        without_courier
    )

    np.testing.assert_allclose(
        original,
        transformed,
    )


def test_chronological_split(orders):

    earlier, later = chronological_split(
        orders
    )

    assert len(earlier) == 2

    assert len(later) == 1

    assert (
        pd.to_datetime(
            earlier["order_placed_at"]
        ).max()

        <

        pd.to_datetime(
            later["order_placed_at"]
        ).min()
    )