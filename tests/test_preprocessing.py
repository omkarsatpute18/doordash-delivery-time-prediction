import numpy as np
import pandas as pd
import pytest

from src.preprocessing import (
    build_preprocessor,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
)


@pytest.fixture
def sample_data():

    return pd.DataFrame({
        "order_id": [700001, 700002, 700003],
        "order_placed_at": [
            "2025-03-01 12:00:00",
            "2025-03-01 13:00:00",
            "2025-03-01 14:00:00",
        ],
        "restaurant_id": [1, 2, 3],
        "restaurant_avg_prep_minutes": [12.0, 15.0, 18.0],
        "distance_km": [2.0, 4.0, 6.0],
        "items_count": [1, 2, 3],
        "order_subtotal": [15.0, 25.0, 35.0],
        "courier_trips_completed": [10.0, 30.0, np.nan],
        "cuisine": ["pizza", "indian", "thai"],
        "city_zone": ["downtown", "midtown", "uptown"],
        "courier_vehicle": ["bike", "car", "scooter"],
        "weather": ["clear", np.nan, "rain"],
        "delivery_minutes": [25, 35, 45],
    })


def test_preprocessor_creation():

    preprocessor = build_preprocessor()

    assert preprocessor is not None


def test_no_missing_processed_values(sample_data):

    preprocessor = build_preprocessor()

    transformed = preprocessor.fit_transform(
        sample_data
    )

    assert np.isfinite(transformed).all()


def test_median_imputation(sample_data):

    preprocessor = build_preprocessor()
    preprocessor.fit(sample_data)

    imputer = (
        preprocessor
        .named_transformers_["numerical"]
        .named_steps["imputer"]
    )

    index = NUMERICAL_FEATURES.index(
        "courier_trips_completed"
    )

    assert imputer.statistics_[index] == 20.0


def test_missing_weather_category(sample_data):

    preprocessor = build_preprocessor()
    preprocessor.fit(sample_data)

    encoder = (
        preprocessor
        .named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    index = CATEGORICAL_FEATURES.index("weather")

    assert "Unknown" in encoder.categories_[index]


def test_unseen_categories(sample_data):

    preprocessor = build_preprocessor()

    training = preprocessor.fit_transform(
        sample_data
    )

    unseen = sample_data.iloc[[0]].copy()

    unseen["restaurant_id"] = 999
    unseen["cuisine"] = "new_cuisine"
    unseen["weather"] = "new_weather"

    transformed = preprocessor.transform(unseen)

    assert transformed.shape[1] == training.shape[1]
    assert np.isfinite(transformed).all()


def test_no_target_or_identifier_leakage(sample_data):

    preprocessor = build_preprocessor()
    preprocessor.fit(sample_data)

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    assert not any(
        "delivery_minutes" in feature
        for feature in feature_names
    )

    assert not any(
        "order_id" in feature
        for feature in feature_names
    )

    assert not any(
        "order_placed_at" in feature
        for feature in feature_names
    )


def test_training_statistics_not_changed(sample_data):

    preprocessor = build_preprocessor()
    preprocessor.fit(sample_data)

    imputer = (
        preprocessor
        .named_transformers_["numerical"]
        .named_steps["imputer"]
    )

    original_statistics = imputer.statistics_.copy()

    validation = sample_data.iloc[[0]].copy()

    validation["courier_trips_completed"] = 100000

    preprocessor.transform(validation)

    np.testing.assert_array_equal(
        original_statistics,
        imputer.statistics_,
    )


def test_original_dataset_not_modified(sample_data):

    original = sample_data.copy(deep=True)

    preprocessor = build_preprocessor()
    preprocessor.fit_transform(sample_data)

    pd.testing.assert_frame_equal(
        original,
        sample_data
    )


def test_excluded_features_rejected():

    with pytest.raises(ValueError):

        build_preprocessor(
            numerical_features=[
                *NUMERICAL_FEATURES,
                "delivery_minutes",
            ]
        )


def test_missing_indicator_created(sample_data):

    preprocessor = build_preprocessor()
    preprocessor.fit(sample_data)

    names = preprocessor.get_feature_names_out()

    assert any(
        "missingindicator_courier_trips_completed"
        in name
        for name in names
    )