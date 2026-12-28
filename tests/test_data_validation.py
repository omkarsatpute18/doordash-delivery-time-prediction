import pandas as pd
import pytest

from src.data_validation import (
    validate_dataset,
    validate_overlap,
)


@pytest.fixture
def valid_order():
    return pd.DataFrame(
        [
            {
                "order_id": 700001,
                "order_placed_at": "2025-03-01 12:00:00",
                "restaurant_id": 10,
                "cuisine": "pizza",
                "restaurant_avg_prep_minutes": 15.0,
                "city_zone": "downtown",
                "distance_km": 3.5,
                "items_count": 2,
                "order_subtotal": 25.50,
                "courier_vehicle": "bike",
                "courier_trips_completed": 120,
                "weather": "clear",
                "delivery_minutes": 32,
            }
        ]
    )


def test_valid_dataset(valid_order):
    errors = validate_dataset(
        valid_order, "TEST", 1, True
    )
    assert errors == []


def test_allowed_missing_values(valid_order):
    valid_order["weather"] = None
    valid_order["courier_trips_completed"] = None

    errors = validate_dataset(
        valid_order, "TEST", 1, True
    )

    assert errors == []


def test_negative_distance(valid_order):
    valid_order.loc[0, "distance_km"] = -5

    errors = validate_dataset(
        valid_order, "TEST", 1, True
    )

    assert any("distance_km" in e for e in errors)


def test_duplicate_order_id(valid_order):
    duplicated = pd.concat(
        [valid_order, valid_order],
        ignore_index=True,
    )

    errors = validate_dataset(
        duplicated, "TEST", 2, True
    )

    assert "Duplicate order IDs detected." in errors


def test_missing_target(valid_order):
    data = valid_order.drop(columns="delivery_minutes")

    errors = validate_dataset(
        data, "TEST", 1, True
    )

    assert any("Missing columns" in e for e in errors)


def test_target_leakage_in_test_data(valid_order):
    errors = validate_dataset(
        valid_order, "TEST", 1, False
    )

    assert any("Unexpected columns" in e for e in errors)


def test_invalid_timestamp(valid_order):
    valid_order.loc[0, "order_placed_at"] = "invalid-date"

    errors = validate_dataset(
        valid_order, "TEST", 1, True
    )

    assert "Invalid order timestamps." in errors


def test_invalid_vehicle(valid_order):
    valid_order.loc[0, "courier_vehicle"] = "invalid"

    errors = validate_dataset(
        valid_order, "TEST", 1, True
    )

    assert "Invalid courier vehicle categories." in errors


def test_overlapping_order_ids(valid_order):
    errors = validate_overlap(valid_order, valid_order)

    assert len(errors) == 1


def test_no_overlapping_order_ids(valid_order):
    test_order = valid_order.copy()
    test_order.loc[0, "order_id"] = 700002

    errors = validate_overlap(valid_order, test_order)

    assert errors == []