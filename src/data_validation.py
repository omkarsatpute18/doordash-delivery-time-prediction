import sys
from pathlib import Path

import numpy as np
import pandas as pd


# Project paths
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"

TRAIN_PATH = DATA_DIR / "deliveries_train.csv"
TEST_PATH = DATA_DIR / "deliveries_test.csv"

TARGET = "delivery_minutes"

FEATURE_COLUMNS = [
    "order_id",
    "order_placed_at",
    "restaurant_id",
    "cuisine",
    "restaurant_avg_prep_minutes",
    "city_zone",
    "distance_km",
    "items_count",
    "order_subtotal",
    "courier_vehicle",
    "courier_trips_completed",
    "weather",
]

OPTIONAL_COLUMNS = {
    "courier_trips_completed",
    "weather",
}

INTEGER_COLUMNS = {
    "order_id",
    "restaurant_id",
    "items_count",
    "courier_trips_completed",
    TARGET,
}

POSITIVE_COLUMNS = {
    "order_id",
    "restaurant_id",
    "restaurant_avg_prep_minutes",
    "distance_km",
    "items_count",
    TARGET,
}

NONNEGATIVE_COLUMNS = {
    "order_subtotal",
    "courier_trips_completed",
}

CATEGORICAL_COLUMNS = [
    "cuisine",
    "city_zone",
    "courier_vehicle",
    "weather",
]


def validate_dataset(df, name, expected_rows, include_target):
    """
    Validate dataset schema, dimensions, missing values,
    numerical values, timestamps and categorical values.
    """

    errors = []
    expected = set(FEATURE_COLUMNS)

    if include_target:
        expected.add(TARGET)

    # 1. Validate schema
    missing = expected - set(df.columns)
    extra = set(df.columns) - expected

    if missing:
        errors.append(f"Missing columns: {sorted(missing)}")

    if extra:
        errors.append(f"Unexpected columns: {sorted(extra)}")

    # 2. Validate row count
    if len(df) != expected_rows:
        errors.append(
            f"Expected {expected_rows} rows, found {len(df)}."
        )

    if missing or extra:
        return errors

    # 3. Validate duplicate records
    if df.duplicated().any():
        errors.append("Duplicate rows detected.")

    if df["order_id"].duplicated().any():
        errors.append("Duplicate order IDs detected.")

    # 4. Validate missing values
    for column in sorted(expected - OPTIONAL_COLUMNS):
        if df[column].isna().any():
            errors.append(
                f"Unexpected missing values in {column}."
            )

    # 5. Validate numerical columns
    numerical_columns = (
        POSITIVE_COLUMNS | NONNEGATIVE_COLUMNS
    ) & expected

    for column in sorted(numerical_columns):

        raw = df[column]
        numeric = pd.to_numeric(raw, errors="coerce")

        if (raw.notna() & numeric.isna()).any():
            errors.append(f"Non-numeric values in {column}.")

        values = numeric.dropna().to_numpy(dtype=float)

        if not np.isfinite(values).all():
            errors.append(f"Infinite values in {column}.")
            continue

        if column in POSITIVE_COLUMNS:
            if (values <= 0).any():
                errors.append(
                    f"{column} must be greater than zero."
                )

        if column in NONNEGATIVE_COLUMNS:
            if (values < 0).any():
                errors.append(
                    f"{column} cannot be negative."
                )

        if column in INTEGER_COLUMNS:
            if (values % 1 != 0).any():
                errors.append(
                    f"{column} must contain integer values."
                )

    # 6. Validate timestamps
    dates = pd.to_datetime(
        df["order_placed_at"],
        format="%Y-%m-%d %H:%M:%S",
        errors="coerce",
    )

    if dates.isna().any():
        errors.append("Invalid order timestamps.")

    if (
        (dates < pd.Timestamp("2025-03-01"))
        | (dates >= pd.Timestamp("2025-09-01"))
    ).any():
        errors.append(
            "Order timestamps outside March-August 2025."
        )

    # 7. Validate categorical features
    for column in CATEGORICAL_COLUMNS:
        if (
            df[column]
            .dropna()
            .astype(str)
            .str.strip()
            .eq("")
            .any()
        ):
            errors.append(f"Blank categories in {column}.")

    valid_vehicles = {"bike", "scooter", "car"}

    if not df["courier_vehicle"].isin(valid_vehicles).all():
        errors.append("Invalid courier vehicle categories.")

    # 8. Display validation summary
    print(f"\n{name} dataset: {df.shape}")
    print(f"Duplicate rows: {df.duplicated().sum()}")
    print(
        f"Duplicate order IDs: "
        f"{df['order_id'].duplicated().sum()}"
    )

    print("Expected missing values:")

    for column in sorted(OPTIONAL_COLUMNS):
        print(f"  {column}: {df[column].isna().sum()}")

    print(f"Order period: {dates.min()} to {dates.max()}")

    # 9. Report extreme target values
    if include_target:
        target = pd.to_numeric(df[TARGET], errors="coerce")

        print(
            f"Target range: {target.min()} "
            f"to {target.max()} minutes"
        )

        print(
            f"Deliveries over 60 minutes: "
            f"{target.gt(60).sum()}"
        )

    return errors


def validate_overlap(train, test):
    """
    Ensure training and testing datasets contain
    different order IDs.
    """

    if (
        "order_id" not in train.columns
        or "order_id" not in test.columns
    ):
        return ["Cannot verify overlap: order_id is missing."]

    train_ids = set(
        pd.to_numeric(
            train["order_id"], errors="coerce"
        ).dropna()
    )

    test_ids = set(
        pd.to_numeric(
            test["order_id"], errors="coerce"
        ).dropna()
    )

    overlap = train_ids & test_ids

    print(
        f"\nOverlapping train/test order IDs: {len(overlap)}"
    )

    if overlap:
        return [f"{len(overlap)} overlapping order IDs found."]

    return []


def main():
    print("=" * 60)
    print("DOORDASH - DATA VALIDATION")
    print("=" * 60)

    try:
        train = pd.read_csv(TRAIN_PATH)
        test = pd.read_csv(TEST_PATH)

    except (OSError, pd.errors.ParserError,
            pd.errors.EmptyDataError) as error:

        print(f"Failed to load datasets: {error}")
        return 1

    train_errors = validate_dataset(
        train,
        name="TRAIN",
        expected_rows=8000,
        include_target=True,
    )

    test_errors = validate_dataset(
        test,
        name="TEST",
        expected_rows=2000,
        include_target=False,
    )

    overlap_errors = validate_overlap(train, test)

    errors = (
        [f"TRAIN: {e}" for e in train_errors]
        + [f"TEST: {e}" for e in test_errors]
        + overlap_errors
    )

    print("\n" + "=" * 60)

    if errors:
        print("DATA VALIDATION FAILED")

        for error in errors:
            print(f"[ERROR] {error}")

        return 1

    print("ALL DATA VALIDATION CHECKS PASSED")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())