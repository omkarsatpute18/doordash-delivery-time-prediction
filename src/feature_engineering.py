from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    build_preprocessor,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"

TARGET = "delivery_minutes"


# Numerical features after feature engineering
ENGINEERED_NUMERICAL_FEATURES = [
    feature
    for feature in NUMERICAL_FEATURES
    if feature != "courier_trips_completed"
] + [
    "courier_experience_log",
    "subtotal_per_item",
    "is_weekend",
    "is_lunch_rush",
    "is_dinner_rush",
    "distance_bike",
    "distance_scooter",
    "distance_car",
    "distance_rain",
]


# Categorical features after feature engineering
ENGINEERED_CATEGORICAL_FEATURES = (
    CATEGORICAL_FEATURES + [
        "hour",
        "day_of_week",
        "month",
    ]
)


ENGINEERED_FEATURES = (
    ENGINEERED_NUMERICAL_FEATURES
    + ENGINEERED_CATEGORICAL_FEATURES
)


def engineer_features(X):
    """
    Generate deterministic order-level features.

    This function does not learn statistics from
    the dataset and does not use the target variable.
    """

    if not isinstance(X, pd.DataFrame):

        raise TypeError(
            "Feature engineering requires a pandas DataFrame."
        )

    # Validate required input columns
    required = set(
        NUMERICAL_FEATURES
        + CATEGORICAL_FEATURES
        + ["order_placed_at"]
    )

    missing = required - set(X.columns)

    if missing:

        raise ValueError(
            f"Missing input features: {sorted(missing)}"
        )

    # Avoid modifying the original dataset
    features = X.copy()

    # -----------------------------------------
    # 1. Temporal features
    # -----------------------------------------

    timestamps = pd.to_datetime(
        features["order_placed_at"],
        errors="coerce",
    )

    if timestamps.isna().any():

        raise ValueError("Invalid order timestamps.")

    features["hour"] = timestamps.dt.hour

    features["day_of_week"] = (
        timestamps.dt.day_of_week
    )

    features["month"] = timestamps.dt.month

    features["is_weekend"] = (
        timestamps.dt.day_of_week >= 5
    ).astype(int)

    features["is_lunch_rush"] = (
        timestamps.dt.hour.between(11, 13)
    ).astype(int)

    features["is_dinner_rush"] = (
        timestamps.dt.hour.between(18, 20)
    ).astype(int)

    # -----------------------------------------
    # 2. Order-level features
    # -----------------------------------------

    items = pd.to_numeric(
        features["items_count"],
        errors="raise",
    )

    if (
        not np.isfinite(items).all()
        or (items <= 0).any()
    ):

        raise ValueError(
            "items_count must be positive and finite."
        )

    features["subtotal_per_item"] = (
        pd.to_numeric(
            features["order_subtotal"],
            errors="raise",
        ) / items
    )

    # -----------------------------------------
    # 3. Courier experience transformation
    # -----------------------------------------

    experience = pd.to_numeric(
        features["courier_trips_completed"],
        errors="raise",
    )

    if (
        (experience.dropna() < 0).any()
        or not np.isfinite(experience.dropna()).all()
    ):

        raise ValueError(
            "courier_trips_completed must be "
            "nonnegative and finite."
        )

    features["courier_experience_log"] = (
        np.log1p(experience)
    )

    # -----------------------------------------
    # 4. Distance and vehicle interactions
    # -----------------------------------------

    distance = pd.to_numeric(
        features["distance_km"],
        errors="raise",
    )

    for vehicle in ["bike", "scooter", "car"]:

        indicator = (
            features["courier_vehicle"]
            .eq(vehicle)
            .fillna(False)
            .astype(int)
        )

        features[f"distance_{vehicle}"] = (
            distance * indicator
        )

    # -----------------------------------------
    # 5. Distance and weather interaction
    # -----------------------------------------

    rain_indicator = (
        features["weather"]
        .isin(["rain", "heavy_rain"])
        .astype(int)
    )

    features["distance_rain"] = (
        distance * rain_indicator
    )

    # Return selected features only
    return features.loc[
        :, ENGINEERED_FEATURES
    ].copy()


def engineer_features_without_courier(X):
    """
    Generate features without relying on assigned
    courier information.
    """

    data = X.copy()

    data["courier_vehicle"] = None
    data["courier_trips_completed"] = np.nan

    return engineer_features(data)

def build_feature_pipeline():
    """
    Combine deterministic feature engineering
    with leakage-free preprocessing.
    """

    preprocessor = build_preprocessor(
        numerical_features=ENGINEERED_NUMERICAL_FEATURES,
        categorical_features=ENGINEERED_CATEGORICAL_FEATURES,
    )

    pipeline = Pipeline(
        steps=[
            (
                "feature_engineering",
                FunctionTransformer(
                    engineer_features,
                    validate=False,
                ),
            ),
            (
                "preprocessor",
                preprocessor,
            ),
        ]
    )

    return pipeline


def main():

    print("=" * 60)
    print("DOORDASH - FEATURE ENGINEERING")
    print("=" * 60)

    train = pd.read_csv(
        DATA_DIR / "deliveries_train.csv"
    )

    test = pd.read_csv(
        DATA_DIR / "deliveries_test.csv"
    )

    X = train.drop(
        columns=[TARGET, "order_id"]
    )

    X_test = test.drop(
        columns=["order_id"]
    )

    X_train, X_val = train_test_split(
        X,
        test_size=0.2,
        random_state=42,
    )

    print("\nEngineered numerical features:")

    for feature in ENGINEERED_NUMERICAL_FEATURES:
        print(" -", feature)

    print("\nEngineered categorical features:")

    for feature in ENGINEERED_CATEGORICAL_FEATURES:
        print(" -", feature)

    print(
        "\nTotal selected and engineered features:",
        len(ENGINEERED_FEATURES),
    )

    # Check feature engineering
    engineered_train = engineer_features(X_train)
    engineered_val = engineer_features(X_val)
    engineered_test = engineer_features(X_test)

    print("\nEngineered dataset dimensions:")
    print("Training:", engineered_train.shape)
    print("Validation:", engineered_val.shape)
    print("Test:", engineered_test.shape)

    # Build complete feature pipeline
    pipeline = build_feature_pipeline()

    # Fit only on development training data
    train_processed = pipeline.fit_transform(
        X_train
    )

    val_processed = pipeline.transform(
        X_val
    )

    test_processed = pipeline.transform(
        X_test
    )

    print("\nProcessed dataset dimensions:")
    print("Training:", train_processed.shape)
    print("Validation:", val_processed.shape)
    print("Test:", test_processed.shape)

    # Validate transformed datasets
    for name, data in [
        ("Training", train_processed),
        ("Validation", val_processed),
        ("Test", test_processed),
    ]:

        if not np.isfinite(data).all():

            raise ValueError(
                f"{name} contains invalid numerical values."
            )

        print(f"[PASS] {name}: All values are finite")

    if not (
        train_processed.shape[1]
        == val_processed.shape[1]
        == test_processed.shape[1]
    ):

        raise ValueError(
            "Inconsistent processed feature dimensions."
        )

    print("[PASS] Consistent feature dimensions")

    preprocessor = pipeline.named_steps[
        "preprocessor"
    ]

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    print(
        "\nFinal model-ready features:",
        len(feature_names),
    )

    print("\n" + "=" * 60)
    print("ALL FEATURE ENGINEERING CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()