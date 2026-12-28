from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data" / "raw"

TARGET = "delivery_minutes"

NUMERICAL_FEATURES = [
    "restaurant_avg_prep_minutes",
    "distance_km",
    "items_count",
    "order_subtotal",
    "courier_trips_completed",
]

CATEGORICAL_FEATURES = [
    "restaurant_id",
    "cuisine",
    "city_zone",
    "courier_vehicle",
    "weather",
]

EXCLUDED_FEATURES = {
    "order_id",
    "order_placed_at",
    TARGET,
}


def normalize_categories(X):
    """
    Convert categorical values to consistent string types
    while preserving missing values.
    """

    frame = pd.DataFrame(X).copy()

    return (
        frame.astype("string")
        .astype(object)
        .where(frame.notna(), np.nan)
    )


def build_preprocessor(
    numerical_features=None,
    categorical_features=None,
):
    """
    Build an unfitted preprocessing pipeline.

    Custom feature lists allow additional engineered
    features to be introduced in later phases.
    """

    numerical_features = (
        list(NUMERICAL_FEATURES)
        if numerical_features is None
        else list(numerical_features)
    )

    categorical_features = (
        list(CATEGORICAL_FEATURES)
        if categorical_features is None
        else list(categorical_features)
    )

    # Prevent overlapping feature definitions
    overlap = (
        set(numerical_features)
        & set(categorical_features)
    )

    if overlap:
        raise ValueError(
            f"Features assigned to multiple groups: {overlap}"
        )

    # Prevent inclusion of excluded columns
    selected_features = (
        set(numerical_features)
        | set(categorical_features)
    )

    forbidden = selected_features & EXCLUDED_FEATURES

    if forbidden:
        raise ValueError(
            f"Excluded features detected: {forbidden}"
        )

    # Numerical preprocessing pipeline
    numerical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    add_indicator=True,
                    keep_empty_features=True,
                ),
            ),
            (
                "scaler",
                StandardScaler(),
            ),
        ]
    )

    # Categorical preprocessing pipeline
    categorical_pipeline = Pipeline(
        steps=[
            (
                "normalize",
                FunctionTransformer(
                    normalize_categories,
                    feature_names_out="one-to-one",
                ),
            ),
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value="Unknown",
                    keep_empty_features=True,
                ),
            ),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    # Combine both pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_features,
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_features,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )

    return preprocessor


def main():
    print("=" * 60)
    print("DOORDASH - DATA PREPROCESSING")
    print("=" * 60)

    # Load training and test datasets
    train = pd.read_csv(
        DATA_DIR / "deliveries_train.csv"
    )

    test = pd.read_csv(
        DATA_DIR / "deliveries_test.csv"
    )

    # Separate predictors and target
    X = train.drop(
        columns=[TARGET, "order_id"]
    )

    y = train[TARGET]

    X_test = test.drop(
        columns=["order_id"]
    )

    # Create development split
    X_train, X_val, y_train, y_val = (
        train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
        )
    )

    print("\nOriginal dataset dimensions:")
    print("Training:", X_train.shape)
    print("Validation:", X_val.shape)
    print("Test:", X_test.shape)

    preprocessor = build_preprocessor()

    # Fit exclusively on training data
    X_train_processed = preprocessor.fit_transform(
        X_train
    )

    # Apply the fitted transformations
    X_val_processed = preprocessor.transform(
        X_val
    )

    X_test_processed = preprocessor.transform(
        X_test
    )

    print("\nProcessed dataset dimensions:")
    print("Training:", X_train_processed.shape)
    print("Validation:", X_val_processed.shape)
    print("Test:", X_test_processed.shape)

    # Feature names
    feature_names = (
        preprocessor.get_feature_names_out()
    )

    print(
        "\nTotal processed features:",
        len(feature_names)
    )

    print("\nFirst 10 processed features:")

    for feature in feature_names[:10]:
        print(" -", feature)

    # Verify processed data quality
    for name, data in [
        ("Training", X_train_processed),
        ("Validation", X_val_processed),
        ("Test", X_test_processed),
    ]:

        if not np.isfinite(data).all():
            raise ValueError(
                f"{name} contains invalid numerical values."
            )

        print(f"[PASS] {name}: No NaN or infinite values")

    # Verify consistent dimensions
    if not (
        X_train_processed.shape[1]
        == X_val_processed.shape[1]
        == X_test_processed.shape[1]
    ):
        raise ValueError(
            "Processed feature dimensions are inconsistent."
        )

    print("[PASS] Consistent feature dimensions")

    print("\n" + "=" * 60)
    print("ALL PREPROCESSING CHECKS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()