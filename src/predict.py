import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone

from src.data_validation import (
    validate_dataset,
    validate_overlap,
)


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "raw"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

TARGET = "delivery_minutes"

SELECTED_MODEL_PATH = (
    MODEL_DIR / "selected_development_model.joblib"
)

FINAL_MODEL_PATH = (
    MODEL_DIR / "best_model.joblib"
)

PREDICTIONS_PATH = (
    ROOT_DIR / "predictions.csv"
)

SUBMISSION_COLUMNS = [
    "order_id",
    "predicted_minutes",
]


def validate_predictions(
    submission,
    expected_order_ids,
):
    """
    Validate submission schema, order IDs,
    prediction count and numerical values.
    """

    if list(submission.columns) != SUBMISSION_COLUMNS:

        raise ValueError(
            "Invalid submission column names."
        )

    expected_ids = np.asarray(
        expected_order_ids
    )

    if len(submission) != len(expected_ids):

        raise ValueError(
            "Incorrect number of predictions."
        )

    if submission["order_id"].isna().any():

        raise ValueError(
            "Missing order IDs detected."
        )

    if submission["order_id"].duplicated().any():

        raise ValueError(
            "Duplicate order IDs detected."
        )

    if not np.array_equal(

        submission["order_id"].to_numpy(),

        expected_ids,
    ):

        raise ValueError(
            "Submission order IDs do not match test orders."
        )

    values = pd.to_numeric(

        submission["predicted_minutes"],

        errors="coerce",

    ).to_numpy(
        dtype=float,
        na_value=np.nan,
    )

    if not np.isfinite(values).all():

        raise ValueError(
            "Predictions contain missing or infinite values."
        )

    if (values <= 0).any():

        raise ValueError(
            "Predictions must be greater than zero."
        )


def create_predictions_dataframe(
    test_data,
    predictions,
):
    """
    Construct the required submission DataFrame
    while preserving test order IDs and row ordering.
    """

    predictions = np.asarray(
        predictions,
        dtype=float,
    )

    if (
        predictions.ndim != 1
        or len(predictions) != len(test_data)
    ):

        raise ValueError(
            "Prediction dimensions do not match test data."
        )

    submission = pd.DataFrame({

        "order_id": test_data[
            "order_id"
        ].to_numpy(),

        "predicted_minutes": predictions,
    })

    validate_predictions(

        submission,

        test_data["order_id"],
    )

    return submission


def save_predictions(
    submission,
    output_path,
    expected_order_ids,
):
    """
    Save predictions and verify the generated CSV
    before replacing the final output file.
    """

    output_path = Path(output_path)

    temporary_path = output_path.with_suffix(
        ".tmp.csv"
    )

    try:

        validate_predictions(

            submission,

            expected_order_ids,
        )

        submission.to_csv(

            temporary_path,

            index=False,
        )

        # Read back the generated file
        reloaded = pd.read_csv(
            temporary_path
        )

        validate_predictions(

            reloaded,

            expected_order_ids,
        )

        np.testing.assert_allclose(

            reloaded["predicted_minutes"],

            submission["predicted_minutes"],

            rtol=1e-10,

            atol=1e-10,
        )

        # Replace final file after successful validation
        temporary_path.replace(
            output_path
        )

        return reloaded

    finally:

        if temporary_path.exists():

            temporary_path.unlink()


def main():

    print("=" * 65)
    print("DOORDASH - FINAL TRAINING AND PREDICTION")
    print("=" * 65)

    MODEL_DIR.mkdir(

        parents=True,

        exist_ok=True,
    )

    REPORT_DIR.mkdir(

        parents=True,

        exist_ok=True,
    )

    # -----------------------------------------
    # 1. Load and validate datasets
    # -----------------------------------------

    train = pd.read_csv(

        DATA_DIR / "deliveries_train.csv"
    )

    test = pd.read_csv(

        DATA_DIR / "deliveries_test.csv"
    )

    errors = (

        validate_dataset(
            train, "TRAIN", 8000, True
        )

        + validate_dataset(
            test, "TEST", 2000, False
        )

        + validate_overlap(
            train, test
        )
    )

    if errors:

        raise ValueError(

            "Dataset validation failed:\n"

            + "\n".join(errors)
        )

    print("\n[PASS] Dataset validation")

    # -----------------------------------------
    # 2. Prepare complete training dataset
    # -----------------------------------------

    X_train = train.drop(

        columns=[
            TARGET,
            "order_id",
        ]
    )

    y_train = train[TARGET]

    X_test = test.drop(

        columns=["order_id"]
    )

    print("\nFinal training rows:", len(X_train))

    print("Test prediction rows:", len(X_test))

    # -----------------------------------------
    # 3. Load selected development pipeline
    # -----------------------------------------

    development_model = joblib.load(

        SELECTED_MODEL_PATH
    )

    with open(

        REPORT_DIR / "optimization_summary.json",

        encoding="utf-8",

    ) as file:

        optimization = json.load(file)

    print(

        "\nSelected model:",

        optimization["selected_model"]
    )

    print(

        "Selected feature set:",

        optimization["selected_feature_set"]
    )

    # Clone to create a fresh, unfitted pipeline
    final_model = clone(
        development_model
    )

    # -----------------------------------------
    # 4. Train on all labeled orders
    # -----------------------------------------

    print("\nTraining final model...")

    final_model.fit(

        X_train,

        y_train,
    )

    print(

        "[PASS] Final model trained on",

        len(X_train),

        "orders"
    )

    # -----------------------------------------
    # 5. Generate test predictions
    # -----------------------------------------

    predictions = final_model.predict(

        X_test
    )

    submission = create_predictions_dataframe(

        test,

        predictions,
    )

    # -----------------------------------------
    # 6. Save and verify final model
    # -----------------------------------------

    joblib.dump(

        final_model,

        FINAL_MODEL_PATH,
    )

    reloaded_model = joblib.load(

        FINAL_MODEL_PATH
    )

    reloaded_predictions = (

        reloaded_model.predict(X_test)
    )

    np.testing.assert_allclose(

        predictions,

        reloaded_predictions,

        rtol=1e-10,

        atol=1e-10,
    )

    print(

        "[PASS] Saved model prediction consistency"
    )

    # -----------------------------------------
    # 7. Save submission CSV
    # -----------------------------------------

    saved = save_predictions(

        submission,

        PREDICTIONS_PATH,

        test["order_id"],
    )

    print("\n[PASS] Submission CSV validation")

    print("[PASS] Correct order IDs")

    print("[PASS] No duplicate predictions")

    print("[PASS] No null or infinite predictions")

    print("[PASS] All predictions are positive")

    # -----------------------------------------
    # 8. Generate submission summary
    # -----------------------------------------

    values = saved["predicted_minutes"]

    summary = {

        "model": optimization[
            "selected_model"
        ],

        "feature_set": optimization[
            "selected_feature_set"
        ],

        "final_training_rows": len(train),

        "test_orders": len(test),

        "predictions_generated": len(saved),

        "submission_columns": list(
            saved.columns
        ),

        "training_target_mean": float(
            y_train.mean()
        ),

        "minimum_prediction": float(
            values.min()
        ),

        "maximum_prediction": float(
            values.max()
        ),

        "mean_prediction": float(
            values.mean()
        ),

        "median_prediction": float(
            values.median()
        ),

        "prediction_std": float(
            values.std()
        ),

        "validation_reference": (
            optimization["development_validation"]
        ),

        "submission_validation_passed": True,

        "test_mae": None,

        "test_mae_note": (
            "Test delivery times are unavailable. "
            "Hidden-test MAE cannot be calculated locally."
        ),
    }

    with open(

        REPORT_DIR / "prediction_summary.json",

        "w",

        encoding="utf-8",

    ) as file:

        json.dump(

            summary,

            file,

            indent=4,
        )

    print("\nPREDICTION SUMMARY")

    print("Generated predictions:", len(saved))

    print(

        f"Minimum prediction: "
        f"{values.min():.4f} minutes"
    )

    print(

        f"Maximum prediction: "
        f"{values.max():.4f} minutes"
    )

    print(

        f"Mean prediction: "
        f"{values.mean():.4f} minutes"
    )

    print("\nFirst five predictions:")

    print(

        saved.head().to_string(

            index=False
        )
    )

    print("\nSaved artifacts:")

    print(" - predictions.csv")

    print(" - models/best_model.joblib")

    print(" - reports/prediction_summary.json")

    print("\n" + "=" * 65)

    print("FINAL PREDICTIONS GENERATED SUCCESSFULLY")

    print("=" * 65)


if __name__ == "__main__":

    main()