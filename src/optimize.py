import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone

from sklearn.model_selection import (
    KFold,
    RandomizedSearchCV,
    cross_val_score,
    train_test_split,
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from src.preprocessing import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    build_preprocessor,
)

from src.feature_engineering import (
    engineer_features,
    engineer_features_without_courier,
    ENGINEERED_NUMERICAL_FEATURES,
    ENGINEERED_CATEGORICAL_FEATURES,
)

from src.train import create_models

from src.evaluate import (
    calculate_metrics,
    calculate_improvement,
)


ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data" / "raw"
MODEL_DIR = ROOT_DIR / "models"
REPORT_DIR = ROOT_DIR / "reports"

TARGET = "delivery_minutes"
RANDOM_STATE = 42


# ---------------------------------------------
# 1. Feature configurations
# ---------------------------------------------

OPERATIONAL_NUMERICAL = [
    feature
    for feature in NUMERICAL_FEATURES
    if feature != "courier_trips_completed"
] + [
    "courier_experience_log",
    "subtotal_per_item",
]

TEMPORAL_NUMERICAL = OPERATIONAL_NUMERICAL + [
    "is_weekend",
    "is_lunch_rush",
    "is_dinner_rush",
]

TEMPORAL_CATEGORICAL = CATEGORICAL_FEATURES + [
    "hour",
    "day_of_week",
    "month",
]

COURIER_DEPENDENT_FEATURES = {
    "courier_experience_log",
    "courier_vehicle",
    "distance_bike",
    "distance_scooter",
    "distance_car",
}

FEATURE_CONFIGS = {

    "raw": (
        NUMERICAL_FEATURES,
        CATEGORICAL_FEATURES,
    ),

    "operational": (
        OPERATIONAL_NUMERICAL,
        CATEGORICAL_FEATURES,
    ),

    "operational_temporal": (
        TEMPORAL_NUMERICAL,
        TEMPORAL_CATEGORICAL,
    ),

    "all_engineered": (
        ENGINEERED_NUMERICAL_FEATURES,
        ENGINEERED_CATEGORICAL_FEATURES,
    ),

    "without_restaurant_id": (
        ENGINEERED_NUMERICAL_FEATURES,

        [
            feature
            for feature in ENGINEERED_CATEGORICAL_FEATURES
            if feature != "restaurant_id"
        ],
    ),

    "without_courier": (
        [
            feature
            for feature in ENGINEERED_NUMERICAL_FEATURES
            if feature not in COURIER_DEPENDENT_FEATURES
        ],

        [
            feature
            for feature in ENGINEERED_CATEGORICAL_FEATURES
            if feature not in COURIER_DEPENDENT_FEATURES
        ],
    ),
}


def build_candidate_pipeline(
    regressor,
    feature_set,
):
    """
    Build a model pipeline for a particular
    feature configuration.
    """

    if feature_set not in FEATURE_CONFIGS:

        raise ValueError(
            f"Unknown feature configuration: {feature_set}"
        )

    numerical, categorical = FEATURE_CONFIGS[
        feature_set
    ]

    preprocessor = build_preprocessor(
        numerical_features=numerical,
        categorical_features=categorical,
    )

    if feature_set == "raw":

        features = preprocessor

    else:

        transformer = (
            engineer_features_without_courier
            if feature_set == "without_courier"
            else engineer_features
        )

        features = Pipeline(
            steps=[
                (
                    "engineering",
                    FunctionTransformer(
                        transformer,
                        validate=False,
                    ),
                ),

                (
                    "preprocessor",
                    preprocessor,
                ),
            ]
        )

    return Pipeline(
        steps=[
            ("features", features),
            ("regressor", regressor),
        ]
    )


def prepare_xy(data):

    X = data.drop(
        columns=[TARGET, "order_id"]
    )

    y = data[TARGET]

    return X, y


def chronological_split(
    data,
    cutoff="2025-08-01",
):
    """
    Split orders according to their actual
    order placement timestamps.
    """

    timestamps = pd.to_datetime(
        data["order_placed_at"],
        errors="raise",
    )

    cutoff = pd.Timestamp(cutoff)

    earlier = data.loc[
        timestamps < cutoff
    ].copy()

    later = data.loc[
        timestamps >= cutoff
    ].copy()

    if earlier.empty or later.empty:

        raise ValueError(
            "Chronological split contains an empty partition."
        )

    return earlier, later


def main():

    print("=" * 65)
    print("DOORDASH - MODEL OPTIMIZATION")
    print("=" * 65)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    data = pd.read_csv(
        DATA_DIR / "deliveries_train.csv"
    )

    development, validation = train_test_split(
        data,
        test_size=0.2,
        random_state=RANDOM_STATE,
    )

    X_train, y_train = prepare_xy(development)

    X_val, y_val = prepare_xy(validation)

    cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    base_model = create_models()[
        "HistGradientBoosting"
    ]

    # -----------------------------------------
    # 2. Feature ablation study
    # -----------------------------------------

    print("\nFEATURE ABLATION STUDY")

    ablation_results = []

    for feature_set in FEATURE_CONFIGS:

        print(f"\nEvaluating: {feature_set}")

        pipeline = build_candidate_pipeline(
            clone(base_model),
            feature_set,
        )

        scores = -cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            error_score="raise",
        )

        ablation_results.append({
            "feature_set": feature_set,

            "cv_mae_mean": float(
                scores.mean()
            ),

            "cv_mae_std": float(
                scores.std()
            ),
        })

        print(
            f"CV MAE: {scores.mean():.4f}"
        )

    ablation = pd.DataFrame(
        ablation_results
    ).sort_values(
        "cv_mae_mean"
    ).reset_index(drop=True)

    ablation.to_csv(
        REPORT_DIR / "feature_ablation.csv",
        index=False,
    )

    print("\nABLATION RESULTS")

    print(
        ablation.round(4).to_string(
            index=False
        )
    )

    best_feature_set = str(
        ablation.iloc[0]["feature_set"]
    )

    default_cv_mae = float(
        ablation.iloc[0]["cv_mae_mean"]
    )

    print(
        "\nBest feature configuration:",
        best_feature_set
    )

    # -----------------------------------------
    # 3. Hyperparameter optimization
    # -----------------------------------------

    print("\nHYPERPARAMETER SEARCH")

    candidate = build_candidate_pipeline(
        clone(base_model),
        best_feature_set,
    )

    parameter_space = {

        "regressor__learning_rate": [
            0.03, 0.05, 0.08, 0.1
        ],

        "regressor__max_iter": [
            100, 180, 250, 300
        ],

        "regressor__max_leaf_nodes": [
            7, 15, 31
        ],

        "regressor__min_samples_leaf": [
            10, 20, 30
        ],

        "regressor__l2_regularization": [
            0.0, 0.1, 1.0
        ],

        "regressor__loss": [
            "absolute_error",
            "squared_error",
        ],
    }

    search = RandomizedSearchCV(
        estimator=candidate,
        param_distributions=parameter_space,
        n_iter=12,
        scoring="neg_mean_absolute_error",
        cv=cv,
        n_jobs=1,
        random_state=RANDOM_STATE,
        refit=True,
        verbose=1,
        error_score="raise",
    )

    search.fit(
        X_train,
        y_train
    )

    tuned_cv_mae = -float(
        search.best_score_
    )

    print("\nBest search parameters:")

    print(search.best_params_)

    print(
        f"Tuned CV MAE: {tuned_cv_mae:.4f}"
    )

    search_results = pd.DataFrame(
        search.cv_results_
    )

    search_report = pd.DataFrame({

        "rank": search_results[
            "rank_test_score"
        ],

        "cv_mae_mean": -search_results[
            "mean_test_score"
        ],

        "cv_mae_std": search_results[
            "std_test_score"
        ],

        "parameters": search_results[
            "params"
        ].apply(json.dumps),
    })

    search_report.sort_values(
        "rank"
    ).to_csv(
        REPORT_DIR / "hyperparameter_search.csv",
        index=False,
    )

    # -----------------------------------------
    # 4. Select tuned or original configuration
    # -----------------------------------------

    if tuned_cv_mae < default_cv_mae:

        selected_pipeline = search.best_estimator_

        selected_cv_mae = tuned_cv_mae

        tuning_accepted = True

    else:

        selected_pipeline = build_candidate_pipeline(
            clone(base_model),
            best_feature_set,
        )

        selected_pipeline.fit(
            X_train,
            y_train,
        )

        selected_cv_mae = default_cv_mae

        tuning_accepted = False

    print(
        "\nHyperparameter tuning accepted:",
        tuning_accepted
    )

    # -----------------------------------------
    # 5. Development validation
    # -----------------------------------------

    validation_predictions = (
        selected_pipeline.predict(X_val)
    )

    validation_metrics = calculate_metrics(
        y_val,
        validation_predictions,
    )

    baseline_predictions = np.full(
        len(y_val),
        y_train.mean(),
    )

    baseline_metrics = calculate_metrics(
        y_val,
        baseline_predictions,
    )

    validation_improvement = calculate_improvement(
        baseline_metrics["mae"],
        validation_metrics["mae"],
    )

    print("\nSELECTED MODEL VALIDATION")

    print(
        f"Selected CV MAE: {selected_cv_mae:.4f}"
    )

    print(
        f"Validation MAE: "
        f"{validation_metrics['mae']:.4f}"
    )

    print(
        f"Validation improvement: "
        f"{validation_improvement:.2f}%"
    )

    # -----------------------------------------
    # 6. Chronological robustness testing
    # -----------------------------------------

    earlier, later = chronological_split(data)

    X_early, y_early = prepare_xy(earlier)

    X_late, y_late = prepare_xy(later)

    chronological_model = clone(
        selected_pipeline
    )

    chronological_model.fit(
        X_early,
        y_early,
    )

    chronological_predictions = (
        chronological_model.predict(X_late)
    )

    chronological_metrics = calculate_metrics(
        y_late,
        chronological_predictions,
    )

    chronological_baseline = calculate_metrics(
        y_late,
        np.full(
            len(y_late),
            y_early.mean(),
        ),
    )

    chronological_improvement = calculate_improvement(
        chronological_baseline["mae"],
        chronological_metrics["mae"],
    )

    print("\nCHRONOLOGICAL ROBUSTNESS TEST")

    print("March-July training rows:", len(earlier))

    print("August validation rows:", len(later))

    print(
        f"Baseline MAE: "
        f"{chronological_baseline['mae']:.4f}"
    )

    print(
        f"Model MAE: "
        f"{chronological_metrics['mae']:.4f}"
    )

    print(
        f"Improvement: "
        f"{chronological_improvement:.2f}%"
    )

    # -----------------------------------------
    # 7. Save selected model and reports
    # -----------------------------------------

    selected_regressor = selected_pipeline.named_steps[
        "regressor"
    ]

    selected_parameters = (
        selected_regressor.get_params(
            deep=False
        )
    )

    summary = {
        "selected_model": "HistGradientBoosting",

        "selected_feature_set": best_feature_set,

        "default_cv_mae": default_cv_mae,

        "tuned_cv_mae": tuned_cv_mae,

        "selected_cv_mae": selected_cv_mae,

        "tuning_accepted": tuning_accepted,

        "selected_parameters": selected_parameters,

        "development_validation": {

            "baseline_mae": baseline_metrics["mae"],

            "metrics": validation_metrics,

            "improvement_pct": validation_improvement,
        },

        "chronological_robustness": {

            "training_rows": len(earlier),

            "validation_rows": len(later),

            "baseline_mae": chronological_baseline["mae"],

            "metrics": chronological_metrics,

            "improvement_pct": chronological_improvement,
        },

        "evaluation_limitations": (
            "The random validation split was previously "
            "explored. The chronological robustness test "
            "uses a configuration selected through random "
            "cross-validation over the same overall period."
        ),
    }

    with open(
        REPORT_DIR / "optimization_summary.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4,
        )

    joblib.dump(
        selected_pipeline,
        MODEL_DIR / "selected_development_model.joblib",
    )

    print("\n" + "=" * 65)
    print("MODEL OPTIMIZATION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()