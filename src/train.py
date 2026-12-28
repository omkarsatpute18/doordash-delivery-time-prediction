import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.dummy import DummyRegressor

from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)

from sklearn.linear_model import Ridge

from sklearn.model_selection import (
    KFold,
    cross_val_score,
    train_test_split,
)

from sklearn.pipeline import Pipeline

from src.feature_engineering import (
    build_feature_pipeline,
)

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
VALIDATION_SIZE = 0.2
N_SPLITS = 5

BASELINE_NAME = "MeanBaseline"


def create_models():
    """
    Define baseline and candidate regression models.
    """

    return {

        BASELINE_NAME: DummyRegressor(
            strategy="mean"
        ),

        "Ridge": Ridge(
            alpha=10.0
        ),

        "GradientBoosting": GradientBoostingRegressor(
            loss="absolute_error",
            n_estimators=220,
            learning_rate=0.05,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),

        "HistGradientBoosting": HistGradientBoostingRegressor(
            loss="absolute_error",
            max_iter=180,
            learning_rate=0.08,
            max_leaf_nodes=15,
            random_state=RANDOM_STATE,
        ),
    }


def build_model_pipeline(regressor):
    """
    Combine feature engineering, preprocessing
    and a regression model in one pipeline.
    """

    return Pipeline(
        steps=[
            (
                "features",
                build_feature_pipeline(),
            ),
            (
                "regressor",
                regressor,
            ),
        ]
    )


def main():

    print("=" * 65)
    print("DOORDASH - MODEL TRAINING")
    print("=" * 65)

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # -----------------------------------------
    # 1. Load labeled training data
    # -----------------------------------------

    data = pd.read_csv(
        DATA_DIR / "deliveries_train.csv"
    )

    development, validation = train_test_split(
        data,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    X_train = development.drop(
        columns=[TARGET, "order_id"]
    )

    y_train = development[TARGET]

    X_val = validation.drop(
        columns=[TARGET, "order_id"]
    )

    y_val = validation[TARGET]

    print("\nDevelopment training rows:", len(X_train))
    print("Validation rows:", len(X_val))

    # -----------------------------------------
    # 2. Cross-validation configuration
    # -----------------------------------------

    cv = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    models = create_models()

    results = []

    fitted_models = {}

    # -----------------------------------------
    # 3. Model training and evaluation
    # -----------------------------------------

    for name, regressor in models.items():

        print("\n" + "-" * 65)

        print(f"Training: {name}")

        pipeline = build_model_pipeline(
            regressor
        )

        # Cross-validation on development data
        cv_scores = -cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="neg_mean_absolute_error",
            n_jobs=1,
            error_score="raise",
        )

        print(
            "Fold MAE:",
            cv_scores.round(4)
        )

        print(
            f"Mean CV MAE: {cv_scores.mean():.4f}"
        )

        print(
            f"CV standard deviation: "
            f"{cv_scores.std(ddof=1):.4f}"
        )

        # Fit on complete development partition
        pipeline.fit(
            X_train,
            y_train
        )

        # Predict validation partition
        predictions = pipeline.predict(
            X_val
        )

        metrics = calculate_metrics(
            y_val,
            predictions
        )

        print(
            f"Validation MAE: {metrics['mae']:.4f}"
        )

        print(
            f"Validation RMSE: {metrics['rmse']:.4f}"
        )

        print(
            f"Validation R2: {metrics['r2']:.4f}"
        )

        results.append({
            "model": name,

            "cv_mae_mean": float(
                cv_scores.mean()
            ),

            "cv_mae_std": float(
                cv_scores.std(ddof=1)
            ),

            "validation_mae": metrics["mae"],

            "validation_rmse": metrics["rmse"],

            "validation_r2": metrics["r2"],
        })

        fitted_models[name] = pipeline

    # -----------------------------------------
    # 4. Model comparison
    # -----------------------------------------

    comparison = pd.DataFrame(results)

    baseline = comparison.loc[
        comparison["model"] == BASELINE_NAME
    ].iloc[0]

    baseline_cv_mae = baseline["cv_mae_mean"]

    baseline_val_mae = baseline["validation_mae"]

    comparison["cv_improvement_pct"] = (
        comparison["cv_mae_mean"].apply(
            lambda mae: calculate_improvement(
                baseline_cv_mae,
                mae,
            )
        )
    )

    comparison["validation_improvement_pct"] = (
        comparison["validation_mae"].apply(
            lambda mae: calculate_improvement(
                baseline_val_mae,
                mae,
            )
        )
    )

    comparison = comparison.sort_values(
        "cv_mae_mean"
    ).reset_index(drop=True)

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)

    print(
        comparison.round(4).to_string(
            index=False
        )
    )

    # -----------------------------------------
    # 5. Select best candidate using CV MAE
    # -----------------------------------------

    candidates = comparison[
        comparison["model"] != BASELINE_NAME
    ]

    best = candidates.iloc[0]

    best_name = str(best["model"])

    required_mae = baseline_val_mae * 0.70

    meets_threshold = bool(
        best["validation_mae"] <= required_mae
    )

    print("\nBest model:", best_name)

    print(
        f"Best CV MAE: "
        f"{best['cv_mae_mean']:.4f} minutes"
    )

    print(
        f"Best validation MAE: "
        f"{best['validation_mae']:.4f} minutes"
    )

    print(
        f"Validation improvement: "
        f"{best['validation_improvement_pct']:.2f}%"
    )

    print(
        f"Required validation MAE: "
        f"{required_mae:.4f} minutes or lower"
    )

    print(
        "30% validation improvement achieved:",
        meets_threshold
    )

    # -----------------------------------------
    # 6. Save development reports
    # -----------------------------------------

    comparison.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False,
    )

    summary = {
        "selected_model": best_name,

        "selection_metric": "mean_cross_validation_mae",

        "random_state": RANDOM_STATE,

        "development_rows": len(X_train),

        "validation_rows": len(X_val),

        "cv_folds": N_SPLITS,

        "baseline_cv_mae": float(
            baseline_cv_mae
        ),

        "baseline_validation_mae": float(
            baseline_val_mae
        ),

        "best_cv_mae": float(
            best["cv_mae_mean"]
        ),

        "best_validation_mae": float(
            best["validation_mae"]
        ),

        "cv_improvement_pct": float(
            best["cv_improvement_pct"]
        ),

        "validation_improvement_pct": float(
            best["validation_improvement_pct"]
        ),

        "meets_30_percent_validation_threshold": (
            meets_threshold
        ),

        "notes": (
            "Development-stage results. "
            "The validation split was previously explored. "
            "Hidden test labels are unavailable."
        ),
    }

    with open(
        REPORT_DIR / "evaluation_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=4
        )

    # -----------------------------------------
    # 7. Save best development model
    # -----------------------------------------

    joblib.dump(
        fitted_models[best_name],

        MODEL_DIR / "development_model.joblib",
    )

    print("\nSaved development artifacts:")

    print(" - reports/model_comparison.csv")

    print(" - reports/evaluation_metrics.json")

    print(" - models/development_model.joblib")

    print("\n" + "=" * 65)

    print("MODEL TRAINING COMPLETED")

    print("=" * 65)


if __name__ == "__main__":
    main()