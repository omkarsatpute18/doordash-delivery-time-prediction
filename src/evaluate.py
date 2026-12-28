import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


def calculate_metrics(y_true, y_pred):
    """
    Calculate regression evaluation metrics.
    """

    return {
        "mae": float(
            mean_absolute_error(y_true, y_pred)
        ),

        "rmse": float(
            np.sqrt(
                mean_squared_error(y_true, y_pred)
            )
        ),

        "r2": float(
            r2_score(y_true, y_pred)
        ),
    }


def calculate_improvement(
    baseline_mae,
    model_mae,
):
    """
    Calculate percentage reduction in MAE
    compared with the baseline.
    """

    if baseline_mae <= 0:

        raise ValueError(
            "Baseline MAE must be greater than zero."
        )

    return (
        (baseline_mae - model_mae)
        / baseline_mae
    ) * 100