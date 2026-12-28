import numpy as np
import pytest

from sklearn.dummy import DummyRegressor

from src.evaluate import (
    calculate_metrics,
    calculate_improvement,
)

from src.train import create_models


def test_perfect_predictions():

    actual = [10, 20, 30]
    predicted = [10, 20, 30]

    metrics = calculate_metrics(
        actual,
        predicted,
    )

    assert metrics["mae"] == 0
    assert metrics["rmse"] == 0
    assert metrics["r2"] == 1


def test_known_regression_metrics():

    actual = [10, 20, 30]
    predicted = [12, 18, 34]

    metrics = calculate_metrics(
        actual,
        predicted,
    )

    assert metrics["mae"] == pytest.approx(
        8 / 3
    )

    assert metrics["rmse"] == pytest.approx(
        np.sqrt(8)
    )


def test_thirty_percent_improvement():

    result = calculate_improvement(
        baseline_mae=10,
        model_mae=7,
    )

    assert result == pytest.approx(30)


def test_worse_than_baseline():

    result = calculate_improvement(
        baseline_mae=10,
        model_mae=12,
    )

    assert result == pytest.approx(-20)


def test_invalid_baseline_mae():

    with pytest.raises(ValueError):

        calculate_improvement(
            baseline_mae=0,
            model_mae=3,
        )


def test_baseline_uses_training_mean():

    model = DummyRegressor(
        strategy="mean"
    )

    model.fit(
        np.zeros((3, 1)),
        [10, 20, 30],
    )

    predictions = model.predict(
        np.zeros((2, 1))
    )

    np.testing.assert_allclose(
        predictions,
        [20, 20],
    )


def test_model_registry():

    models = create_models()

    assert "MeanBaseline" in models

    assert isinstance(
        models["MeanBaseline"],
        DummyRegressor
    )

    assert len(models) >= 3