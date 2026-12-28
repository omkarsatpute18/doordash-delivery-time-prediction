import numpy as np
import pandas as pd
import pytest

from src.predict import (

    create_predictions_dataframe,

    validate_predictions,

    save_predictions,
)


@pytest.fixture
def test_orders():

    return pd.DataFrame({

        "order_id": [
            700003,
            700001,
            700005,
        ]
    })


def test_submission_creation(test_orders):

    result = create_predictions_dataframe(

        test_orders,

        [25.5, 32.1, 40.6],
    )

    assert result.shape == (3, 2)

    assert result.columns.tolist() == [

        "order_id",

        "predicted_minutes",
    ]

    assert result["order_id"].tolist() == [

        700003,

        700001,

        700005,
    ]


def test_incorrect_prediction_count(test_orders):

    with pytest.raises(ValueError):

        create_predictions_dataframe(

            test_orders,

            [25.5, 32.1],
        )


@pytest.mark.parametrize(

    "invalid_value",

    [
        np.nan,
        np.inf,
        0,
        -5,
    ],
)
def test_invalid_prediction_values(
    test_orders,
    invalid_value,
):

    with pytest.raises(ValueError):

        create_predictions_dataframe(

            test_orders,

            [25.5, invalid_value, 40.6],
        )


def test_invalid_submission_columns(test_orders):

    submission = pd.DataFrame({

        "order_id": test_orders["order_id"],

        "incorrect_column": [
            25.5, 32.1, 40.6
        ],
    })

    with pytest.raises(ValueError):

        validate_predictions(

            submission,

            test_orders["order_id"],
        )


def test_duplicate_order_ids(test_orders):

    submission = create_predictions_dataframe(

        test_orders,

        [25.5, 32.1, 40.6],
    )

    submission.loc[1, "order_id"] = (

        submission.loc[0, "order_id"]
    )

    with pytest.raises(ValueError):

        validate_predictions(

            submission,

            test_orders["order_id"],
        )


def test_incorrect_order_id_sequence(test_orders):

    submission = create_predictions_dataframe(

        test_orders,

        [25.5, 32.1, 40.6],
    )

    submission = submission.sort_values(

        "order_id"
    )

    with pytest.raises(ValueError):

        validate_predictions(

            submission,

            test_orders["order_id"],
        )


def test_csv_roundtrip(
    test_orders,
    tmp_path,
):

    submission = create_predictions_dataframe(

        test_orders,

        [25.5, 32.1, 40.6],
    )

    output_path = (

        tmp_path / "predictions.csv"
    )

    saved = save_predictions(

        submission,

        output_path,

        test_orders["order_id"],
    )

    assert output_path.exists()

    assert saved.shape == (3, 2)

    np.testing.assert_allclose(

        saved["predicted_minutes"],

        submission["predicted_minutes"],
    )