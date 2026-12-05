import numpy as np
import pandas as pd

from tnr_pipeline import FeatureBuilder


def test_missing_counts_are_zero_filled_without_changing_measurement_missingness():
    source = pd.DataFrame(
        {
            "on_train_bookings": [np.nan, 4.0],
            "off_train_bookings": [2.0, 1.0],
            "on_train_forecast": [np.nan, 5.0],
            "off_train_forecast": [3.0, 2.0],
            "dwell_time": [np.nan, 6.0],
            "temp": [np.nan, 12.0],
        }
    )

    transformed = FeatureBuilder().fit_transform(source)

    assert transformed.loc[0, "on_train_bookings"] == 0
    assert transformed.loc[0, "dwell_missing"] == 1
    assert pd.isna(transformed.loc[0, "dwell_time"])
    assert pd.isna(transformed.loc[0, "temp"])


def test_booking_pressure_is_engineered_from_bookings_and_forecasts():
    source = pd.DataFrame(
        {
            "on_train_bookings": [6.0],
            "off_train_bookings": [4.0],
            "on_train_forecast": [5.0],
            "off_train_forecast": [5.0],
            "dwell_time": [3.0],
        }
    )

    transformed = FeatureBuilder().fit_transform(source)

    assert transformed.loc[0, "total_bookings"] == 10
    assert transformed.loc[0, "booking_pressure"] == 10 / 11


def test_feature_builder_handles_absent_optional_columns():
    transformed = FeatureBuilder().fit_transform(pd.DataFrame(index=[0, 1]))

    assert transformed.shape[0] == 2
    assert transformed["dwell_missing"].eq(1).all()
    assert transformed["total_bookings"].isna().all()
