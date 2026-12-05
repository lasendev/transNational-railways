"""Reusable feature engineering and preprocessing for the TNR incident model."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


COUNT_FEATURES = (
    "on_train_bookings",
    "on_train_forecast",
    "off_train_bookings",
    "off_train_forecast",
)

NUMERIC_FEATURES = [
    "dwell_time",
    "dwell_missing",
    "on_train_bookings",
    "on_train_forecast",
    "off_train_bookings",
    "off_train_forecast",
    "temp",
    "feels_like",
    "temp_min",
    "temp_max",
    "pressure",
    "humidity",
    "wind_speed",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "year",
    "location_hour",
    "train_service",
    "total_bookings",
    "booking_pressure",
]

CATEGORICAL_FEATURES = [
    "origin",
    "dest",
    "location",
    "weather_main",
    "month",
    "day",
    "location_part_of_day",
    "origin_part_of_day",
    "dest_part_of_day",
    "train_route_id",
]


class FeatureBuilder(BaseEstimator, TransformerMixin):
    """Create booking pressure and preserve missing measurements for imputation."""

    def fit(self, X, y=None):
        return self

    @staticmethod
    def _numeric_column(frame: pd.DataFrame, name: str) -> pd.Series:
        if name not in frame.columns:
            return pd.Series(np.nan, index=frame.index, dtype="float64")
        return pd.to_numeric(frame[name], errors="coerce")

    def transform(self, X):
        out = pd.DataFrame(X).copy()

        for name in COUNT_FEATURES:
            if name in out:
                out[name] = self._numeric_column(out, name).fillna(0)

        dwell_time = self._numeric_column(out, "dwell_time")
        out["dwell_missing"] = dwell_time.isna().astype("int8")

        on_bookings = self._numeric_column(out, "on_train_bookings")
        off_bookings = self._numeric_column(out, "off_train_bookings")
        on_forecast = self._numeric_column(out, "on_train_forecast")
        off_forecast = self._numeric_column(out, "off_train_forecast")
        out["total_bookings"] = on_bookings + off_bookings
        total_forecast = on_forecast + off_forecast
        out["booking_pressure"] = out["total_bookings"] / (
            total_forecast.abs() + 1.0
        )
        return out


def make_preprocessor():
    """Build fold-fitted numeric imputation, scaling, and categorical encoding."""
    numeric_pipeline = Pipeline(
        [
            (
                "imputer",
                SimpleImputer(strategy="median", keep_empty_features=True),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="ignore",
                    min_frequency=20,
                    sparse_output=True,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("numeric", numeric_pipeline, NUMERIC_FEATURES),
            ("categorical", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def make_pipeline(estimator):
    """Create a leakage-safe estimator pipeline for model fitting and CV."""
    return Pipeline(
        [
            ("features", FeatureBuilder()),
            ("preprocess", make_preprocessor()),
            ("variance", VarianceThreshold(threshold=1e-5)),
            ("model", estimator),
        ]
    )
