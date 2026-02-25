"""
electricity_forecast.models.linear_regression
===============================================
Linear-regression forecaster with time-series feature engineering.

Model description
-----------------
Features constructed for each hourly observation:

* ``trend``     – integer time index (0, 1, 2, …)
* ``hour_sin``  – sin(2π * hour / 24)  } cyclic encoding of
* ``hour_cos``  – cos(2π * hour / 24)  } the hour-of-day
* ``dow``       – day-of-week (0 = Monday … 6 = Sunday)
* ``lag_24``    – value 24 h ago (same hour, previous day)
* ``lag_168``   – value 168 h ago (same hour, previous week)

Confidence intervals use the RMSE on the training set as a proxy for
forecast uncertainty, scaled by the standard normal z-score.

Usage (library)
---------------
>>> from electricity_forecast.models import LinearRegressionForecaster
>>> model = LinearRegressionForecaster()
>>> model.fit(price_series)         # pd.Series with DatetimeIndex
>>> fc = model.forecast_df(48)      # DataFrame: forecast, lower, upper
>>> print(fc.head())

Usage (CLI)
-----------
This module has no CLI entry point; use the dashboard or
``scripts/compare_models.py`` instead.
"""

from __future__ import annotations

import logging
from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

from electricity_forecast.config import (
    CONFIDENCE_Z_90,
    CONFIDENCE_Z_95,
    DEFAULT_TIMEZONE,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature engineering helpers
# ---------------------------------------------------------------------------


def build_features(
    series: pd.Series,
    lag_hours: Sequence[int] = (24, 168),
) -> Tuple[Optional[pd.DataFrame], Optional[pd.Series], Optional[pd.DatetimeIndex]]:
    """
    Build a feature matrix from a univariate time series.

    Parameters
    ----------
    series : pd.Series
        Historical data with a ``DatetimeIndex``.
    lag_hours : sequence of int
        Lag offsets (hours) to include as features.  Only lags smaller than
        ``len(series)`` are added.

    Returns
    -------
    X : pd.DataFrame | None
        Feature matrix (after dropping NaN rows from lags).
    y : pd.Series | None
        Target values aligned with *X*.
    index : pd.DatetimeIndex | None
        Timestamps corresponding to *X* / *y* rows.

    Returns ``(None, None, None)`` if fewer than 2 valid rows remain.
    """
    # Normalise to numeric, tz-aware DatetimeIndex
    s = pd.to_numeric(series, errors="coerce").dropna()
    s = _ensure_datetime_index(s)

    if len(s) < 2:
        return None, None, None

    t = np.arange(len(s), dtype=float)
    hour = s.index.hour
    dow = s.index.dayofweek

    out = pd.DataFrame(
        {
            "trend": t,
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "dow": dow.astype(float),
        },
        index=s.index,
    )

    for lag in lag_hours:
        if lag < len(s):
            out[f"lag_{lag}"] = s.shift(lag)

    out["y"] = s
    out = out.dropna()

    if len(out) == 0:
        return None, None, None

    y = out["y"]
    X = out.drop(columns=["y"])
    return X, y, X.index  # type: ignore[return-value]


def build_future_features(
    last_ts: pd.Timestamp,
    n_periods: int,
    lag_hours: Sequence[int] = (24, 168),
    last_values: Optional[pd.Series] = None,
) -> pd.DataFrame:
    """
    Build a feature matrix for *n_periods* future hourly steps.

    The ``trend`` column is populated with zeros (the caller must offset
    it using ``LinearRegressionForecaster.last_trend_`` before prediction).

    Parameters
    ----------
    last_ts : pd.Timestamp
        Final timestamp in the training history.
    n_periods : int
        Number of future hours to generate.
    lag_hours : sequence of int
        Must match those used during training.
    last_values : pd.Series | None
        Full training history; used to look up exact lag values where
        available.  Missing lags are filled with the last observed value.

    Returns
    -------
    pd.DataFrame
    """
    last_ts = _ensure_tz(last_ts)
    future_index = pd.date_range(
        start=last_ts + pd.Timedelta(hours=1),
        periods=n_periods,
        freq="h",
        tz=last_ts.tz,
    )

    hour = future_index.hour
    dow = future_index.dayofweek
    out = pd.DataFrame(
        {
            "trend": np.zeros(n_periods, dtype=float),   # caller offsets this
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
            "dow": dow.astype(float),
        },
        index=future_index,
    )

    for lag in lag_hours:
        out[f"lag_{lag}"] = np.nan
        if last_values is not None and len(last_values) >= 1:
            hist = last_values.sort_index()
            fallback = float(hist.iloc[-1])
            for i in range(n_periods):
                ts_lag = future_index[i] - pd.Timedelta(hours=lag)
                if ts_lag in hist.index:
                    out.iat[i, out.columns.get_loc(f"lag_{lag}")] = float(hist.loc[ts_lag])
            # Fill any remaining NaN with the last observed value
            out[f"lag_{lag}"] = out[f"lag_{lag}"].fillna(fallback)

    return out


# ---------------------------------------------------------------------------
# Forecaster class
# ---------------------------------------------------------------------------


class LinearRegressionForecaster:
    """
    Sklearn ``LinearRegression`` wrapped for hourly electricity time series.

    Parameters
    ----------
    lag_hours : tuple[int, ...]
        Lag offsets (hours) to include in the feature matrix.
        Defaults to ``(24, 168)`` (day-ago and week-ago lags).

    Attributes
    ----------
    model : LinearRegression
        The fitted sklearn model.
    feature_names_ : list[str] | None
        Column names used during training (set after ``fit``).
    last_trend_ : float | None
        Trend value at the end of training, used to continue the trend.
    last_index_ : pd.Timestamp | None
        Last timestamp in the training set.
    last_values_ : pd.Series | None
        Full training series, retained for lag look-up during prediction.
    residual_std_ : float | None
        RMSE on the training set; used as the CI width proxy.
    """

    def __init__(self, lag_hours: Sequence[int] = (24, 168)) -> None:
        self.lag_hours = tuple(lag_hours)
        self.model = LinearRegression()
        self.feature_names_: Optional[list[str]] = None
        self.last_trend_: Optional[float] = None
        self.last_index_: Optional[pd.Timestamp] = None
        self.last_values_: Optional[pd.Series] = None
        self.residual_std_: Optional[float] = None

    def fit(self, series: pd.Series) -> "LinearRegressionForecaster":
        """
        Fit the model on *series*.

        Parameters
        ----------
        series : pd.Series
            Historical data with a ``DatetimeIndex``.

        Returns
        -------
        self

        Raises
        ------
        ValueError
            If fewer than 10 valid rows remain after feature engineering.
        """
        X, y, idx = build_features(series, lag_hours=self.lag_hours)
        if X is None or y is None or len(X) < 10:
            raise ValueError(
                "Not enough data to build features. "
                "Need at least 10 rows after applying lags "
                f"(got {0 if X is None else len(X)})."
            )

        self.feature_names_ = list(X.columns)
        self.model.fit(X, y)
        self.last_trend_ = float(X["trend"].iloc[-1])
        self.last_index_ = idx[-1]  # type: ignore[index]

        # Cache the full series (tz-aware) for lag look-up at predict time
        self.last_values_ = _ensure_datetime_index(series.copy())
        if self.last_values_.index.tz is None:
            self.last_values_.index = self.last_values_.index.tz_localize(
                DEFAULT_TIMEZONE, ambiguous="infer"
            )
        self.last_values_ = self.last_values_.sort_index()

        train_pred = self.model.predict(X)
        self.residual_std_ = float(np.sqrt(mean_squared_error(y, train_pred)))
        logger.info(
            "LinearRegressionForecaster fitted on %d points; train RMSE = %.2f",
            len(X),
            self.residual_std_,
        )
        return self

    def predict(
        self,
        n_periods: int,
        return_std: bool = False,
    ) -> "pd.Series | Tuple[pd.Series, pd.Series]":
        """
        Predict the next *n_periods* hourly values.

        Parameters
        ----------
        n_periods : int
            Number of future hours.
        return_std : bool
            If ``True``, also return a Series of constant RMSE values.

        Returns
        -------
        pd.Series
            Point forecast, or ``(forecast, std)`` when *return_std* is True.
        """
        if self.last_index_ is None or self.last_values_ is None or self.feature_names_ is None:
            raise ValueError("Model has not been fitted. Call .fit(series) first.")

        X_fut = build_future_features(
            self.last_index_, n_periods,
            lag_hours=self.lag_hours,
            last_values=self.last_values_,
        )
        # Ensure column order matches training
        X_fut = X_fut[self.feature_names_]
        # Continue trend from last training value
        X_fut["trend"] = self.last_trend_ + 1 + np.arange(n_periods, dtype=float)
        # Fill any remaining NaN (shouldn't happen, but defensive)
        fallback = float(self.last_values_.iloc[-1])
        for col in X_fut.columns:
            if X_fut[col].isna().any():
                X_fut[col] = X_fut[col].fillna(fallback)

        pred = self.model.predict(X_fut)
        forecast_series = pd.Series(pred, index=X_fut.index)

        if return_std:
            std_series = pd.Series(
                self.residual_std_ or 0.0,
                index=X_fut.index,
            )
            return forecast_series, std_series
        return forecast_series

    def forecast_df(
        self,
        n_periods: int,
        confidence: float = 0.95,
    ) -> pd.DataFrame:
        """
        Return a ``DataFrame`` with ``forecast``, ``lower_bound``, ``upper_bound``.

        Parameters
        ----------
        n_periods : int
            Number of future hours to forecast.
        confidence : float
            Confidence level for the interval (0.90 or 0.95).

        Returns
        -------
        pd.DataFrame
        """
        f, std = self.predict(n_periods, return_std=True)  # type: ignore[misc]
        z = CONFIDENCE_Z_95 if confidence >= 0.95 else CONFIDENCE_Z_90
        return pd.DataFrame({
            "forecast": f,
            "lower_bound": f - z * std,
            "upper_bound": f + z * std,
        })


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _ensure_datetime_index(series: pd.Series) -> pd.Series:
    """Ensure the index of *series* is a ``DatetimeIndex``."""
    if not isinstance(series.index, pd.DatetimeIndex):
        series = series.copy()
        series.index = pd.to_datetime(series.index)
    return series


def _ensure_tz(ts: pd.Timestamp, tz: str = DEFAULT_TIMEZONE) -> pd.Timestamp:
    """Return *ts* as a tz-aware Timestamp in *tz*."""
    if ts.tz is None:
        return ts.tz_localize(tz, ambiguous="infer")
    return ts.tz_convert(tz)
