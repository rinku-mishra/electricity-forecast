"""
electricity_forecast.models.linear_regression
===============================================
Linear-regression forecaster with time-series feature engineering.

Model description
-----------------
Features constructed for each hourly observation:

* ``trend``          – integer time index (0, 1, 2, …); optional, off by
  default because a linear trend fitted on weeks of data extrapolates badly
* ``hour_sin``       – sin(2π * hour / 24)  } cyclic encoding of
* ``hour_cos``       – cos(2π * hour / 24)  } the hour-of-day
* ``dow_1`` … ``dow_6`` – one-hot day-of-week (Monday is the reference)
* ``lag_24``         – value 24 h earlier (same hour, previous day)
* ``lag_168``        – value 168 h earlier (same hour, previous week)
* exogenous columns  – optional, e.g. reservoir filling or temperature

Multi-step forecasts are **recursive**: when a lag points inside the
forecast horizon (e.g. ``lag_24`` for hours 25–48) the model's own earlier
prediction is used, never a placeholder.

Uncertainty
-----------
``residual_std_`` is the in-sample RMSE.  It is flat across the horizon and
understates real forecast error, so the intervals from :meth:`forecast_df`
are optimistic.  For honest intervals use out-of-sample errors per lead hour
from :mod:`electricity_forecast.backtest`.

Usage (library)
---------------
>>> from electricity_forecast.models import LinearRegressionForecaster
>>> model = LinearRegressionForecaster()
>>> model.fit(price_series)         # pd.Series with DatetimeIndex
>>> fc = model.forecast_df(24)      # DataFrame: forecast, lower, upper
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

_DOW_COLUMNS = [f"dow_{d}" for d in range(1, 7)]


# ---------------------------------------------------------------------------
# Feature engineering helpers
# ---------------------------------------------------------------------------


def calendar_features(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hour-of-day (cyclic) and day-of-week (one-hot) features for *index*."""
    hour = np.asarray(index.hour)
    dow = np.asarray(index.dayofweek)
    out = pd.DataFrame(
        {
            "hour_sin": np.sin(2 * np.pi * hour / 24),
            "hour_cos": np.cos(2 * np.pi * hour / 24),
        },
        index=index,
    )
    for d, col in zip(range(1, 7), _DOW_COLUMNS):
        out[col] = (dow == d).astype(float)
    return out


def build_features(
    series: pd.Series,
    lag_hours: Sequence[int] = (24, 168),
    include_trend: bool = False,
    exog: Optional[pd.DataFrame] = None,
) -> Tuple[Optional[pd.DataFrame], Optional[pd.Series], Optional[pd.DatetimeIndex]]:
    """
    Build a feature matrix from a univariate hourly time series.

    Parameters
    ----------
    series : pd.Series
        Historical data with a ``DatetimeIndex``.
    lag_hours : sequence of int
        Lag offsets (hours).  Lags are taken by timestamp, not by row
        position, so gaps in the history give NaN (dropped) rather than a
        silently wrong value.  Only lags shorter than the series are used.
    include_trend : bool
        Add an integer ``trend`` column.
    exog : pd.DataFrame | None
        Extra features indexed like *series*; rows without exog are dropped.

    Returns
    -------
    (X, y, index), or ``(None, None, None)`` if no complete row remains.
    """
    s = pd.to_numeric(series, errors="coerce").dropna()
    s = _ensure_datetime_index(s).sort_index()
    if len(s) < 2:
        return None, None, None

    out = calendar_features(s.index)
    if include_trend:
        out.insert(0, "trend", np.arange(len(s), dtype=float))

    span = s.index[-1] - s.index[0]
    for lag in lag_hours:
        if pd.Timedelta(hours=lag) < span:
            out[f"lag_{lag}"] = s.reindex(s.index - pd.Timedelta(hours=lag)).to_numpy()

    if exog is not None:
        out = out.join(exog.reindex(s.index))

    out["y"] = s
    out = out.dropna()
    if len(out) == 0:
        return None, None, None

    y = out.pop("y")
    return out, y, out.index  # type: ignore[return-value]


# ---------------------------------------------------------------------------
# Forecaster class
# ---------------------------------------------------------------------------


class LinearRegressionForecaster:
    """
    Sklearn ``LinearRegression`` wrapped for hourly electricity time series.

    Parameters
    ----------
    lag_hours : tuple[int, ...]
        Lag offsets (hours).  Defaults to ``(24, 168)``.
    include_trend : bool
        Include a linear time-trend feature (default ``False``).

    Attributes
    ----------
    model : LinearRegression
    feature_names_ : list[str] | None
    exog_names_ : list[str]
        Exogenous columns seen in ``fit``; ``predict`` needs them too.
    last_trend_ : float | None
        Trend value at the end of training (``None`` without a trend).
    last_index_ : pd.Timestamp | None
    last_values_ : pd.Series | None
        Full training series, used for lag look-up at prediction time.
    residual_std_ : float | None
        In-sample RMSE (optimistic as a forecast-error estimate).
    """

    def __init__(self, lag_hours: Sequence[int] = (24, 168), include_trend: bool = False) -> None:
        self.lag_hours = tuple(lag_hours)
        self.include_trend = include_trend
        self.model = LinearRegression()
        self.feature_names_: Optional[list[str]] = None
        self.exog_names_: list[str] = []
        self.last_trend_: Optional[float] = None
        self.last_index_: Optional[pd.Timestamp] = None
        self.last_values_: Optional[pd.Series] = None
        self.residual_std_: Optional[float] = None

    def fit(
        self, series: pd.Series, exog: Optional[pd.DataFrame] = None
    ) -> "LinearRegressionForecaster":
        """
        Fit the model on *series* (and optional *exog* features).

        Raises
        ------
        ValueError
            If fewer than 10 complete rows remain after feature engineering.
        """
        X, y, idx = build_features(
            series, lag_hours=self.lag_hours, include_trend=self.include_trend, exog=exog
        )
        if X is None or y is None or len(X) < 10:
            raise ValueError(
                "Not enough data to build features. "
                "Need at least 10 rows after applying lags "
                f"(got {0 if X is None else len(X)})."
            )

        self.feature_names_ = list(X.columns)
        self.exog_names_ = list(exog.columns) if exog is not None else []
        self.model.fit(X, y)
        self.last_index_ = idx[-1]  # type: ignore[index]

        values = pd.to_numeric(series, errors="coerce").dropna()
        values = _ensure_datetime_index(values).sort_index()
        if values.index.tz is None:
            values.index = values.index.tz_localize(DEFAULT_TIMEZONE, ambiguous="infer")
        self.last_values_ = values
        # Trend continues from the last *series* row, not the last complete row.
        self.last_trend_ = float(len(values) - 1) if self.include_trend else None
        self.last_index_ = values.index[-1]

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
        exog: Optional[pd.DataFrame] = None,
    ) -> "pd.Series | Tuple[pd.Series, pd.Series]":
        """
        Predict the next *n_periods* hourly values recursively.

        Parameters
        ----------
        n_periods : int
            Number of future hours.
        return_std : bool
            Also return a Series holding the in-sample RMSE.
        exog : pd.DataFrame | None
            Future values of the exogenous features used in ``fit``, indexed
            by the forecast timestamps.  Missing rows are forward-filled from
            the last available value.
        """
        if self.last_index_ is None or self.last_values_ is None or self.feature_names_ is None:
            raise ValueError("Model has not been fitted. Call .fit(series) first.")
        if self.exog_names_ and exog is None:
            raise ValueError(f"Model was fitted with exogenous features {self.exog_names_}; "
                             "pass their future values via exog=.")

        last = self.last_index_
        future_index = pd.date_range(
            start=last + pd.Timedelta(hours=1), periods=n_periods, freq="h", tz=last.tz
        )
        X = calendar_features(future_index)
        if self.include_trend:
            X.insert(0, "trend", self.last_trend_ + 1 + np.arange(n_periods, dtype=float))
        if self.exog_names_:
            ex = exog[self.exog_names_]  # type: ignore[index]
            combined = ex.reindex(ex.index.union(future_index)).sort_index().ffill()
            X = X.join(combined.reindex(future_index))
            if X[self.exog_names_].isna().any().any():
                raise ValueError("Exogenous features missing for the forecast window.")

        lag_cols = [c for c in self.feature_names_ if c.startswith("lag_")]
        known: dict[pd.Timestamp, float] = {}
        hist = self.last_values_
        fallback = float(hist.iloc[-1])
        coef = pd.Series(self.model.coef_, index=self.feature_names_)
        preds = np.empty(n_periods)
        for i, ts in enumerate(future_index):
            row = X.iloc[i].copy()
            for col in lag_cols:
                t_lag = ts - pd.Timedelta(hours=int(col.split("_")[1]))
                if t_lag in known:
                    row[col] = known[t_lag]
                elif t_lag in hist.index:
                    row[col] = float(hist.loc[t_lag])
                else:
                    row[col] = fallback
            value = float(self.model.intercept_ + (row[self.feature_names_] * coef).sum())
            preds[i] = value
            known[ts] = value

        forecast_series = pd.Series(preds, index=future_index)
        if return_std:
            return forecast_series, pd.Series(self.residual_std_ or 0.0, index=future_index)
        return forecast_series

    def forecast_df(
        self,
        n_periods: int,
        confidence: float = 0.95,
        exog: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """
        Return a ``DataFrame`` with ``forecast``, ``lower_bound``, ``upper_bound``.

        The interval uses the in-sample RMSE and is therefore optimistic;
        see the module docstring.
        """
        f, std = self.predict(n_periods, return_std=True, exog=exog)  # type: ignore[misc]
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
