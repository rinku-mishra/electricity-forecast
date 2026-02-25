"""
electricity_forecast.models.statistical
=========================================
Statistical baseline forecasting models for electricity time series.

Models
------
``ElectricityForecaster``
    Wraps the ENTSO-E client and exposes three baseline forecast methods:

    * ``"moving_average"`` – weighted recent average + trend extrapolation.
    * ``"linear"``         – ordinary least-squares trend extrapolation.
    * ``"exponential"``    – single exponential smoothing.
    * ``"timegpt"``        – delegates to the Nixtla TimeGPT API if the
      ``nixtlats`` package and ``TIMEGPT_API_KEY`` env var are present.

    All methods return a ``pd.DataFrame`` with columns
    ``forecast``, ``upper_bound``, ``lower_bound`` (95 % CI).

Usage
-----
>>> from electricity_forecast.models import ElectricityForecaster
>>> fc = ElectricityForecaster()
>>> prices = fc.fetch_day_ahead_prices("FR")   # fetches & caches in self.data
>>> result = fc.simple_forecast(prices, periods=48, method="moving_average")
>>> print(result.head())
"""

from __future__ import annotations

import logging
import os
from datetime import timedelta
from typing import Optional, Union

import numpy as np
import pandas as pd

from electricity_forecast.config import (
    CONFIDENCE_Z_95,
    DEFAULT_COUNTRY,
    DEFAULT_FORECAST_PERIODS,
    DEFAULT_TIMEZONE,
)
from electricity_forecast.data import EntsoeDataExplorer

logger = logging.getLogger(__name__)


class ElectricityForecaster:
    """
    High-level forecaster that combines ENTSO-E data fetching with
    statistical baseline forecast methods.

    Parameters
    ----------
    api_token : str | None
        ENTSO-E personal API token.  Falls back to the ``ENTSOE_API_TOKEN``
        environment variable when ``None``.

    Attributes
    ----------
    data : dict[str, pd.Series | pd.DataFrame]
        In-memory cache of fetched series, keyed as ``"<CC>_prices"``
        or ``"<CC>_load"``.
    """

    def __init__(self, api_token: Optional[str] = None) -> None:
        token = api_token or os.getenv("ENTSOE_API_TOKEN")
        if not token:
            raise ValueError(
                "ENTSO-E API token required.\n"
                "Set ENTSOE_API_TOKEN in your environment or .env file."
            )
        self._explorer = EntsoeDataExplorer(api_token=token)
        # Public data cache: keys are "<COUNTRY_CODE>_prices", "<CC>_load", etc.
        self.data: dict[str, Union[pd.Series, pd.DataFrame]] = {}

    # ------------------------------------------------------------------
    # Data fetching (thin wrappers around EntsoeDataExplorer)
    # ------------------------------------------------------------------

    def fetch_day_ahead_prices(
        self,
        country_code: str = DEFAULT_COUNTRY,
        start: Optional[pd.Timestamp] = None,
        end: Optional[pd.Timestamp] = None,
    ) -> Optional[pd.Series]:
        """
        Fetch day-ahead prices and cache the raw series.

        Parameters
        ----------
        country_code : str
            Two-letter area code.
        start, end : pd.Timestamp | None
            Query window; defaults to 7 days ago → 8 days ago (one day).

        Returns
        -------
        pd.Series | None
            Raw hourly price series, or ``None`` on failure.
        """
        if end is None:
            end = pd.Timestamp.now(tz=DEFAULT_TIMEZONE) - timedelta(days=1)
        if start is None:
            start = end - timedelta(days=7)

        result = self._explorer.fetch_day_ahead_prices(
            country_code, start=start, end=end, include_raw=True
        )
        if result.success and result.raw is not None:
            series = result.raw if isinstance(result.raw, pd.Series) else result.raw.iloc[:, 0]
            self.data[f"{country_code}_prices"] = series
            logger.info("Fetched %d price points for %s", len(series), country_code)
            return series
        logger.warning("Failed to fetch prices for %s: %s", country_code, result.error)
        return None

    def fetch_load_forecast(
        self,
        country_code: str = DEFAULT_COUNTRY,
        start: Optional[pd.Timestamp] = None,
        end: Optional[pd.Timestamp] = None,
    ) -> Optional[pd.Series]:
        """
        Fetch load forecast via the raw ENTSO-E client and cache it.

        Parameters
        ----------
        country_code : str
            Two-letter area code.
        start, end : pd.Timestamp | None
            Query window; defaults to last 7 days.

        Returns
        -------
        pd.Series | None
        """
        if end is None:
            end = pd.Timestamp.now(tz=DEFAULT_TIMEZONE) - timedelta(days=1)
        if start is None:
            start = end - timedelta(days=7)

        # Convert timestamps
        from electricity_forecast.data.entsoe_client import _ensure_tz
        start_ts = _ensure_tz(start)
        end_ts = _ensure_tz(end)

        try:
            load = self._explorer._client.query_load_forecast(  # type: ignore[attr-defined]
                country_code, start=start_ts, end=end_ts
            )
            if load is not None and len(load) > 0:
                series = load if isinstance(load, pd.Series) else load.iloc[:, 0]
                self.data[f"{country_code}_load"] = series
                logger.info("Fetched %d load points for %s", len(series), country_code)
                return series
        except Exception as exc:
            logger.warning("Failed to fetch load for %s: %s", country_code, exc)
        return None

    # ------------------------------------------------------------------
    # Forecasting
    # ------------------------------------------------------------------

    def simple_forecast(
        self,
        series: Union[pd.Series, pd.DataFrame],
        periods: int = DEFAULT_FORECAST_PERIODS,
        method: str = "moving_average",
    ) -> Optional[pd.DataFrame]:
        """
        Generate a baseline forecast using statistical methods.

        Parameters
        ----------
        series : pd.Series | pd.DataFrame
            Historical data with a ``DatetimeIndex``.  DataFrames are
            reduced to their first numeric column automatically.
        periods : int
            Number of hourly periods to forecast ahead (default: 48).
        method : str
            One of ``"moving_average"``, ``"linear"``, ``"exponential"``,
            or ``"timegpt"`` (requires nixtlats + TIMEGPT_API_KEY).

        Returns
        -------
        pd.DataFrame | None
            DataFrame with ``forecast``, ``upper_bound``, ``lower_bound``
            columns, or ``None`` if insufficient data.
        """
        if method == "timegpt":
            return self._timegpt_forecast(series, periods=periods)

        # Normalise to a 1-D numeric Series
        series = _to_series(series)
        if series is None or len(series) < 2:
            logger.warning("Not enough data for forecasting (need >= 2 points).")
            return None

        # ----------------------------------------------------------------
        # Compute last_value and trend
        # ----------------------------------------------------------------
        if method == "moving_average":
            window = min(24, max(2, len(series) // 2))
            last_value = series.iloc[-window:].mean()
            # Trend as delta-per-period over the most recent window
            if len(series) >= window * 2:
                trend = (series.iloc[-window:].mean() - series.iloc[-window * 2: -window].mean()) / window
            else:
                trend = 0.0

        elif method == "linear":
            x = np.arange(len(series), dtype=float)
            coeffs = np.polyfit(x, series.values, 1)
            last_value = float(np.polyval(coeffs, len(series) - 1))
            trend = float(coeffs[0])

        elif method == "exponential":
            alpha = 0.3
            smoothed = series.astype(float).copy()
            for i in range(1, len(smoothed)):
                smoothed.iloc[i] = alpha * series.iloc[i] + (1 - alpha) * smoothed.iloc[i - 1]
            last_value = float(smoothed.iloc[-1])
            window_back = min(24, len(smoothed))
            trend = float(smoothed.iloc[-1] - smoothed.iloc[-window_back:].mean()) if len(smoothed) >= 2 else 0.0

        else:
            raise ValueError(
                f"Unknown method '{method}'. "
                "Choose from: 'moving_average', 'linear', 'exponential', 'timegpt'."
            )

        # ----------------------------------------------------------------
        # Build forecast index and values
        # ----------------------------------------------------------------
        freq = pd.tseries.frequencies.to_offset("h") or pd.tseries.frequencies.to_offset("H")
        last_ts = series.index[-1]
        forecast_index = pd.date_range(
            start=last_ts + pd.Timedelta(hours=1),
            periods=periods,
            freq="h",
            tz=last_ts.tz if hasattr(last_ts, "tz") else None,
        )

        # Add a mild hourly seasonal factor (sin wave over 24-hour cycle)
        forecast_values: list[float] = []
        for i, ts in enumerate(forecast_index):
            hour_of_day = ts.hour if hasattr(ts, "hour") else 0
            seasonal = 1.0 + 0.1 * np.sin(2 * np.pi * hour_of_day / 24)
            forecast_values.append(float(last_value + trend * (i + 1) * seasonal))

        forecast_series = pd.Series(forecast_values, index=forecast_index)

        # 95 % confidence interval based on historical standard deviation
        std_dev = float(series.std())
        return pd.DataFrame({
            "forecast": forecast_series,
            "upper_bound": forecast_series + CONFIDENCE_Z_95 * std_dev,
            "lower_bound": forecast_series - CONFIDENCE_Z_95 * std_dev,
        })

    # ------------------------------------------------------------------
    # Statistics
    # ------------------------------------------------------------------

    def generate_statistics(self, country_code: str = DEFAULT_COUNTRY) -> dict:
        """
        Compute and return descriptive statistics for all cached data.

        Parameters
        ----------
        country_code : str

        Returns
        -------
        dict
            Nested dict: ``{data_type: {stat: value}}``.
        """
        stats: dict = {}

        for suffix in ("prices", "load"):
            key = f"{country_code}_{suffix}"
            if key not in self.data or self.data[key] is None:
                continue
            raw = self.data[key]
            series = raw if isinstance(raw, pd.Series) else raw.iloc[:, 0]
            clean = pd.to_numeric(series, errors="coerce").dropna()
            if len(clean) == 0:
                continue
            stats[suffix.capitalize()] = {
                "Mean": float(clean.mean()),
                "Std": float(clean.std()),
                "Min": float(clean.min()),
                "Max": float(clean.max()),
                "Median": float(clean.median()),
            }
        return stats

    # ------------------------------------------------------------------
    # TimeGPT integration (optional)
    # ------------------------------------------------------------------

    def _timegpt_forecast(
        self,
        series: Union[pd.Series, pd.DataFrame],
        periods: int = DEFAULT_FORECAST_PERIODS,
    ) -> Optional[pd.DataFrame]:
        """
        Delegate forecasting to the Nixtla TimeGPT API.

        Requires:
        * ``pip install nixtlats``
        * ``TIMEGPT_API_KEY`` environment variable

        Falls back to ``None`` gracefully when either is unavailable.
        """
        series = _to_series(series)
        if series is None or len(series) < 2:
            logger.warning("Not enough data for TimeGPT forecasting.")
            return None

        series = pd.to_numeric(series, errors="coerce").dropna()

        try:
            from nixtlats import NixtlaClient  # type: ignore[import]
        except ImportError:
            logger.warning("TimeGPT not available. Install with: pip install nixtlats")
            return None

        token = os.getenv("TIMEGPT_API_KEY")
        if not token:
            logger.warning("TIMEGPT_API_KEY not set; skipping TimeGPT forecast.")
            return None

        try:
            df = series.reset_index()
            df.columns = ["ds", "y"]
            df["unique_id"] = "forecast"
            df = df[["unique_id", "ds", "y"]]

            client = NixtlaClient(api_key=token)
            fc_df = client.forecast(df=df, h=periods, level=[95])

            fc_df = fc_df.set_index("ds")
            return pd.DataFrame({
                "forecast": fc_df["TimeGPT"],
                "upper_bound": fc_df.get("TimeGPT-hi-95", fc_df["TimeGPT"]),
                "lower_bound": fc_df.get("TimeGPT-lo-95", fc_df["TimeGPT"]),
            })
        except Exception as exc:
            logger.warning("TimeGPT forecast failed: %s", exc)
            return None


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _to_series(data: Union[pd.Series, pd.DataFrame]) -> Optional[pd.Series]:
    """
    Normalise *data* to a 1-D numeric ``pd.Series``.

    Returns ``None`` if no numeric column is found or the input type is
    not supported.
    """
    if isinstance(data, pd.Series):
        return data
    if isinstance(data, pd.DataFrame):
        if len(data.columns) == 1:
            return data.iloc[:, 0]
        # Find first numeric column
        for col in data.columns:
            if pd.api.types.is_numeric_dtype(data[col]):
                return data[col]
        return data.iloc[:, 0]  # fallback: use first column anyway
    logger.error("Expected pd.Series or pd.DataFrame, got %s", type(data))
    return None
