"""
electricity_forecast.data.entsoe_client
========================================
Production-grade ENTSO-E Transparency Platform API client.

Responsibilities
----------------
* Fetch day-ahead electricity prices for any supported European country.
* Normalise timestamps to ``Europe/Brussels`` (CET/CEST).
* Retry transient API failures with exponential back-off.
* Return a structured ``DataStructureInfo`` dataclass rather than raw pandas
  objects, so callers (dashboard, scripts, tests) share the same contract.

Usage (library)
---------------
>>> from electricity_forecast.data import EntsoeDataExplorer
>>> explorer = EntsoeDataExplorer()          # token read from ENTSOE_API_TOKEN
>>> info = explorer.fetch_day_ahead_prices("FR")
>>> print(info.statistics)

Usage (CLI)
-----------
    python -m electricity_forecast.data.entsoe_client --country FR -v

Environment
-----------
ENTSOE_API_TOKEN
    Required. Personal API token issued by the ENTSO-E Transparency Platform.
    Register at https://transparency.entsoe.eu/ and email
    transparency@entsoe.eu with "Restful API access" in the subject.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Optional, Union

import pandas as pd
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

from electricity_forecast.config import (
    DEFAULT_COUNTRY,
    DEFAULT_RETRY_COUNT,
    DEFAULT_RETRY_DELAY,
    DEFAULT_TIMEZONE,
    RETRYABLE_HTTP_CODES,
    SUPPORTED_COUNTRIES,
)

# Load .env at import time so that token is available even when this module
# is imported before the application bootstrap runs load_dotenv().
load_dotenv()

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------


@dataclass
class DataStructureInfo:
    """
    Immutable result object returned by every ``EntsoeDataExplorer`` fetch.

    Attributes
    ----------
    success : bool
        ``True`` if the API call succeeded and data was returned.
    country_code : str
        Upper-cased two-letter country code (e.g. ``"FR"``).
    start : pd.Timestamp
        Inclusive start of the requested window (tz-aware, CET).
    end : pd.Timestamp
        Inclusive end of the requested window (tz-aware, CET).
    data_type : str
        ``"Series"`` or ``"DataFrame"`` describing the raw pandas type.
    shape : tuple[int, ...]
        Shape of the underlying data object.
    index_name : str | None
        Name attribute of the pandas index.
    index_dtype : str
        Class name of the index (e.g. ``"DatetimeIndex"``).
    value_dtype : str
        String representation of the column dtype(s).
    frequency : str | None
        Inferred pandas frequency string (e.g. ``"h"`` for hourly).
    first_ts : pd.Timestamp | None
        First timestamp in the returned series.
    last_ts : pd.Timestamp | None
        Last timestamp in the returned series.
    count : int
        Total number of data points.
    head : pd.DataFrame
        First 10 rows as a DataFrame.
    tail : pd.DataFrame
        Last 10 rows as a DataFrame.
    statistics : dict[str, float]
        Descriptive statistics: mean, min, max, std, median.
    raw : pd.Series | pd.DataFrame | None
        The full raw pandas object, populated only when ``include_raw=True``.
    error : str | None
        Human-readable error message when ``success=False``, else ``None``.
    """

    success: bool
    country_code: str
    start: pd.Timestamp
    end: pd.Timestamp
    data_type: str
    shape: tuple[int, ...]
    index_name: Optional[str]
    index_dtype: str
    value_dtype: str
    frequency: Optional[str]
    first_ts: Optional[pd.Timestamp]
    last_ts: Optional[pd.Timestamp]
    count: int
    head: pd.DataFrame
    tail: pd.DataFrame
    statistics: dict[str, float] = field(default_factory=dict)
    raw: Optional[Union[pd.Series, pd.DataFrame]] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """
        Serialise to a plain dictionary suitable for JSON or logging.

        The ``raw``, ``head``, and ``tail`` fields are excluded because they
        contain pandas objects that are not JSON-serialisable by default.
        """
        return {
            "success": self.success,
            "country_code": self.country_code,
            "start": str(self.start),
            "end": str(self.end),
            "data_type": self.data_type,
            "shape": list(self.shape),
            "index_name": self.index_name,
            "index_dtype": self.index_dtype,
            "value_dtype": self.value_dtype,
            "frequency": self.frequency,
            "first_ts": str(self.first_ts) if self.first_ts is not None else None,
            "last_ts": str(self.last_ts) if self.last_ts is not None else None,
            "count": self.count,
            "statistics": self.statistics,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _ensure_tz(ts: Union[pd.Timestamp, datetime, str], tz: str = DEFAULT_TIMEZONE) -> pd.Timestamp:
    """
    Return *ts* as a timezone-aware ``pd.Timestamp`` in *tz*.

    If *ts* is already tz-aware it is converted; if naive it is localised.
    """
    ts = pd.Timestamp(ts)
    return ts.tz_localize(tz) if ts.tz is None else ts.tz_convert(tz)


def to_hourly(data: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
    """
    Aggregate sub-hourly data to hourly means; hourly data is returned as is.

    Since the SDAC go-live of 1 October 2025 the day-ahead market clears in
    15-minute steps, so ENTSO-E returns mixed resolution for windows that
    span that date (hourly before, 15-minute after).  Lag features and
    hour-based baselines assume one value per hour, so everything is
    normalised here.  The hourly value is the mean of the quarter-hours,
    which is how hourly reference prices are published.
    """
    if len(data) < 2:
        return data
    steps = data.index.to_series().diff().dropna()
    if (steps >= pd.Timedelta(hours=1)).all():
        return data
    # Resample in UTC so that DST transitions produce exactly one bin per hour.
    tz = data.index.tz
    utc = data.tz_convert("UTC") if tz is not None else data
    hourly = utc.resample("h").mean().dropna(how="all")
    return hourly.tz_convert(tz) if tz is not None else hourly


def _infer_freq(index: pd.Index) -> Optional[str]:
    """``pd.infer_freq`` returning a string on both pandas 2.x and 3.x+."""
    if len(index) < 3:
        return None
    try:
        with pd.option_context("future.infer_freq_returns_offset", True):
            off = pd.infer_freq(index)
    except (KeyError, pd.errors.OptionError):  # option unknown on older pandas
        off = pd.infer_freq(index)
    return getattr(off, "freqstr", off)


def _series_to_df(series: pd.Series) -> pd.DataFrame:
    """Wrap a Series in a one-column DataFrame with column name ``"value"``."""
    return series.to_frame(name="value")


def _build_error_info(
    country_code: str,
    start_ts: pd.Timestamp,
    end_ts: pd.Timestamp,
    error: str,
) -> DataStructureInfo:
    """Construct a failed ``DataStructureInfo`` with sensible empty defaults."""
    return DataStructureInfo(
        success=False,
        country_code=country_code,
        start=start_ts,
        end=end_ts,
        data_type="",
        shape=(0,),
        index_name=None,
        index_dtype="",
        value_dtype="",
        frequency=None,
        first_ts=None,
        last_ts=None,
        count=0,
        head=pd.DataFrame(),
        tail=pd.DataFrame(),
        error=error,
    )


# ---------------------------------------------------------------------------
# Main client class
# ---------------------------------------------------------------------------


class EntsoeDataExplorer:
    """
    Production-grade ENTSO-E API client with retry logic and structured output.

    Parameters
    ----------
    api_token : str | None
        ENTSO-E personal API token. Falls back to the ``ENTSOE_API_TOKEN``
        environment variable when ``None``.
    timezone : str
        Timezone string used to normalise all timestamps (default: CET/CEST).
    retry_count : int
        Maximum number of attempts per API call (default: 3).
    retry_delay : float
        Initial back-off delay in seconds; doubles on each retry.
    """

    def __init__(
        self,
        api_token: Optional[str] = None,
        timezone: str = DEFAULT_TIMEZONE,
        retry_count: int = DEFAULT_RETRY_COUNT,
        retry_delay: float = DEFAULT_RETRY_DELAY,
    ) -> None:
        token = api_token or os.getenv("ENTSOE_API_TOKEN")
        if not token:
            raise ValueError(
                "ENTSO-E API token is required.\n"
                "  • Set the ENTSOE_API_TOKEN environment variable, or\n"
                "  • Create a .env file with ENTSOE_API_TOKEN=<your_token>, or\n"
                "  • Pass api_token=<your_token> directly.\n"
                "Register at https://transparency.entsoe.eu/ to obtain a token."
            )
        self._client = EntsoePandasClient(api_key=token)
        self._tz = timezone
        self._retry_count = retry_count
        self._retry_delay = retry_delay

    # ------------------------------------------------------------------
    # Retry helper
    # ------------------------------------------------------------------

    def _retry(self, fn):
        """
        Execute *fn* with exponential back-off on transient HTTP errors.

        Only 502, 503, 504, and timeout errors trigger a retry; all other
        exceptions propagate immediately.
        """
        last_exc: Optional[Exception] = None
        for attempt in range(self._retry_count):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                err_lower = str(exc).lower()
                is_retryable = any(code in err_lower for code in RETRYABLE_HTTP_CODES) or "timeout" in err_lower
                if is_retryable and attempt < self._retry_count - 1:
                    delay = self._retry_delay * (2 ** attempt)
                    logger.warning(
                        "Transient API error (attempt %d/%d), retrying in %.0fs: %s",
                        attempt + 1,
                        self._retry_count,
                        delay,
                        exc,
                    )
                    time.sleep(delay)
                    continue
                raise
        raise last_exc  # type: ignore[misc]  # unreachable but satisfies type checkers

    # ------------------------------------------------------------------
    # Public fetch methods
    # ------------------------------------------------------------------

    def fetch_day_ahead_prices(
        self,
        country_code: str = DEFAULT_COUNTRY,
        start: Optional[Union[datetime, pd.Timestamp, str]] = None,
        end: Optional[Union[datetime, pd.Timestamp, str]] = None,
        include_raw: bool = False,
        hourly: bool = True,
    ) -> DataStructureInfo:
        """
        Fetch day-ahead electricity prices for *country_code*.

        Parameters
        ----------
        country_code : str
            Bidding-zone code (e.g. ``"FR"``, ``"DE_LU"``, ``"NO_2"``).
        start : datetime-like | None
            Start of the query window (inclusive). Defaults to 8 days ago.
        end : datetime-like | None
            End of the query window (inclusive). Defaults to 7 days ago.
            Using "yesterday" avoids requesting data that hasn't been
            published yet (prices are released ~12:00 CET each day).
        include_raw : bool
            When ``True``, the full ``pd.Series`` / ``pd.DataFrame`` is
            stored in ``DataStructureInfo.raw``.  Required for charting.
        hourly : bool
            Aggregate 15-minute prices (from October 2025) to hourly means
            (default ``True``).  All models in this package assume hourly data.

        Returns
        -------
        DataStructureInfo
            Structured result; check ``result.success`` before consuming.
        """
        country_code = country_code.upper()
        if country_code not in SUPPORTED_COUNTRIES:
            logger.warning(
                "Country code '%s' is not in the supported list; the request may fail.",
                country_code,
            )

        # Build default window: one full day, ending 7 days ago
        end_ts = _ensure_tz(end, self._tz) if end is not None else (
            pd.Timestamp.now(tz=self._tz) - timedelta(days=7)
        )
        start_ts = _ensure_tz(start, self._tz) if start is not None else (
            end_ts - timedelta(days=1)
        )

        # Snap to whole delivery days: [start 00:00, day after end 00:00).
        # ENTSO-E treats the end as inclusive, so the result is trimmed below.
        start_ts = start_ts.normalize()
        end_excl = end_ts.normalize() + pd.DateOffset(days=1)
        end_ts = end_excl - pd.Timedelta(hours=1)

        try:
            data = self.fetch_price_series(
                country_code, start=start_ts, end=end_excl, hourly=hourly
            )
        except NoMatchingDataError as exc:
            logger.warning("No matching data for %s: %s", country_code, exc)
            return _build_error_info(
                country_code, start_ts, end_ts, f"No matching data: {exc}"
            )
        except Exception as exc:
            logger.exception("ENTSO-E API request failed for %s", country_code)
            return _build_error_info(country_code, start_ts, end_ts, str(exc))

        return self._inspect(data, country_code, start_ts, end_ts, include_raw=include_raw)

    def fetch_price_series(
        self,
        country_code: str,
        start: Union[datetime, pd.Timestamp, str],
        end: Union[datetime, pd.Timestamp, str],
        hourly: bool = True,
    ) -> pd.Series:
        """
        Return day-ahead prices for the half-open window ``[start, end)``.

        Unlike :meth:`fetch_day_ahead_prices`, this returns the price series
        itself and lets API errors (including ``NoMatchingDataError``)
        propagate, which suits bulk downloads that handle errors per chunk.

        Parameters
        ----------
        country_code : str
            Bidding-zone code (e.g. ``"NO_2"``).
        start, end : datetime-like
            Window bounds; naive values are localised to the client timezone.
        hourly : bool
            Aggregate sub-hourly prices to hourly means (default ``True``).
        """
        start_ts = _ensure_tz(start, self._tz)
        end_ts = _ensure_tz(end, self._tz)
        data = self._retry(
            lambda: self._client.query_day_ahead_prices(
                country_code.upper(), start=start_ts, end=end_ts
            )
        )
        if isinstance(data, pd.DataFrame):
            data = data.iloc[:, 0]
        data = data.sort_index()
        data = data[(data.index >= start_ts) & (data.index < end_ts)]
        data = data[~data.index.duplicated(keep="last")]
        return to_hourly(data) if hourly else data

    # ------------------------------------------------------------------
    # Internal inspection helper
    # ------------------------------------------------------------------

    def _inspect(
        self,
        data: Union[pd.Series, pd.DataFrame],
        country_code: str,
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
        include_raw: bool = False,
    ) -> DataStructureInfo:
        """
        Convert a raw pandas response into a ``DataStructureInfo``.

        Handles both ``Series`` (most day-ahead price queries) and
        ``DataFrame`` (some multi-column responses) transparently.
        """
        count = len(data)

        if isinstance(data, pd.Series):
            head = _series_to_df(data.head(10))
            tail = _series_to_df(data.tail(10))
            stats = _compute_stats(data) if count > 0 else {}
            freq = _infer_freq(data.index)
            return DataStructureInfo(
                success=True,
                country_code=country_code,
                start=start_ts,
                end=end_ts,
                data_type="Series",
                shape=data.shape,
                index_name=getattr(data.index, "name", None),
                index_dtype=type(data.index).__name__,
                value_dtype=str(data.dtype),
                frequency=freq,
                first_ts=data.index[0] if count else None,
                last_ts=data.index[-1] if count else None,
                count=count,
                head=head,
                tail=tail,
                statistics=stats,
                raw=data if include_raw else None,
            )
        else:
            # DataFrame path: use first column for statistics
            head = data.head(10)
            tail = data.tail(10)
            first_col = data.iloc[:, 0] if len(data.columns) else pd.Series(dtype=float)
            stats: dict[str, float] = {}
            if len(first_col) and pd.api.types.is_numeric_dtype(first_col):
                stats = _compute_stats(first_col)
            freq = _infer_freq(data.index)
            return DataStructureInfo(
                success=True,
                country_code=country_code,
                start=start_ts,
                end=end_ts,
                data_type="DataFrame",
                shape=data.shape,
                index_name=getattr(data.index, "name", None),
                index_dtype=type(data.index).__name__,
                value_dtype=", ".join(str(data.dtypes[c]) for c in data.columns),
                frequency=freq,
                first_ts=data.index[0] if count else None,
                last_ts=data.index[-1] if count else None,
                count=count,
                head=head,
                tail=tail,
                statistics=stats,
                raw=data if include_raw else None,
            )


def _compute_stats(series: pd.Series) -> dict[str, float]:
    """Return a dict of basic descriptive statistics for *series*."""
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if len(clean) == 0:
        return {}
    return {
        "mean": float(clean.mean()),
        "min": float(clean.min()),
        "max": float(clean.max()),
        "std": float(clean.std()) if len(clean) > 1 else 0.0,
        "median": float(clean.median()),
    }


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def run_cli() -> None:
    """
    Command-line interface: fetch prices for a country and print data structure.

    Examples
    --------
    .. code-block:: console

        # Fetch France, 7 days ago, 1-day span (defaults)
        python -m electricity_forecast.data.entsoe_client

        # Fetch Germany, ending 14 days ago, 3-day span, verbose
        python -m electricity_forecast.data.entsoe_client -c DE_LU --days-ago-end 14 --days-span 3 -v
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        prog="python -m electricity_forecast.data.entsoe_client",
        description="Fetch and inspect day-ahead price structure from ENTSO-E.",
    )
    parser.add_argument("--country", "-c", default=DEFAULT_COUNTRY, help="Two-letter country code (default: FR)")
    parser.add_argument("--days-ago-end", type=int, default=7, help="End of range as days ago (default: 7)")
    parser.add_argument("--days-span", type=int, default=1, help="Number of days to span (default: 1)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Enable DEBUG logging")
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    explorer = EntsoeDataExplorer()
    end = pd.Timestamp.now(tz=DEFAULT_TIMEZONE) - timedelta(days=args.days_ago_end)
    start = end - timedelta(days=args.days_span)
    result = explorer.fetch_day_ahead_prices(args.country, start=start, end=end, include_raw=False)

    if not result.success:
        print(f"\n❌  Error: {result.error}")
        raise SystemExit(1)

    print("=" * 60)
    print("ENTSO-E DATA STRUCTURE")
    print("=" * 60)
    print(f"Country : {result.country_code}")
    print(f"Range   : {result.start} → {result.end}")
    print(f"Type    : {result.data_type}  |  Shape: {result.shape}  |  Count: {result.count}")
    print(f"Index   : {result.index_dtype}  |  Freq: {result.frequency}")
    print("\nFirst rows:")
    print(result.head.to_string())
    print("\nLast rows:")
    print(result.tail.to_string())
    if result.statistics:
        print("\nStatistics (EUR/MWh):")
        for k, v in result.statistics.items():
            print(f"  {k.capitalize():8s}: {v:>10.2f}")
    print("=" * 60)


if __name__ == "__main__":
    run_cli()
