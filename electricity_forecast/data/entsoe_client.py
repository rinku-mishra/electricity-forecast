"""ENTSO-E day-ahead price and load client with retries and 15-min to hourly aggregation."""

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


@dataclass
class DataStructureInfo:
    """Immutable result object returned by every ``EntsoeDataExplorer`` fetch."""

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
        """Serialise to a plain dictionary suitable for JSON or logging."""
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


def _ensure_tz(ts: Union[pd.Timestamp, datetime, str], tz: str = DEFAULT_TIMEZONE) -> pd.Timestamp:
    """Return *ts* as a timezone-aware ``pd.Timestamp`` in *tz*."""
    ts = pd.Timestamp(ts)
    return ts.tz_localize(tz) if ts.tz is None else ts.tz_convert(tz)


def to_hourly(data: Union[pd.Series, pd.DataFrame]) -> Union[pd.Series, pd.DataFrame]:
    """Aggregate sub-hourly data to hourly means; hourly data is returned as is."""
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


class EntsoeDataExplorer:
    """Production-grade ENTSO-E API client with retry logic and structured output."""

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


    def _retry(self, fn):
        """Execute *fn* with exponential back-off on transient HTTP errors."""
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


    def fetch_day_ahead_prices(
        self,
        country_code: str = DEFAULT_COUNTRY,
        start: Optional[Union[datetime, pd.Timestamp, str]] = None,
        end: Optional[Union[datetime, pd.Timestamp, str]] = None,
        include_raw: bool = False,
        hourly: bool = True,
    ) -> DataStructureInfo:
        """Fetch day-ahead electricity prices for *country_code*."""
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
        """Return day-ahead prices for the half-open window ``[start, end)``."""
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


    def _inspect(
        self,
        data: Union[pd.Series, pd.DataFrame],
        country_code: str,
        start_ts: pd.Timestamp,
        end_ts: pd.Timestamp,
        include_raw: bool = False,
    ) -> DataStructureInfo:
        """Convert a raw pandas response into a ``DataStructureInfo``."""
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


def run_cli() -> None:
    """Command-line interface: fetch prices for a country and print data structure."""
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
