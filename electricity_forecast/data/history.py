"""
electricity_forecast.data.history
==================================
Long hourly day-ahead price history, cached to parquet.

The dashboard and the quick-look scripts fetch a few days at a time, but
hydro and weather effects in the Nordic market only show over seasons and
years.  This module downloads multi-year history in monthly chunks, keeps it
in one parquet file per bidding zone, and validates that the cache is a clean
hourly series (no gaps, no duplicate hours, no daylight-saving shifts).

Storage format
--------------
``data/prices_<ZONE>.parquet`` (e.g. ``data/prices_NO2.parquet``) with

* index ``timestamp`` – tz-aware **UTC**, one row per delivery hour.  UTC
  avoids the ambiguous and missing local hours at DST changes.
* column ``price`` – day-ahead price in EUR/MWh (hourly mean of the
  quarter-hour prices from October 2025 onwards).

Convert to local time with ``series.tz_convert("Europe/Oslo")`` for analysis.

Usage
-----
>>> from electricity_forecast.data import EntsoeDataExplorer
>>> from electricity_forecast.data.history import update_price_cache, load_prices
>>> update_price_cache(EntsoeDataExplorer(), "NO_2")
>>> prices = load_prices("NO_2")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Union

import pandas as pd
from entsoe.exceptions import NoMatchingDataError

from electricity_forecast.config import DATA_DIR_NAME, HISTORY_START, NORWAY_TIMEZONE

from .entsoe_client import EntsoeDataExplorer

logger = logging.getLogger(__name__)

#: Project root (two levels above this file's package).
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / DATA_DIR_NAME
PRICE_COLUMN = "price"


# ---------------------------------------------------------------------------
# Paths and I/O
# ---------------------------------------------------------------------------


def cache_path(zone: str, data_dir: Optional[Path] = None) -> Path:
    """Parquet path for *zone*: ``NO_2`` → ``data/prices_NO2.parquet``."""
    return (data_dir or DATA_DIR) / f"prices_{zone.upper().replace('_', '')}.parquet"


def load_prices(
    zone: str,
    data_dir: Optional[Path] = None,
    tz: Optional[str] = NORWAY_TIMEZONE,
) -> pd.Series:
    """
    Load the cached hourly price series for *zone*.

    Parameters
    ----------
    zone : str
        Bidding-zone code, e.g. ``"NO_2"``.
    data_dir : Path | None
        Cache directory (default: ``<project>/data``).
    tz : str | None
        Convert the UTC index to this timezone (``None`` keeps UTC).

    Raises
    ------
    FileNotFoundError
        If the zone has not been fetched yet (run ``scripts/fetch_history.py``).
    """
    path = cache_path(zone, data_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"No cached prices for {zone} at {path}. "
            f"Run: python scripts/fetch_history.py --zones {zone}"
        )
    series = pd.read_parquet(path)[PRICE_COLUMN]
    series.name = zone.upper()
    return series.tz_convert(tz) if tz else series


def save_prices(series: pd.Series, zone: str, data_dir: Optional[Path] = None) -> Path:
    """Save an hourly series to the zone's parquet cache (index stored in UTC)."""
    path = cache_path(zone, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    out = series.tz_convert("UTC").sort_index()
    out = out[~out.index.duplicated(keep="last")]
    df = out.rename(PRICE_COLUMN).to_frame()
    df.index.name = "timestamp"
    df.to_parquet(path)
    return path


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


@dataclass
class CacheReport:
    """Result of :func:`validate_hourly`."""

    zone: str
    n_rows: int
    first: Optional[pd.Timestamp]
    last: Optional[pd.Timestamp]
    duplicates: int
    missing_hours: int
    off_grid: int
    n_nan: int
    gaps: list[tuple[pd.Timestamp, pd.Timestamp]] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """``True`` when the series is a complete, unique, on-the-hour series."""
        return (
            self.n_rows > 0
            and self.duplicates == 0
            and self.missing_hours == 0
            and self.off_grid == 0
            and self.n_nan == 0
        )

    def summary(self) -> str:
        status = "OK" if self.ok else "PROBLEMS"
        return (
            f"{self.zone}: {status} | {self.n_rows} rows {self.first} → {self.last} | "
            f"duplicates={self.duplicates} missing_hours={self.missing_hours} "
            f"off_grid={self.off_grid} nan={self.n_nan}"
        )


def validate_hourly(series: pd.Series, zone: str = "") -> CacheReport:
    """
    Check that *series* is a gap-free hourly series without duplicate hours.

    Checks are done in UTC, so a correct series has exactly 23 hours on the
    spring DST day and 25 on the autumn one in local time; any other
    daylight-saving artefact shows up as a gap or a duplicate here.
    """
    if len(series) == 0:
        return CacheReport(zone, 0, None, None, 0, 0, 0, 0)
    idx = series.index
    if idx.tz is None:
        raise ValueError("Price index must be timezone-aware.")
    utc = idx.tz_convert("UTC")
    duplicates = int(utc.duplicated().sum())
    unique = utc.unique().sort_values()
    off_grid = int((unique != unique.floor("h")).sum())
    expected = pd.date_range(unique[0].floor("h"), unique[-1].floor("h"), freq="h")
    missing = expected.difference(unique)

    gaps: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if len(missing):
        run_start = prev = missing[0]
        for ts in missing[1:]:
            if ts - prev != pd.Timedelta(hours=1):
                gaps.append((run_start, prev))
                run_start = ts
            prev = ts
        gaps.append((run_start, prev))

    return CacheReport(
        zone=zone,
        n_rows=len(series),
        first=unique[0],
        last=unique[-1],
        duplicates=duplicates,
        missing_hours=len(missing),
        off_grid=off_grid,
        n_nan=int(series.isna().sum()),
        gaps=gaps,
    )


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------


def fetch_history(
    explorer: EntsoeDataExplorer,
    zone: str,
    start: Union[str, pd.Timestamp] = HISTORY_START,
    end: Optional[Union[str, pd.Timestamp]] = None,
    tz: str = NORWAY_TIMEZONE,
) -> pd.Series:
    """
    Download hourly day-ahead prices for ``[start, end)`` in monthly chunks.

    Parameters
    ----------
    explorer : EntsoeDataExplorer
        Client used for the requests (handles retries).
    zone : str
        Bidding-zone code.
    start, end : date-like
        Window; naive values are local dates in *tz*.  *end* defaults to the
        day after tomorrow, which includes tomorrow's prices once published.
    tz : str
        Timezone used to cut the window into whole local days.

    Returns
    -------
    pd.Series
        Hourly prices with a UTC index.  Chunks with no data are skipped
        and logged; check the result with :func:`validate_hourly`.
    """
    start_ts = _as_local(start, tz).normalize()
    end_ts = (
        _as_local(end, tz).normalize()
        if end is not None
        else pd.Timestamp.now(tz=tz).normalize() + pd.DateOffset(days=2)
    )
    if end_ts <= start_ts:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name=zone)

    bounds = list(pd.date_range(start_ts, end_ts, freq="MS", tz=tz))
    if not bounds or bounds[0] != start_ts:
        bounds.insert(0, start_ts)
    if bounds[-1] != end_ts:
        bounds.append(end_ts)

    chunks: list[pd.Series] = []
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        try:
            chunk = explorer.fetch_price_series(zone, start=lo, end=hi, hourly=True)
        except NoMatchingDataError:
            logger.warning("%s: no data for %s → %s", zone, lo.date(), hi.date())
            continue
        logger.info("%s: %s → %s  %d hours", zone, lo.date(), hi.date(), len(chunk))
        chunks.append(chunk.tz_convert("UTC"))

    if not chunks:
        return pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"), name=zone)
    out = pd.concat(chunks).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out.name = zone
    return out


def update_price_cache(
    explorer: EntsoeDataExplorer,
    zone: str,
    start: Union[str, pd.Timestamp] = HISTORY_START,
    end: Optional[Union[str, pd.Timestamp]] = None,
    data_dir: Optional[Path] = None,
    refresh: bool = False,
) -> tuple[pd.Series, Path]:
    """
    Create or extend the parquet cache for *zone*.

    With an existing cache only the missing tail is downloaded (from the
    start of the last cached local day, so a partially published day is
    re-fetched).  ``refresh=True`` re-downloads the whole window.
    """
    path = cache_path(zone, data_dir)
    existing: Optional[pd.Series] = None
    fetch_from = _as_local(start, NORWAY_TIMEZONE)
    if path.exists() and not refresh:
        existing = load_prices(zone, data_dir, tz=None)
        if len(existing):
            last_local = existing.index[-1].tz_convert(NORWAY_TIMEZONE)
            fetch_from = max(fetch_from, last_local.normalize())

    new = fetch_history(explorer, zone, start=fetch_from, end=end)
    combined = new if existing is None else pd.concat([existing, new])
    combined = combined.sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]
    # Respect the requested start even when the cache began earlier.
    combined = combined[combined.index >= _as_local(start, NORWAY_TIMEZONE)]
    return combined, save_prices(combined, zone, data_dir)


def _as_local(value: Union[str, pd.Timestamp], tz: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize(tz) if ts.tz is None else ts.tz_convert(tz)
