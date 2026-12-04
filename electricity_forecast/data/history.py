"""Multi-year hourly price cache (parquet) with gap and duplicate checks."""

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


def cache_path(zone: str, data_dir: Optional[Path] = None) -> Path:
    """Parquet path for *zone*: ``NO_2`` → ``data/prices_NO2.parquet``."""
    return (data_dir or DATA_DIR) / f"prices_{zone.upper().replace('_', '')}.parquet"


def load_prices(
    zone: str,
    data_dir: Optional[Path] = None,
    tz: Optional[str] = NORWAY_TIMEZONE,
) -> pd.Series:
    """Load the cached hourly price series for *zone*."""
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
    """Check that *series* is a gap-free hourly series without duplicate hours."""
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


def fetch_history(
    explorer: EntsoeDataExplorer,
    zone: str,
    start: Union[str, pd.Timestamp] = HISTORY_START,
    end: Optional[Union[str, pd.Timestamp]] = None,
    tz: str = NORWAY_TIMEZONE,
) -> pd.Series:
    """Download hourly day-ahead prices for ``[start, end)`` in monthly chunks."""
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
    """Create or extend the parquet cache for *zone*."""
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
