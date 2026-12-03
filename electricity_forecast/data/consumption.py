"""
electricity_forecast.data.consumption
======================================
Actual total load (consumption, MW) per bidding zone from ENTSO-E,
cached as hourly means in ``data/load_<ZONE>.parquet``.

ENTSO-E serves load in 15-minute steps for the Norwegian zones and limits a
request to one year, so the history is fetched one calendar year at a time.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Optional

import pandas as pd

from electricity_forecast.config import HISTORY_START, NORWAY_TIMEZONE

from .entsoe_client import to_hourly
from .history import DATA_DIR

logger = logging.getLogger(__name__)


def load_cache_path(zone: str, data_dir: Optional[Path] = None) -> Path:
    return (data_dir or DATA_DIR) / f"load_{zone.upper().replace('_', '')}.parquet"


def fetch_load(client, zone: str, start: str = HISTORY_START, end: Optional[str] = None,
               retries: int = 3) -> pd.Series:
    """Hourly actual load (MW) for *zone* over ``[start, end)`` local days."""
    tz = NORWAY_TIMEZONE
    lo = pd.Timestamp(start, tz=tz)
    hi = pd.Timestamp(end, tz=tz) if end else pd.Timestamp.now(tz=tz).normalize()
    bounds = sorted({lo, hi, *[b for b in pd.date_range(lo, hi, freq="YS") if lo < b < hi]})
    parts = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        for attempt in range(retries):
            try:
                df = client.query_load(zone, start=a, end=b)
                parts.append(df.iloc[:, 0])
                break
            except Exception as exc:  # network / 5xx; entsoe-py already retries 503
                if attempt == retries - 1:
                    raise
                logger.warning("%s %s–%s failed (%s); retrying", zone, a.date(), b.date(), exc)
                time.sleep(10 * (attempt + 1))
    s = pd.concat(parts)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = to_hourly(s)
    return s[(s.index >= lo) & (s.index < hi)].rename("load_mw")


def save_load(series: pd.Series, zone: str, data_dir: Optional[Path] = None) -> Path:
    path = load_cache_path(zone, data_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = series.tz_convert("UTC").rename("load_mw").to_frame()
    df.index.name = "timestamp"
    df.to_parquet(path)
    return path


def load_consumption(zone: str, data_dir: Optional[Path] = None,
                     tz: str = NORWAY_TIMEZONE) -> pd.Series:
    path = load_cache_path(zone, data_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python scripts/fetch_fundamentals.py --with-load")
    return pd.read_parquet(path)["load_mw"].tz_convert(tz)
