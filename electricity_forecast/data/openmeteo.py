"""
electricity_forecast.data.openmeteo
====================================
Daily mean 2 m air temperature from the Open-Meteo historical archive
(ERA5 / ERA5-Land reanalysis, https://open-meteo.com/en/docs/historical-weather-api).

No API key is needed, so this is the default temperature source; the MET
Norway Frost station data in :mod:`electricity_forecast.data.frost` can
replace it when a ``FROST_CLIENT_ID`` is available.  Both write the same
``data/temperature_<ZONE>.parquet`` cache, so :func:`frost.temperature_feature`
reads either.

Each zone is represented by its main city (the same places as the Frost
stations).  Reanalysis lags real time by about five days.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from electricity_forecast.config import NORWAY_TIMEZONE

from .history import DATA_DIR

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

#: (latitude, longitude) of the representative city per zone.
ZONE_POINTS: dict[str, tuple[float, float]] = {
    "NO_1": (59.94, 10.72),  # Oslo
    "NO_2": (58.20, 8.08),   # Kristiansand
    "NO_3": (63.43, 10.40),  # Trondheim
    "NO_4": (69.65, 18.94),  # Tromsø
    "NO_5": (60.39, 5.32),   # Bergen
}


def fetch_daily_temperature(zone: str, start: str, end: str, timeout: float = 60.0) -> pd.Series:
    """Daily mean temperature (°C, local calendar days) for *zone* over ``[start, end]``."""
    lat, lon = ZONE_POINTS[zone.upper()]
    r = requests.get(
        ARCHIVE_URL,
        params={"latitude": lat, "longitude": lon, "start_date": start, "end_date": end,
                "daily": "temperature_2m_mean", "timezone": NORWAY_TIMEZONE},
        timeout=timeout,
    )
    r.raise_for_status()
    daily = r.json()["daily"]
    s = pd.Series(daily["temperature_2m_mean"], index=pd.to_datetime(daily["time"]),
                  name="temperature_c", dtype=float).dropna()
    s.index.name = "date"
    return s


def update_temperature_cache(zone: str, start: str, end: str,
                             data_dir: Optional[Path] = None) -> Path:
    """Fetch *zone* and save ``data/temperature_<ZONE>.parquet``."""
    s = fetch_daily_temperature(zone, start, end)
    path = (data_dir or DATA_DIR) / f"temperature_{zone.upper().replace('_', '')}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    s.to_frame().to_parquet(path)
    return path
