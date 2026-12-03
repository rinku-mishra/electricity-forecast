"""
electricity_forecast.data.frost
================================
Daily mean air temperature from the MET Norway Frost API.

Requires a free client ID (register at https://frost.met.no/auth/requestCredentials.html)
in the ``FROST_CLIENT_ID`` environment variable.

Stations
--------
``ZONE_STATIONS`` maps each price zone to one representative station
(the airport of the zone's main city).  Check or change them in the Frost
sources browser: https://seklima.met.no/stations/

Availability
------------
An observed daily mean for day *d* is only complete after the day ends, so
:func:`temperature_feature` indexes each value by ``d + 1 day 06:00`` local
time.  A forecast issued at noon on D-1 therefore sees temperatures up to
D-2.  (Analysts would use a weather *forecast* for D; archived forecasts are
not in Frost, so the observed lag is the honest stand-in.)

Status: written against the documented Frost v0 response format; not yet run
against the live API (no client ID was available).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from electricity_forecast.config import NORWAY_TIMEZONE

from .history import DATA_DIR

FROST_URL = "https://frost.met.no/observations/v0.jsonld"
ELEMENT = "mean(air_temperature P1D)"

#: Representative station per price zone (Frost source IDs).
ZONE_STATIONS: dict[str, str] = {
    "NO_1": "SN18700",  # Oslo – Blindern
    "NO_2": "SN39040",  # Kristiansand – Kjevik
    "NO_3": "SN69100",  # Værnes (Trondheim)
    "NO_4": "SN90450",  # Tromsø
    "NO_5": "SN50540",  # Bergen – Florida
}


def fetch_daily_temperature(
    station: str,
    start: str,
    end: str,
    client_id: Optional[str] = None,
    timeout: float = 60.0,
) -> pd.Series:
    """
    Daily mean temperature (°C) for *station* over ``[start, end)``.

    Requests one calendar year at a time (Frost limits response size).
    """
    client_id = client_id or os.getenv("FROST_CLIENT_ID")
    if not client_id:
        raise ValueError("FROST_CLIENT_ID is not set. Register at "
                         "https://frost.met.no/auth/requestCredentials.html and add it to .env")
    bounds = list(pd.date_range(start, end, freq="YS"))
    lo0, hi0 = pd.Timestamp(start), pd.Timestamp(end)
    bounds = sorted({lo0, hi0, *[b for b in bounds if lo0 < b < hi0]})
    values: dict[pd.Timestamp, float] = {}
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        r = requests.get(
            FROST_URL,
            params={"sources": station, "elements": ELEMENT,
                    "referencetime": f"{lo:%Y-%m-%d}/{hi:%Y-%m-%d}"},
            auth=(client_id, ""),
            timeout=timeout,
        )
        if r.status_code == 404:  # no data in this window
            continue
        r.raise_for_status()
        for item in r.json().get("data", []):
            obs = item.get("observations", [])
            # Prefer the calendar-day mean (timeOffset PT0H) when several exist.
            chosen = next((o for o in obs if o.get("timeOffset") == "PT0H"), obs[0] if obs else None)
            if chosen is not None:
                day = pd.Timestamp(item["referenceTime"]).tz_convert(None).normalize()
                values[day] = float(chosen["value"])
    s = pd.Series(values, name=station, dtype=float).sort_index()
    s.index.name = "date"
    return s


def update_temperature_cache(zone: str, start: str, end: str,
                             data_dir: Optional[Path] = None) -> Path:
    """Fetch the zone's station and save ``data/temperature_<ZONE>.parquet``."""
    s = fetch_daily_temperature(ZONE_STATIONS[zone.upper()], start, end)
    path = (data_dir or DATA_DIR) / f"temperature_{zone.upper().replace('_', '')}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    s.rename("temperature_c").to_frame().to_parquet(path)
    return path


def temperature_feature(zone: str, data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Daily temperature indexed by availability time (day + 1, 06:00 local)."""
    path = (data_dir or DATA_DIR) / f"temperature_{zone.upper().replace('_', '')}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python scripts/fetch_fundamentals.py")
    s = pd.read_parquet(path)["temperature_c"]
    avail = (pd.DatetimeIndex(s.index) + pd.Timedelta(days=1, hours=6)).tz_localize(NORWAY_TIMEZONE)
    return pd.DataFrame({"temperature_c": s.to_numpy()}, index=avail)


def heating_degrees_day_ahead(zone: str, base_c: float = 15.0,
                              data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Heating degrees ``max(base_c - T, 0)`` for delivery day *D*, indexed as
    available at 11:00 on D-1.

    This treats the **observed** temperature of D as if it were the day-ahead
    weather forecast a trader holds at noon on D-1.  Real forecasts are off
    by roughly 1 °C a day ahead, so a backtest using this feature is an
    **upper bound** on what a temperature forecast adds, not a tradeable result.
    """
    path = (data_dir or DATA_DIR) / f"temperature_{zone.upper().replace('_', '')}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python scripts/fetch_fundamentals.py")
    s = pd.read_parquet(path)["temperature_c"]
    avail = (pd.DatetimeIndex(s.index) - pd.Timedelta(hours=13)).tz_localize(NORWAY_TIMEZONE)
    return pd.DataFrame({"heating_degrees_D": (base_c - s).clip(lower=0).to_numpy()}, index=avail)
