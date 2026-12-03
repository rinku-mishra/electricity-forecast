"""
electricity_forecast.data.nve
==============================
Weekly hydro reservoir filling per Norwegian price zone from NVE
(Norwegian Water Resources and Energy Directorate, "magasinstatistikk").

Open API, no key: https://biapi.nve.no/magasinstatistikk/swagger/

Each weekly value describes the filling at the end of ISO week *W* (dated
the Sunday, ``dato_Id``) and is published on the **Wednesday after, 13:00**
local time.  :func:`load_reservoir` returns both the week date and that
publication time so that backtests only use values that were public at
forecast issue time.

``median`` is NVE's median filling for the same ISO week over the last 20
years.  Note: it is a single current reference curve, so for early backtest
years it includes a few later years (a mild, slow-moving look-ahead in the
"normal", not in the observed filling).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import requests

from electricity_forecast.config import NORWAY_TIMEZONE

from .history import DATA_DIR

logger = logging.getLogger(__name__)

API = "https://biapi.nve.no/magasinstatistikk/api/Magasinstatistikk"
CACHE_FILE = "reservoir_NVE.parquet"


def fetch_reservoir(timeout: float = 60.0) -> pd.DataFrame:
    """
    Download weekly filling for price zones NO1–NO5 with the 20-year median.

    Returns
    -------
    pd.DataFrame
        Columns: ``zone`` (``NO_1`` …), ``week_end`` (Sunday, local date),
        ``published`` (tz-aware local publication time), ``iso_year``,
        ``iso_week``, ``filling`` (0–1), ``capacity_twh``, ``filling_twh``,
        ``median``, ``min``, ``max`` (0–1, same ISO week), and
        ``dev_pp`` = (filling − median) × 100 percentage points.
    """
    data = requests.get(f"{API}/HentOffentligData", timeout=timeout)
    data.raise_for_status()
    stats = requests.get(f"{API}/HentOffentligDataMinMaxMedian", timeout=timeout)
    stats.raise_for_status()

    df = pd.DataFrame(data.json())
    df = df[df["omrType"] == "EL"].copy()
    ref = pd.DataFrame(stats.json())
    ref = ref[ref["omrType"] == "EL"][["omrnr", "iso_uke", "minFyllingsgrad",
                                       "medianFyllingsGrad", "maxFyllingsgrad"]]
    df = df.merge(ref, on=["omrnr", "iso_uke"], how="left")

    week_end = pd.to_datetime(df["dato_Id"])
    out = pd.DataFrame({
        "zone": "NO_" + df["omrnr"].astype(int).astype(str),
        "week_end": week_end,
        "published": (week_end + pd.Timedelta(days=3, hours=13)).dt.tz_localize(NORWAY_TIMEZONE),
        "iso_year": df["iso_aar"].astype(int),
        "iso_week": df["iso_uke"].astype(int),
        "filling": df["fyllingsgrad"].astype(float),
        "capacity_twh": df["kapasitet_TWh"].astype(float),
        "filling_twh": df["fylling_TWh"].astype(float),
        "median": df["medianFyllingsGrad"].astype(float),
        "min": df["minFyllingsgrad"].astype(float),
        "max": df["maxFyllingsgrad"].astype(float),
    })
    out["dev_pp"] = (out["filling"] - out["median"]) * 100
    return out.sort_values(["zone", "week_end"]).reset_index(drop=True)


def update_reservoir_cache(data_dir: Optional[Path] = None) -> Path:
    """Download the NVE data and save it to ``data/reservoir_NVE.parquet``."""
    path = (data_dir or DATA_DIR) / CACHE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    fetch_reservoir().to_parquet(path)
    return path


def load_reservoir(zone: str, data_dir: Optional[Path] = None) -> pd.DataFrame:
    """Cached weekly reservoir data for one zone (``NO_1`` … ``NO_5``)."""
    path = (data_dir or DATA_DIR) / CACHE_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python scripts/fetch_fundamentals.py")
    df = pd.read_parquet(path)
    return df[df["zone"] == zone.upper()].reset_index(drop=True)


def reservoir_feature(zone: str, data_dir: Optional[Path] = None) -> pd.DataFrame:
    """
    Reservoir deviation from median, indexed by **publication time**.

    Suitable as ``exog`` for :func:`electricity_forecast.backtest.linear_regression_model`,
    which only uses rows published before each forecast's issue time.
    """
    df = load_reservoir(zone, data_dir)
    return df.set_index("published")[["dev_pp"]].rename(columns={"dev_pp": "reservoir_dev_pp"})
