"""
Winter vs summer temperature sensitivity of price and load.

Values are compared within each calendar month, so seasonal cycles and year-to-year
price levels drop out. The slopes are associations, not causal effects.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

SEASON_OF_MONTH = {12: "winter", 1: "winter", 2: "winter", 6: "summer", 7: "summer", 8: "summer"}


def daily_frame(prices: pd.Series, temperature: pd.Series,
                load: Optional[pd.Series] = None) -> pd.DataFrame:
    """
    Daily table with ``price``, ``temp`` (and ``load``) on local calendar days,
    plus ``season`` and within-month deviations ``*_dev``.
    """
    cols = {"price": _daily_mean(prices), "temp": temperature.astype(float)}
    if load is not None:
        cols["load"] = _daily_mean(load)
    d = pd.DataFrame(cols).dropna()
    month = d.index.to_period("M")
    for c in list(cols):
        d[f"{c}_dev"] = d[c] - d.groupby(month)[c].transform("mean")
    d["season"] = d.index.month.map(SEASON_OF_MONTH)
    return d


def sensitivity(daily: pd.DataFrame, value: str = "price") -> pd.DataFrame:
    """Per-season slope of *value* on temperature (units per °C)."""
    rows = {}
    for season in ("winter", "summer"):
        x = daily[daily["season"] == season]
        if len(x) < 30:
            continue
        dow = pd.get_dummies(x.index.day_of_week, prefix="d", drop_first=True, dtype=float)
        dow = dow - dow.mean()  # deviations already have mean zero per month
        X = np.column_stack([x["temp_dev"].to_numpy(), dow.to_numpy()])
        beta, *_ = np.linalg.lstsq(X, x[f"{value}_dev"].to_numpy(), rcond=None)
        cold = x["temp_dev"] <= x["temp_dev"].quantile(0.10)
        rows[season] = {
            "slope": float(beta[0]),
            "r": float(np.corrcoef(x["temp_dev"], x[f"{value}_dev"])[0, 1]),
            "n_days": len(x),
            "mean_temp": float(x["temp"].mean()),
            "cold_premium": float(x.loc[cold, f"{value}_dev"].mean()),
        }
    return pd.DataFrame(rows).T


def zone_sensitivities(frames: dict[str, pd.DataFrame], value: str) -> pd.DataFrame:
    """Stack :func:`sensitivity` for several zones (MultiIndex zone, season)."""
    return pd.concat({z: sensitivity(d, value) for z, d in frames.items()}, names=["zone", "season"])


def load_temperature(zone: str, data_dir: Optional[Path] = None) -> pd.Series:
    """Cached daily temperature for *zone* (Open-Meteo or Frost)."""
    from electricity_forecast.data.history import DATA_DIR

    path = (data_dir or DATA_DIR) / f"temperature_{zone.upper().replace('_', '')}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Run: python scripts/fetch_fundamentals.py")
    return pd.read_parquet(path)["temperature_c"]


def _daily_mean(s: pd.Series) -> pd.Series:
    local = s.tz_convert("Europe/Oslo") if s.index.tz is not None else s
    out = local.resample("D").mean()
    out.index = out.index.tz_localize(None) if out.index.tz is not None else out.index
    return out
