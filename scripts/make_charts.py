"""
scripts/make_charts.py
=======================
Build the data charts and their supporting tables from the local caches.

* ``outputs/zone_monthly_prices.png`` (+ ``zone_monthly_prices.csv``,
  ``zone_annual_summary.csv``) – monthly average price per Norwegian zone.
* ``outputs/reservoir_vs_price_<ZONE>.png`` (+ CSV) – weekly reservoir
  deviation from median against weekly price (needs the NVE cache).
* ``outputs/temperature_by_season_<ZONE>.png`` and
  ``outputs/temperature_sensitivity_zones.png`` (+ ``temperature_sensitivity.csv``)
  – how a colder-than-usual day moves price (and load, when cached) in
  winter vs summer (needs the temperature cache).

The backtest chart is produced by ``scripts/compare_models.py``.

Usage
-----
    python scripts/make_charts.py
    python scripts/make_charts.py --zone NO_2 --since 2023-01-01
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd  # noqa: E402

from electricity_forecast.charts import reservoir_vs_price, zone_monthly_prices  # noqa: E402
from electricity_forecast.config import NORWAY_ZONE_NAMES, NORWAY_ZONES  # noqa: E402
from electricity_forecast.data.history import cache_path, load_prices  # noqa: E402

OUTPUT_DIR = _PROJECT_ROOT / "outputs"


def zone_summary(prices: dict[str, pd.Series]) -> pd.DataFrame:
    """Annual mean price per zone plus the north–south spread."""
    rows = {}
    for zone, s in prices.items():
        rows[zone.replace("_", "")] = s.groupby(s.index.year).mean()
    table = pd.DataFrame(rows)
    hours = pd.Series({y: len(s[s.index.year == y]) for y in table.index})
    table["hours"] = hours
    south = table[["NO1", "NO2", "NO5"]].mean(axis=1)
    north = table[["NO3", "NO4"]].mean(axis=1)
    table["south_minus_north"] = south - north
    table["max_minus_min"] = table[[c for c in table.columns if c.startswith("NO")]].pipe(
        lambda t: t.max(axis=1) - t.min(axis=1))
    return table


def seasonal_charts(prices: dict[str, pd.Series], scatter_zone: str) -> None:
    """Winter vs summer temperature sensitivity of price (and load) per zone."""
    from electricity_forecast.charts import temperature_by_season, temperature_sensitivity_zones
    from electricity_forecast.data.consumption import load_cache_path, load_consumption
    from electricity_forecast.seasonal import daily_frame, load_temperature, zone_sensitivities

    frames = {}
    for zone, price in prices.items():
        try:
            temp = load_temperature(zone)
        except FileNotFoundError as exc:
            print(f"Temperature charts skipped: {exc}")
            return
        load = load_consumption(zone) if load_cache_path(zone).exists() else None
        frames[zone] = daily_frame(price, temp, load)
    if scatter_zone in frames:
        path = OUTPUT_DIR / f"temperature_by_season_{scatter_zone.replace('_', '')}.png"
        temperature_by_season(frames[scatter_zone], path, scatter_zone)
        print(f"Saved {path.relative_to(_PROJECT_ROOT)}")

    price_tbl = zone_sensitivities(frames, "price")
    tables = {}
    if all("load" in f for f in frames.values()):
        load_tbl = zone_sensitivities(frames, "load")
        tables["Consumption, MW per °C colder"] = load_tbl
    tables["Price, EUR/MWh per °C colder"] = price_tbl
    out = pd.concat({k.split(",")[0].lower(): v for k, v in tables.items()}, names=["measure"])
    out.round(3).to_csv(OUTPUT_DIR / "temperature_sensitivity.csv")
    labels = {z: z.replace("_", "") + " " + NORWAY_ZONE_NAMES[z].split(" ", 1)[1].split(" (")[0]
              for z in frames}
    path = OUTPUT_DIR / "temperature_sensitivity_zones.png"
    temperature_sensitivity_zones(tables, path, labels)
    print("Temperature sensitivity (slope per °C warmer, within month):")
    print(out[["slope", "r", "cold_premium", "mean_temp"]].round(2).to_string())
    print(f"Saved {path.relative_to(_PROJECT_ROOT)}")


def main() -> int:
    p = argparse.ArgumentParser(description="Build data charts from cached data.")
    p.add_argument("--zone", default="NO_2", help="Zone for the reservoir chart")
    p.add_argument("--since", default="2023-01-01")
    p.add_argument("--temp-zone", default="NO_1", help="Zone for the winter/summer scatter")
    args = p.parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)

    prices = {z: load_prices(z).loc[args.since:] for z in NORWAY_ZONES if cache_path(z).exists()}
    if prices:
        monthly = zone_monthly_prices(prices, NORWAY_ZONE_NAMES, OUTPUT_DIR / "zone_monthly_prices.png")
        monthly.round(2).to_csv(OUTPUT_DIR / "zone_monthly_prices.csv")
        if len(prices) == 5:
            summary = zone_summary(prices)
            summary.round(2).to_csv(OUTPUT_DIR / "zone_annual_summary.csv")
            print("Annual average day-ahead price (EUR/MWh):")
            print(summary.round(1).to_string())
        print("Saved outputs/zone_monthly_prices.png")

    seasonal_charts(prices, args.temp_zone.upper())

    zone = args.zone.upper()
    try:
        from electricity_forecast.data.nve import load_reservoir
        res = load_reservoir(zone)
    except FileNotFoundError as exc:
        print(f"Reservoir chart skipped: {exc}")
        return 0
    price = load_prices(zone).loc[args.since:]
    # ISO week Monday–Sunday in local time; label by the Sunday, like NVE.
    local_day = price.index.tz_localize(None).normalize()
    week_end = local_day + pd.to_timedelta(6 - price.index.day_of_week, unit="D")
    weekly_price = price.groupby(week_end).mean()
    weekly = (res.set_index("week_end")[["filling", "median", "dev_pp"]]
              .rename(columns={"dev_pp": "reservoir_dev_pp"})
              .join(weekly_price.rename("price"), how="inner").dropna())
    # Drop the first/last week if only partly covered by prices.
    weekly = weekly[weekly.index >= price.index[0].tz_localize(None) + pd.Timedelta(days=6)]
    weekly.round(3).to_csv(OUTPUT_DIR / f"reservoir_vs_price_{zone.replace('_', '')}.csv")
    chart = OUTPUT_DIR / f"reservoir_vs_price_{zone.replace('_', '')}.png"
    reservoir_vs_price(weekly, chart, zone)
    corr = weekly[["reservoir_dev_pp", "price"]].corr().iloc[0, 1]
    print(f"{zone}: {len(weekly)} weeks, corr(reservoir deviation, weekly price) = {corr:+.2f}")
    print(f"Saved {chart.relative_to(_PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
