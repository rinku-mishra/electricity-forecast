"""
scripts/compare_models.py
==========================
Rolling day-ahead backtest of the forecast models against naive baselines.

Replaces the earlier single 48-hour holdout, whose error was one sample
and mostly noise.  For every delivery day in the test window the forecast
is issued at noon the day before, using only prices known at that time;
models are refitted every day (see ``electricity_forecast.backtest``).

Models compared
---------------
* Same hour yesterday / same hour last week (naive baselines)
* Moving average (``ElectricityForecaster``)
* Linear regression (``LinearRegressionForecaster``, 56-day window)
* Linear regression + reservoir (``--with-reservoir``; needs the NVE cache)
* Linear regression + temperature (``--with-temperature``; needs the
  temperature cache from fetch_fundamentals), in two forms:
  - the last observed daily temperature (D-2), which is all a forecaster has
    without a weather forecast;
  - heating degrees of the delivery day itself, standing in for a perfect
    day-ahead weather forecast (an upper bound, labelled as such).

Outputs (in ``outputs/``)
-------------------------
* ``backtest_<ZONE>_hourly.csv``   – every forecast and actual
* ``backtest_<ZONE>_summary.csv``  – MAE, RMSE, spike-hour MAE, skill, worst month
* ``backtest_<ZONE>_monthly.csv``  – MAE by month
* ``backtest_<ZONE>_monthly_mae.png`` – model-versus-baseline chart

Usage
-----
    python scripts/fetch_history.py --zones NO_2        # once
    python scripts/compare_models.py                    # NO_2, last 12 full months
    python scripts/compare_models.py --zone NO_1 --start 2025-01-01 --end 2026-01-01
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd  # noqa: E402

from electricity_forecast.backtest import (  # noqa: E402
    MODEL_LABELS,
    default_models,
    interval_coverage,
    linear_regression_model,
    monthly_mae,
    rolling_backtest,
    seasonal_mae,
    summarise,
)
from electricity_forecast.charts import backtest_monthly_mae  # noqa: E402
from electricity_forecast.config import NORWAY_TIMEZONE  # noqa: E402
from electricity_forecast.data.history import load_prices  # noqa: E402

OUTPUT_DIR = _PROJECT_ROOT / "outputs"


def _default_window() -> tuple[str, str]:
    """Last 12 complete calendar months."""
    end = pd.Timestamp.now(tz=NORWAY_TIMEZONE).normalize().replace(day=1)
    start = end - pd.DateOffset(months=12)
    return f"{start:%Y-%m-%d}", f"{end:%Y-%m-%d}"


def main() -> int:
    d_start, d_end = _default_window()
    p = argparse.ArgumentParser(description="Rolling day-ahead backtest vs naive baselines.")
    p.add_argument("--zone", default="NO_2")
    p.add_argument("--start", default=d_start, help=f"First delivery day (default {d_start})")
    p.add_argument("--end", default=d_end, help=f"Exclusive end day (default {d_end})")
    p.add_argument("--train-days", type=int, default=56, help="LR training window (default 56)")
    p.add_argument("--with-reservoir", action="store_true", help="Add LR + NVE reservoir model")
    p.add_argument("--with-temperature", action="store_true",
                   help="Add LR + observed temperature and LR + day-D temperature (perfect forecast)")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING)
    zone = args.zone.upper()

    prices = load_prices(zone)
    models = default_models()
    models["linear_regression"] = linear_regression_model(args.train_days)
    if args.with_reservoir:
        from electricity_forecast.data.nve import reservoir_feature
        models["linear_regression_reservoir"] = linear_regression_model(
            args.train_days, exog=reservoir_feature(zone))
    if args.with_temperature:
        from electricity_forecast.data.frost import heating_degrees_day_ahead, temperature_feature
        models["linear_regression_temperature"] = linear_regression_model(
            args.train_days, exog=temperature_feature(zone))
        models["linear_regression_temp_forecast"] = linear_regression_model(
            args.train_days, exog=heating_degrees_day_ahead(zone))

    t0 = time.time()
    results = rolling_backtest(prices, args.start, args.end, models)
    elapsed = time.time() - t0

    OUTPUT_DIR.mkdir(exist_ok=True)
    tag = zone.replace("_", "")
    summary = summarise(results)
    monthly = monthly_mae(results)
    coverage = interval_coverage(results, "linear_regression", level=0.90)
    results.to_csv(OUTPUT_DIR / f"backtest_{tag}_hourly.csv")
    summary.to_csv(OUTPUT_DIR / f"backtest_{tag}_summary.csv")
    monthly.to_csv(OUTPUT_DIR / f"backtest_{tag}_monthly.csv")
    chart = OUTPUT_DIR / f"backtest_{tag}_monthly_mae.png"
    # Keep the chart readable: baselines, the plain regression and the reservoir variant.
    charted = [m for m in ("naive_daily", "naive_weekly", "moving_average", "linear_regression",
                           "linear_regression_reservoir") if m in monthly.columns]
    backtest_monthly_mae(monthly, chart, zone, models=charted)

    days = results["delivery_day"].nunique()
    print(f"\n{zone}: {days} delivery days ({results['delivery_day'].min()} → "
          f"{results['delivery_day'].max()}), {len(results)} hours, {elapsed:.0f}s")
    print(f"Spike hours: actual ≥ {summary.attrs['spike_threshold']:.1f} EUR/MWh (top 5%)\n")
    shown = summary.rename(index=MODEL_LABELS)
    print(shown.to_string(float_format=lambda v: f"{v:8.2f}"))
    print("\nMAE by month (EUR/MWh):")
    print(monthly.rename(columns=MODEL_LABELS).to_string(float_format=lambda v: f"{v:7.1f}"))
    print("\nMAE by season (EUR/MWh):")
    print(seasonal_mae(results).rename(columns=MODEL_LABELS).T.to_string(float_format=lambda v: f"{v:7.1f}"))
    print(f"\nLinear regression 90% interval, {coverage.attrs['n_hours']} hours evaluated:")
    print(coverage.to_string(float_format=lambda v: f"{v:6.3f}"))
    print(f"\nSaved: {chart.relative_to(_PROJECT_ROOT)} and CSVs in outputs/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
