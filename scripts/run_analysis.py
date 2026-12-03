"""
scripts/run_analysis.py
========================
CLI script: fetch ENTSO-E data for a country, print statistics, and
save matplotlib forecast plots to the ``outputs/`` directory.

This is the script-equivalent of the Data Explorer dashboard page,
suitable for running in automated pipelines or cron jobs.

Usage
-----
    # Defaults: France, last 7 days of prices + load, 48-hour forecast
    python scripts/run_analysis.py

    # Custom country and history window
    python scripts/run_analysis.py --country DE_LU --days 14

    # Prices only, 24-hour forecast
    python scripts/run_analysis.py --country ES --days 7 --no-load --forecast-hours 24

Requirements
------------
ENTSOE_API_TOKEN must be set in the environment or in a ``.env`` file
at the project root.

Output
------
Plots are saved to ``outputs/`` (created if it does not exist):
  * ``outputs/<CC>_prices_forecast.png``
  * ``outputs/<CC>_load_analysis.png``   (when --no-load is not set)
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from datetime import timedelta
from pathlib import Path

# ── Path bootstrap ───────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")   # non-interactive backend – no display required
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from electricity_forecast.config import DEFAULT_COUNTRY, DEFAULT_TIMEZONE
from electricity_forecast.models import ElectricityForecaster

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Output directory ─────────────────────────────────────────────────────────
OUTPUT_DIR = _PROJECT_ROOT / "outputs"


def _ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def plot_prices(
    prices: pd.Series,
    forecast: pd.DataFrame,
    country: str,
) -> Path:
    """
    Plot historical prices + moving-average forecast and save to disk.

    Parameters
    ----------
    prices : pd.Series
        Historical day-ahead price series.
    forecast : pd.DataFrame
        DataFrame with ``forecast``, ``lower_bound``, ``upper_bound`` columns.
    country : str
        Two-letter country code (used for title and filename).

    Returns
    -------
    Path
        Absolute path of the saved PNG file.
    """
    fig, ax = plt.subplots(figsize=(16, 8))
    ax.plot(prices.index, prices.values, label="Historical prices",
            linewidth=2, color="#2E86AB", alpha=0.85)
    ax.plot(forecast.index, forecast["forecast"],
            label="Forecast (48 h)", linewidth=2, color="#A23B72", linestyle="--")
    ax.fill_between(
        forecast.index,
        forecast["lower_bound"],
        forecast["upper_bound"],
        alpha=0.25, color="#A23B72", label="95 % confidence interval",
    )
    ax.axvline(x=prices.index[-1], color="red", linestyle=":", linewidth=1.5, label="Forecast start")
    ax.set_xlabel("Time", fontsize=12)
    ax.set_ylabel("Price (€/MWh)", fontsize=12)
    ax.set_title(
        f"Day-Ahead Electricity Prices — {country} (with forecast)",
        fontsize=14, fontweight="bold",
    )
    ax.legend(loc="best", fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    out_path = OUTPUT_DIR / f"{country}_prices_forecast.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_load(
    load: pd.Series,
    forecast: pd.DataFrame,
    country: str,
) -> Path:
    """
    Plot load forecast + hourly pattern analysis and save to disk.

    Parameters
    ----------
    load : pd.Series
        Historical load series.
    forecast : pd.DataFrame
        DataFrame with ``forecast``, ``lower_bound``, ``upper_bound``.
    country : str

    Returns
    -------
    Path
    """
    load_values = np.asarray(load).ravel()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10))

    ax1.plot(load.index, load_values, label="Historical load",
             linewidth=2, color="#06A77D", alpha=0.85)
    ax1.plot(forecast.index, forecast["forecast"],
             label="Forecast", linewidth=2, color="#F18F01", linestyle="--")
    ax1.fill_between(
        forecast.index,
        forecast["lower_bound"],
        forecast["upper_bound"],
        alpha=0.25, color="#F18F01",
    )
    ax1.axvline(x=load.index[-1], color="red", linestyle=":", linewidth=1.5)
    ax1.set_ylabel("Load (MW)", fontsize=12)
    ax1.set_title(f"Load Forecast — {country}", fontsize=14, fontweight="bold")
    ax1.legend(loc="best", fontsize=10)
    ax1.grid(True, alpha=0.3)

    # Hourly average pattern
    load_df = pd.DataFrame({"load": load_values, "hour": load.index.hour})
    hourly = load_df.groupby("hour")["load"].mean()
    ax2.bar(hourly.index, hourly.values, color="#06A77D", alpha=0.7, edgecolor="black")
    ax2.set_xlabel("Hour of Day", fontsize=12)
    ax2.set_ylabel("Average Load (MW)", fontsize=12)
    ax2.set_title("Average Load by Hour of Day", fontsize=14, fontweight="bold")
    ax2.grid(True, alpha=0.3, axis="y")
    ax2.set_xticks(range(0, 24, 2))

    plt.tight_layout()
    out_path = OUTPUT_DIR / f"{country}_load_analysis.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def run(country: str, days: int, forecast_hours: int, fetch_load: bool) -> None:
    """
    Main analysis routine.

    Parameters
    ----------
    country : str
        Two-letter ENTSO-E country code.
    days : int
        Number of days of historical data to fetch.
    forecast_hours : int
        Number of hours to forecast.
    fetch_load : bool
        Whether to also fetch and plot load forecast.
    """
    _ensure_output_dir()

    token = os.getenv("ENTSOE_API_TOKEN")
    if not token:
        logger.error("ENTSOE_API_TOKEN is not set. Aborting.")
        sys.exit(1)

    logger.info("=" * 60)
    logger.info("ELECTRICITY MARKET ANALYSIS  —  %s", country)
    logger.info("=" * 60)

    forecaster = ElectricityForecaster(api_token=token)

    # ── Prices ────────────────────────────────────────────────────────────────
    end = pd.Timestamp.now(tz=DEFAULT_TIMEZONE) - timedelta(days=1)
    start = end - timedelta(days=days)
    logger.info("Fetching day-ahead prices (%s → %s)…", start.date(), end.date())
    prices = forecaster.fetch_day_ahead_prices(country, start=start, end=end)

    if prices is not None:
        logger.info("Fetched %d price points.", len(prices))
        stats = forecaster.generate_statistics(country)
        if stats.get("Prices"):
            logger.info("  Mean: %.2f  Min: %.2f  Max: %.2f  Std: %.2f",
                        stats["Prices"]["Mean"], stats["Prices"]["Min"],
                        stats["Prices"]["Max"], stats["Prices"]["Std"])

        forecast = forecaster.simple_forecast(prices, periods=forecast_hours, method="moving_average")
        if forecast is not None:
            path = plot_prices(prices, forecast, country)
            logger.info("✓ Price plot saved: %s", path)
    else:
        logger.warning("No price data available.")

    # ── Load ──────────────────────────────────────────────────────────────────
    if fetch_load:
        logger.info("Fetching load forecast (%s → %s)…", start.date(), end.date())
        load = forecaster.fetch_load_forecast(country, start=start, end=end)
        if load is not None:
            logger.info("Fetched %d load points.", len(load))
            load_series = load if isinstance(load, pd.Series) else load.iloc[:, 0]
            fc_load = forecaster.simple_forecast(load_series, periods=forecast_hours, method="linear")
            if fc_load is not None:
                path = plot_load(load_series, fc_load, country)
                logger.info("✓ Load plot saved: %s", path)
        else:
            logger.warning("No load data available.")

    logger.info("=" * 60)
    logger.info("Analysis complete.")
    logger.info("=" * 60)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python scripts/run_analysis.py",
        description="Fetch ENTSO-E data and generate forecast plots.",
    )
    parser.add_argument("--country", "-c", default=DEFAULT_COUNTRY,
                        help=f"Two-letter country code (default: {DEFAULT_COUNTRY})")
    parser.add_argument("--days", type=int, default=7,
                        help="Days of history to fetch (default: 7)")
    parser.add_argument("--forecast-hours", type=int, default=48,
                        help="Hours to forecast (default: 48)")
    parser.add_argument("--no-load", action="store_true",
                        help="Skip load forecast fetching")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(
        country=args.country.upper(),
        days=args.days,
        forecast_hours=args.forecast_hours,
        fetch_load=not args.no_load,
    )
