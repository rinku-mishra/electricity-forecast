"""
scripts/compare_models.py
==========================
CLI script: back-test Moving Average vs. Linear Regression on a
held-out period of ENTSO-E day-ahead price data.

The script:
1. Fetches *N* days of hourly prices.
2. Splits: train = all but last *H* hours; test = last *H* hours.
3. Runs both models from the train set.
4. Aligns predictions to the test timestamps.
5. Reports MSE, RMSE, and MAE to stdout.
6. Saves a comparison PNG to ``outputs/``.

Usage
-----
    # Defaults: France, 21 days, 48-hour holdout
    python scripts/compare_models.py

    # Custom
    python scripts/compare_models.py --country DE --days 30 --hours 72

Requirements
------------
ENTSOE_API_TOKEN must be set in the environment or in a ``.env`` file.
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
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.metrics import mean_absolute_error, mean_squared_error

load_dotenv()

from electricity_forecast.config import DEFAULT_COUNTRY, DEFAULT_TIMEZONE
from electricity_forecast.data import EntsoeDataExplorer
from electricity_forecast.models import ElectricityForecaster, LinearRegressionForecaster

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

OUTPUT_DIR = _PROJECT_ROOT / "outputs"


def _evaluate(actual: pd.Series, pred: pd.Series) -> dict | None:
    """Return MSE, RMSE, MAE for aligned *actual* / *pred* pairs."""
    common = actual.index.intersection(pred.index)
    if len(common) == 0:
        return None
    a = actual.reindex(common).dropna()
    p = pred.reindex(common).dropna()
    common = a.index.intersection(p.index)
    a, p = a.reindex(common), p.reindex(common)
    if len(a) == 0:
        return None
    mse = float(mean_squared_error(a, p))
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(a, p)),
        "n": int(len(a)),
    }


def run_comparison(
    country: str,
    days_back: int,
    forecast_hours: int,
) -> tuple[dict | None, Path | None]:
    """
    Fetch data, run both models, compute metrics, and save a comparison plot.

    Parameters
    ----------
    country : str
        Two-letter country code.
    days_back : int
        Days of total history to fetch (train + holdout).
    forecast_hours : int
        Hours in the holdout test set.

    Returns
    -------
    (metrics, plot_path) or (None, None) on failure.
    """
    token = os.getenv("ENTSOE_API_TOKEN")
    if not token:
        logger.error("ENTSOE_API_TOKEN is not set.")
        return None, None

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Fetch ─────────────────────────────────────────────────────────────────
    logger.info("Fetching %d days of %s day-ahead prices…", days_back, country)
    explorer = EntsoeDataExplorer(api_token=token)
    end = pd.Timestamp.now(tz=DEFAULT_TIMEZONE) - timedelta(days=1)
    start = end - timedelta(days=days_back)
    info = explorer.fetch_day_ahead_prices(country, start=start, end=end, include_raw=True)

    if not info.success or info.raw is None:
        logger.error("Failed to fetch data: %s", info.error)
        return None, None

    raw = info.raw
    series = raw if isinstance(raw, pd.Series) else raw.iloc[:, 0]
    series = pd.to_numeric(series, errors="coerce").dropna()

    if len(series) < forecast_hours + 168:
        logger.error(
            "Not enough data: %d points (need >= %d).",
            len(series), forecast_hours + 168,
        )
        return None, None

    # Ensure tz
    if series.index.tz is None:
        series.index = series.index.tz_localize(DEFAULT_TIMEZONE, ambiguous="infer")

    # ── Split ─────────────────────────────────────────────────────────────────
    train = series.iloc[:-forecast_hours]
    actual = series.iloc[-forecast_hours:]
    actual_index = actual.index
    logger.info("Train: %d pts | Test: %d pts", len(train), len(actual))

    # ── Moving Average ─────────────────────────────────────────────────────────
    pred_ma: pd.Series | None = None
    try:
        ef = ElectricityForecaster(api_token=token)
        fc_ma = ef.simple_forecast(train, periods=forecast_hours, method="moving_average")
        if fc_ma is not None:
            arr = np.asarray(fc_ma["forecast"].iloc[:len(actual_index)])
            pred_ma = pd.Series(arr, index=actual_index)
    except Exception as exc:
        logger.warning("Moving Average error: %s", exc)

    # ── Linear Regression ──────────────────────────────────────────────────────
    pred_lr: pd.Series | None = None
    try:
        lr = LinearRegressionForecaster(lag_hours=(24, 168))
        lr.fit(train)
        fc_lr = lr.forecast_df(forecast_hours)
        arr_lr = np.asarray(fc_lr["forecast"].iloc[:len(actual_index)])
        pred_lr = pd.Series(arr_lr, index=actual_index)
    except Exception as exc:
        logger.warning("Linear Regression error: %s", exc)

    # ── Metrics ────────────────────────────────────────────────────────────────
    metrics: dict = {
        "actual_mean": float(actual.mean()),
        "actual_std": float(actual.std()),
        "n": len(actual),
        "moving_average": _evaluate(actual, pred_ma) if pred_ma is not None else None,
        "linear_regression": _evaluate(actual, pred_lr) if pred_lr is not None else None,
    }

    # ── Plot ───────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(14, 6))
    ax.plot(actual.index, actual.values, label="Actual",
            color="#1a1a1a", linewidth=2, alpha=0.9)
    if pred_ma is not None:
        ax.plot(pred_ma.index, pred_ma.values, label="Moving Average",
                color="#2E86AB", linewidth=1.5, linestyle="--")
    if pred_lr is not None:
        ax.plot(pred_lr.index, pred_lr.values, label="Linear Regression",
                color="#A23B72", linewidth=1.5, linestyle="-.")
    ax.set_xlabel("Time", fontsize=11)
    ax.set_ylabel("Price (€/MWh)", fontsize=11)
    ax.set_title(
        f"{country} Day-Ahead Prices: Actual vs. Forecasts (holdout {forecast_hours} h)",
        fontsize=12, fontweight="bold",
    )
    ax.legend(loc="best", fontsize=9)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plot_path = OUTPUT_DIR / f"{country}_forecast_comparison.png"
    fig.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("✓ Plot saved: %s", plot_path)

    return metrics, plot_path


def _print_metrics(metrics: dict, country: str, holdout: int) -> None:
    """Pretty-print the metrics table to stdout."""
    sep = "=" * 62
    print(f"\n{sep}")
    print("EVALUATION RESULTS (holdout test set)")
    print(sep)
    print(f"Country : {country}  |  Holdout: {holdout} h  |  n = {metrics['n']}")
    print(f"Actual  — mean: {metrics['actual_mean']:.2f} €/MWh, "
          f"std: {metrics['actual_std']:.2f}")
    print("-" * 62)
    for label, key in [
        ("Moving Average", "moving_average"),
        ("Linear Regression", "linear_regression"),
    ]:
        m = metrics.get(key)
        if m is None:
            print(f"{label:25s}: (no forecast generated)")
            continue
        print(f"{label:25s}: RMSE={m['RMSE']:.2f}  MAE={m['MAE']:.2f}  MSE={m['MSE']:.2f}")
    print(sep + "\n")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python scripts/compare_models.py",
        description="Back-test Moving Average vs. Linear Regression on ENTSO-E prices.",
    )
    parser.add_argument("--country", "-c", default=DEFAULT_COUNTRY,
                        help=f"Two-letter country code (default: {DEFAULT_COUNTRY})")
    parser.add_argument("--days", type=int, default=21,
                        help="Days of history to fetch (default: 21)")
    parser.add_argument("--hours", type=int, default=48,
                        help="Holdout window in hours (default: 48)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    if not os.getenv("ENTSOE_API_TOKEN"):
        print("Error: ENTSOE_API_TOKEN is not set.")
        sys.exit(1)

    metrics, plot_path = run_comparison(
        country=args.country.upper(),
        days_back=args.days,
        forecast_hours=args.hours,
    )
    if metrics is None:
        sys.exit(1)

    _print_metrics(metrics, args.country.upper(), args.hours)
    if plot_path:
        print(f"Comparison plot: {plot_path}")
