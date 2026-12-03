"""Tests for the winter/summer temperature sensitivity analysis (no API calls)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from electricity_forecast.seasonal import daily_frame, sensitivity  # noqa: E402

TZ = "Europe/Oslo"


def _synthetic(winter_slope: float, summer_slope: float, level_jump: float = 0.0, seed: int = 0):
    """Hourly prices whose daily mean responds to temperature by season."""
    rng = np.random.default_rng(seed)
    days = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    seasonal_temp = -8 * np.cos(2 * np.pi * (days.day_of_year - 15) / 365)
    temp = pd.Series(seasonal_temp + rng.normal(0, 3, len(days)), index=days)
    month_mean = temp.groupby(temp.index.to_period("M")).transform("mean")
    slope = np.where(days.month.isin([12, 1, 2]), winter_slope,
                     np.where(days.month.isin([6, 7, 8]), summer_slope, 0.0))
    # Level shift in year two must not leak into the slope (within-month design).
    daily_price = (60 + level_jump * (days.year == 2024) + slope * (temp - month_mean)
                   + rng.normal(0, 1, len(days)))
    hourly_idx = pd.date_range(pd.Timestamp("2023-01-01", tz=TZ), pd.Timestamp("2025-01-01", tz=TZ),
                               freq="h", inclusive="left")
    local_day = hourly_idx.tz_localize(None).normalize()
    prices = pd.Series(pd.Series(daily_price, index=days).reindex(local_day).to_numpy(),
                       index=hourly_idx)
    return prices, temp


class TestSeasonalSensitivity(unittest.TestCase):
    def test_recovers_seasonal_slopes_despite_level_shift(self):
        prices, temp = _synthetic(winter_slope=-3.0, summer_slope=0.5, level_jump=60)
        table = sensitivity(daily_frame(prices, temp), "price")
        self.assertAlmostEqual(table.loc["winter", "slope"], -3.0, delta=0.1)
        self.assertAlmostEqual(table.loc["summer", "slope"], 0.5, delta=0.1)
        self.assertGreater(table.loc["winter", "cold_premium"], 0)

    def test_deviations_have_zero_month_mean(self):
        prices, temp = _synthetic(-2.0, 0.0)
        d = daily_frame(prices, temp)
        means = d.groupby(d.index.to_period("M"))[["price_dev", "temp_dev"]].mean().abs()
        self.assertLess(float(means.to_numpy().max()), 1e-9)

    def test_load_column_optional(self):
        prices, temp = _synthetic(-2.0, 0.0)
        d = daily_frame(prices, temp, load=prices * 100)
        self.assertIn("load_dev", d.columns)
        self.assertAlmostEqual(sensitivity(d, "load").loc["winter", "slope"], -200.0, delta=10)


if __name__ == "__main__":
    unittest.main(verbosity=2)
