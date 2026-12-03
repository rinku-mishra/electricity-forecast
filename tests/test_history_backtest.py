"""
tests/test_history_backtest.py
===============================
Unit tests for the price-history cache, hourly aggregation, the recursive
linear-regression forecast and the rolling backtest.  No API calls.

``TestCachedHistory`` additionally validates any parquet caches present in
``data/`` (skipped when none have been fetched yet).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from electricity_forecast.backtest import (  # noqa: E402
    interval_coverage,
    linear_regression_model,
    monthly_mae,
    naive_lag,
    rolling_backtest,
    summarise,
)
from electricity_forecast.config import NORWAY_ZONES  # noqa: E402
from electricity_forecast.data.entsoe_client import to_hourly  # noqa: E402
from electricity_forecast.data.history import (  # noqa: E402
    cache_path,
    load_prices,
    save_prices,
    validate_hourly,
)
from electricity_forecast.models import LinearRegressionForecaster  # noqa: E402

TZ = "Europe/Oslo"


def _hourly(start: str, periods: int, noise: float = 0.0, seed: int = 0) -> pd.Series:
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=periods, freq="h").tz_convert(TZ)
    t = np.arange(periods)
    rng = np.random.default_rng(seed)
    values = 50 + 10 * np.sin(2 * np.pi * t / 24) + rng.normal(0, noise, periods)
    return pd.Series(values, index=idx, name="price")


class TestToHourly(unittest.TestCase):
    def test_quarter_hours_averaged(self):
        idx = pd.date_range("2025-10-01", periods=8, freq="15min", tz=TZ)
        s = pd.Series([1, 2, 3, 4, 10, 20, 30, 40], index=idx, dtype=float)
        out = to_hourly(s)
        self.assertEqual(list(out), [2.5, 25.0])
        self.assertEqual(out.index[0], idx[0])

    def test_hourly_unchanged(self):
        s = _hourly("2025-01-01", 48)
        pd.testing.assert_series_equal(to_hourly(s), s)

    def test_mixed_resolution_across_dst(self):
        # Hourly before 1 Oct 2025, 15-min after, spanning the 26 Oct DST change.
        before = _hourly("2025-09-29 22:00", 48)
        after_idx = pd.date_range(pd.Timestamp("2025-10-25 22:00", tz="UTC"), periods=4 * 26,
                                  freq="15min").tz_convert(TZ)
        after = pd.Series(1.0, index=after_idx)
        out = to_hourly(pd.concat([before, after]))
        report = validate_hourly(out.loc["2025-10-26":"2025-10-26"])
        self.assertTrue(report.ok, report.summary())
        self.assertEqual(len(out.loc["2025-10-26":"2025-10-26"]), 25)


class TestValidateHourly(unittest.TestCase):
    def test_clean_series_across_dst_ok(self):
        s = _hourly("2025-03-29", 24 * 3)  # spans spring-forward
        self.assertTrue(validate_hourly(s).ok)

    def test_detects_gap(self):
        s = _hourly("2025-01-01", 48).drop(_hourly("2025-01-01", 48).index[10:13])
        r = validate_hourly(s)
        self.assertFalse(r.ok)
        self.assertEqual(r.missing_hours, 3)
        self.assertEqual(len(r.gaps), 1)

    def test_detects_duplicate(self):
        s = _hourly("2025-01-01", 48)
        r = validate_hourly(pd.concat([s, s.iloc[[5]]]))
        self.assertEqual(r.duplicates, 1)
        self.assertFalse(r.ok)

    def test_detects_off_grid(self):
        s = _hourly("2025-01-01", 4)
        s.index = s.index + pd.Timedelta(minutes=15)
        self.assertGreater(validate_hourly(s).off_grid, 0)


class TestParquetRoundTrip(unittest.TestCase):
    def test_save_and_load(self):
        import tempfile

        s = _hourly("2025-03-29", 72)
        with tempfile.TemporaryDirectory() as tmp:
            path = save_prices(s, "NO_2", Path(tmp))
            self.assertEqual(path.name, "prices_NO2.parquet")
            back = load_prices("NO_2", Path(tmp))
        self.assertEqual(str(back.index.tz), TZ)
        np.testing.assert_allclose(back.to_numpy(), s.to_numpy())
        self.assertTrue(back.index.equals(s.index))


class TestCachedHistory(unittest.TestCase):
    """The fetched caches must be gap-free hourly series without duplicates."""

    def test_cached_zones_are_clean(self):
        zones = [z for z in NORWAY_ZONES if cache_path(z).exists()]
        if not zones:
            self.skipTest("No cached price files; run scripts/fetch_history.py")
        for zone in zones:
            with self.subTest(zone=zone):
                report = validate_hourly(load_prices(zone, tz=None), zone)
                self.assertTrue(report.ok, report.summary())


class TestRecursiveLinearRegression(unittest.TestCase):
    def test_beyond_24h_uses_own_predictions(self):
        # A pure 24-hour cycle is reproduced exactly by lag_24, so a
        # recursive forecast stays on the cycle for all 48 hours.  The old
        # placeholder (last observed value) broke hours 25-48.
        s = _hourly("2025-01-01", 24 * 30)
        model = LinearRegressionForecaster(lag_hours=(24,)).fit(s)
        fc = model.predict(48)
        truth = _hourly("2025-01-01", 24 * 32).iloc[-48:]
        np.testing.assert_allclose(fc.to_numpy(), truth.to_numpy(), atol=1e-6)

    def test_exog_required_when_fitted_with_it(self):
        s = _hourly("2025-01-01", 24 * 20, noise=1)
        exog = pd.DataFrame({"x": np.linspace(0, 1, len(s))}, index=s.index)
        model = LinearRegressionForecaster().fit(s, exog=exog)
        with self.assertRaises(ValueError):
            model.predict(24)
        future = pd.DataFrame({"x": [1.0]}, index=[s.index[-1]])
        self.assertEqual(len(model.predict(24, exog=future)), 24)


class TestRollingBacktest(unittest.TestCase):
    def setUp(self):
        self.prices = _hourly("2025-01-01", 24 * 120, noise=2.0)

    def test_no_lookahead(self):
        seen = []

        def spy(history, target):
            seen.append((history.index.max(), target.min()))
            return pd.Series(0.0, index=target)

        rolling_backtest(self.prices, "2025-03-15", "2025-03-20", {"spy": spy})
        self.assertEqual(len(seen), 5)
        for last_known, first_target in seen:
            self.assertLess(last_known, first_target)
            self.assertEqual(first_target.hour, 0)

    def test_naive_daily_is_exact_shift(self):
        res = rolling_backtest(self.prices, "2025-03-15", "2025-03-17", {"d": naive_lag(24)})
        expected = self.prices.tz_convert(TZ).shift(24, freq="h").reindex(res.index)
        np.testing.assert_allclose(res["d"].to_numpy(), expected.to_numpy())

    def test_dst_day_has_23_hours(self):
        res = rolling_backtest(self.prices, "2025-03-30", "2025-03-31", {"d": naive_lag(24)})
        self.assertEqual(len(res), 23)

    def test_autumn_dst_day_fully_covered(self):
        prices = _hourly("2025-08-01", 24 * 100)
        res = rolling_backtest(prices, "2025-10-26", "2025-10-27", {"d": naive_lag(24)})
        self.assertEqual(len(res), 25)
        self.assertFalse(res["d"].isna().any())

    def test_metrics_and_coverage(self):
        models = {"naive_weekly": naive_lag(168), "linear_regression": linear_regression_model(28)}
        res = rolling_backtest(self.prices, "2025-03-01", "2025-04-29", models)
        table = summarise(res)
        self.assertIn("skill_vs_naive_weekly", table.columns)
        self.assertAlmostEqual(table.loc["naive_weekly", "skill_vs_naive_weekly"], 0.0)
        self.assertEqual(monthly_mae(res).shape[1], 2)
        cov = interval_coverage(res, window_days=20)
        self.assertSetEqual(set(cov.index), {"in_sample", "out_of_sample"})
        self.assertTrue(((cov["coverage"] >= 0) & (cov["coverage"] <= 1)).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
