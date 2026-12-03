"""
tests/test_api.py
==================
Integration-style API tests for the electricity_forecast package.

Running
-------
    # From the project root:
    python tests/test_api.py            # requires ENTSOE_API_TOKEN
    python -m pytest tests/ -v          # via pytest (recommended)

Test categories
---------------
``test_explorer_*``
    Tests for ``EntsoeDataExplorer`` – the low-level data client.

``test_statistical_*``
    Tests for ``ElectricityForecaster`` – statistical forecast methods.

``test_lr_*``
    Tests for ``LinearRegressionForecaster`` – ML forecast model.

``test_config_*``
    Sanity checks on the config module (no API calls).

Notes
-----
Integration tests (those that call the live ENTSO-E API) are skipped
automatically when ``ENTSOE_API_TOKEN`` is not set, so the test suite
can run in CI without credentials.
"""

from __future__ import annotations

import os
import sys
import unittest
from datetime import timedelta
from pathlib import Path

# ── Path bootstrap ───────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from electricity_forecast.config import (
    DEFAULT_COUNTRY,
    DEFAULT_TIMEZONE,
    SUPPORTED_COUNTRIES,
)
from electricity_forecast.data import DataStructureInfo, EntsoeDataExplorer
from electricity_forecast.models import ElectricityForecaster, LinearRegressionForecaster

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_TOKEN = os.getenv("ENTSOE_API_TOKEN")
_SKIP_LIVE = not bool(_TOKEN)
_SKIP_MSG = "ENTSOE_API_TOKEN not set – skipping live API tests"


def _make_synthetic_series(n: int = 200, freq: str = "h") -> pd.Series:
    """Generate a synthetic hourly price-like series for unit testing."""
    rng = np.random.default_rng(42)
    index = pd.date_range(
        start="2024-01-01", periods=n, freq=freq, tz=DEFAULT_TIMEZONE
    )
    # Sinusoidal daily pattern + linear trend + noise
    t = np.arange(n)
    values = (
        60.0
        + 0.02 * t
        + 15 * np.sin(2 * np.pi * t / 24)
        + rng.normal(0, 3, n)
    )
    return pd.Series(values, index=index, name="price")


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestConfig(unittest.TestCase):
    """Smoke tests for the config module."""

    def test_supported_countries_not_empty(self):
        self.assertGreater(len(SUPPORTED_COUNTRIES), 0)

    def test_default_country_in_list(self):
        self.assertIn(DEFAULT_COUNTRY, SUPPORTED_COUNTRIES)

    def test_default_timezone_string(self):
        self.assertIsInstance(DEFAULT_TIMEZONE, str)
        self.assertIn("Europe", DEFAULT_TIMEZONE)


# ---------------------------------------------------------------------------
# Statistical forecast unit tests (no API)
# ---------------------------------------------------------------------------


class TestStatisticalForecaster(unittest.TestCase):
    """Unit tests for ``ElectricityForecaster.simple_forecast``."""

    def setUp(self):
        if not _TOKEN:
            # Create a dummy forecaster pointing at a non-existent token;
            # we only test simple_forecast which doesn't need the API.
            # We monkey-patch __init__ to skip token validation.
            import unittest.mock as mock
            with mock.patch.dict(os.environ, {"ENTSOE_API_TOKEN": "dummy_for_testing"}):
                self.fc = ElectricityForecaster()
        else:
            self.fc = ElectricityForecaster(api_token=_TOKEN)
        self.series = _make_synthetic_series(200)

    def test_moving_average_returns_dataframe(self):
        result = self.fc.simple_forecast(self.series, periods=24, method="moving_average")
        self.assertIsNotNone(result)
        self.assertIsInstance(result, pd.DataFrame)
        self.assertIn("forecast", result.columns)
        self.assertIn("upper_bound", result.columns)
        self.assertIn("lower_bound", result.columns)

    def test_moving_average_correct_length(self):
        result = self.fc.simple_forecast(self.series, periods=48, method="moving_average")
        self.assertEqual(len(result), 48)

    def test_linear_trend_returns_dataframe(self):
        result = self.fc.simple_forecast(self.series, periods=24, method="linear")
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 24)

    def test_exponential_returns_dataframe(self):
        result = self.fc.simple_forecast(self.series, periods=12, method="exponential")
        self.assertIsNotNone(result)
        self.assertEqual(len(result), 12)

    def test_upper_above_lower(self):
        result = self.fc.simple_forecast(self.series, periods=24, method="moving_average")
        self.assertTrue((result["upper_bound"] >= result["lower_bound"]).all())

    def test_forecast_index_after_history(self):
        result = self.fc.simple_forecast(self.series, periods=24, method="moving_average")
        self.assertGreater(result.index[0], self.series.index[-1])

    def test_unknown_method_raises(self):
        with self.assertRaises(ValueError):
            self.fc.simple_forecast(self.series, periods=12, method="bad_method")

    def test_dataframe_input_accepted(self):
        df = self.series.to_frame("price")
        result = self.fc.simple_forecast(df, periods=12, method="moving_average")
        self.assertIsNotNone(result)

    def test_insufficient_data_returns_none(self):
        short = _make_synthetic_series(1)
        result = self.fc.simple_forecast(short, periods=12, method="moving_average")
        self.assertIsNone(result)


# ---------------------------------------------------------------------------
# Linear Regression unit tests (no API)
# ---------------------------------------------------------------------------


class TestLinearRegressionForecaster(unittest.TestCase):
    """Unit tests for ``LinearRegressionForecaster``."""

    def setUp(self):
        self.series = _make_synthetic_series(300)
        self.model = LinearRegressionForecaster(lag_hours=(24, 168))

    def test_fit_returns_self(self):
        result = self.model.fit(self.series)
        self.assertIs(result, self.model)

    def test_fit_sets_attributes(self):
        self.model.fit(self.series)
        self.assertIsNotNone(self.model.feature_names_)
        self.assertIsNone(self.model.last_trend_)  # trend is off by default
        self.assertIsNotNone(self.model.residual_std_)

    def test_forecast_df_correct_columns(self):
        self.model.fit(self.series)
        fc = self.model.forecast_df(24)
        self.assertIsInstance(fc, pd.DataFrame)
        self.assertSetEqual(set(fc.columns), {"forecast", "lower_bound", "upper_bound"})

    def test_forecast_df_correct_length(self):
        self.model.fit(self.series)
        fc = self.model.forecast_df(48)
        self.assertEqual(len(fc), 48)

    def test_confidence_interval_valid(self):
        self.model.fit(self.series)
        fc = self.model.forecast_df(24)
        self.assertTrue((fc["upper_bound"] >= fc["lower_bound"]).all())

    def test_predict_raises_if_not_fitted(self):
        fresh_model = LinearRegressionForecaster()
        with self.assertRaises(ValueError):
            fresh_model.predict(24)

    def test_insufficient_data_raises(self):
        tiny = _make_synthetic_series(5)
        with self.assertRaises(ValueError):
            self.model.fit(tiny)


# ---------------------------------------------------------------------------
# DataStructureInfo unit tests (no API)
# ---------------------------------------------------------------------------


class TestDataStructureInfo(unittest.TestCase):
    """Unit tests for the ``DataStructureInfo`` dataclass."""

    def _make_info(self, success: bool = True) -> DataStructureInfo:
        ts = pd.Timestamp("2024-01-01", tz=DEFAULT_TIMEZONE)
        return DataStructureInfo(
            success=success,
            country_code="FR",
            start=ts,
            end=ts + pd.Timedelta(hours=23),
            data_type="Series",
            shape=(24,),
            index_name="utc_timestamp",
            index_dtype="DatetimeIndex",
            value_dtype="float64",
            frequency="h",
            first_ts=ts,
            last_ts=ts + pd.Timedelta(hours=23),
            count=24,
            head=pd.DataFrame({"value": [1.0, 2.0]}),
            tail=pd.DataFrame({"value": [22.0, 23.0]}),
            statistics={"mean": 50.0, "min": 10.0, "max": 90.0},
        )

    def test_to_dict_returns_dict(self):
        info = self._make_info()
        d = info.to_dict()
        self.assertIsInstance(d, dict)
        self.assertEqual(d["country_code"], "FR")
        self.assertEqual(d["count"], 24)

    def test_to_dict_excludes_raw(self):
        info = self._make_info()
        d = info.to_dict()
        self.assertNotIn("raw", d)
        self.assertNotIn("head", d)

    def test_failed_info(self):
        info = self._make_info(success=False)
        self.assertFalse(info.success)


# ---------------------------------------------------------------------------
# Live API tests (skipped without token)
# ---------------------------------------------------------------------------


@unittest.skipIf(_SKIP_LIVE, _SKIP_MSG)
class TestEntsoeExplorerLive(unittest.TestCase):
    """Integration tests that call the live ENTSO-E API."""

    def setUp(self):
        self.explorer = EntsoeDataExplorer(api_token=_TOKEN)
        self.end = pd.Timestamp.now(tz=DEFAULT_TIMEZONE) - timedelta(days=7)
        self.start = self.end - timedelta(days=1)

    def test_fetch_fr_prices_success(self):
        result = self.explorer.fetch_day_ahead_prices("FR", start=self.start, end=self.end)
        self.assertTrue(result.success, msg=f"API error: {result.error}")
        self.assertGreater(result.count, 0)

    def test_fetch_returns_data_structure_info(self):
        result = self.explorer.fetch_day_ahead_prices("FR", start=self.start, end=self.end)
        self.assertIsInstance(result, DataStructureInfo)

    def test_fetch_with_raw(self):
        result = self.explorer.fetch_day_ahead_prices(
            "FR", start=self.start, end=self.end, include_raw=True
        )
        self.assertTrue(result.success)
        self.assertIsNotNone(result.raw)
        self.assertGreater(len(result.raw), 0)

    def test_statistics_populated(self):
        result = self.explorer.fetch_day_ahead_prices("FR", start=self.start, end=self.end)
        self.assertTrue(result.success)
        self.assertIn("mean", result.statistics)
        self.assertGreater(result.statistics["mean"], 0)

    def test_invalid_country_returns_error(self):
        result = self.explorer.fetch_day_ahead_prices("ZZ", start=self.start, end=self.end)
        self.assertFalse(result.success)
        self.assertIsNotNone(result.error)

    def test_country_code_normalised_to_upper(self):
        result = self.explorer.fetch_day_ahead_prices("fr", start=self.start, end=self.end)
        self.assertEqual(result.country_code, "FR")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


if __name__ == "__main__":
    print("=" * 60)
    print("ENTSO-E API & Model Tests")
    print("=" * 60)
    if _SKIP_LIVE:
        print("⚠  Live API tests will be SKIPPED (ENTSOE_API_TOKEN not set)")
    else:
        print(f"✓  Token found: {_TOKEN[:8]}...{_TOKEN[-4:]}")  # type: ignore[index]
    print()
    unittest.main(verbosity=2)
