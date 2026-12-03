"""Smoke tests: every dashboard page renders without an exception."""

from __future__ import annotations

import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGES = ["views/reservoirs.py", "views/temperature.py", "views/backtest.py"]


class TestDashboard(unittest.TestCase):
    def setUp(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ImportError:  # pragma: no cover
            self.skipTest("streamlit not installed")
        if not list((ROOT / "data").glob("prices_*.parquet")):
            self.skipTest("No cached prices; run scripts/fetch_history.py")
        self.at = AppTest.from_file(str(ROOT / "app" / "main.py"), default_timeout=600)

    def test_pages_render(self):
        self.at.run()
        self.assertFalse(self.at.exception, "overview")
        for page in PAGES:
            with self.subTest(page=page):
                self.at.switch_page(page)
                self.at.run()
                self.assertFalse(self.at.exception, [e.value for e in self.at.exception])
                self.assertTrue(self.at.title)


if __name__ == "__main__":
    unittest.main(verbosity=2)
