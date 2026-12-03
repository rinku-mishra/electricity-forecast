"""
scripts/fetch_history.py
=========================
Download multi-year hourly day-ahead prices and cache them to parquet.

For each zone the script pulls prices from ``--start`` (default 2023-01-01)
in monthly chunks, aggregates 15-minute prices to hourly means, writes
``data/prices_<ZONE>.parquet`` and validates the result (gaps, duplicate
hours, DST artefacts).  Re-running only downloads the new days.

Usage
-----
    # All Norwegian zones from 2023 (default)
    python scripts/fetch_history.py

    # One zone, full re-download
    python scripts/fetch_history.py --zones NO_2 --refresh

Exit status is 1 if any zone fails validation.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_PROJECT_ROOT / ".env")

from electricity_forecast.config import HISTORY_START, NORWAY_ZONES  # noqa: E402
from electricity_forecast.data import EntsoeDataExplorer  # noqa: E402
from electricity_forecast.data.history import update_price_cache, validate_hourly  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--zones", nargs="+", default=NORWAY_ZONES,
                        help="Bidding zones (default: NO_1 … NO_5)")
    parser.add_argument("--start", default=HISTORY_START, help=f"First day (default {HISTORY_START})")
    parser.add_argument("--end", default=None,
                        help="Exclusive end day (default: day after tomorrow)")
    parser.add_argument("--refresh", action="store_true", help="Re-download the whole window")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s",
                        datefmt="%H:%M:%S")
    logging.getLogger("entsoe").setLevel(logging.WARNING)

    explorer = EntsoeDataExplorer()
    all_ok = True
    for zone in args.zones:
        series, path = update_price_cache(
            explorer, zone.upper(), start=args.start, end=args.end, refresh=args.refresh
        )
        report = validate_hourly(series, zone.upper())
        print(f"{report.summary()}  →  {path.relative_to(_PROJECT_ROOT)}")
        for lo, hi in report.gaps[:10]:
            print(f"    gap: {lo} → {hi}")
        all_ok &= report.ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
