"""
scripts/fetch_fundamentals.py
==============================
Cache the fundamental drivers used alongside prices:

* NVE weekly reservoir filling for NO1–NO5 (open API, always fetched)
* Daily mean temperature per zone: MET Norway Frost station data when
  FROST_CLIENT_ID is set, otherwise the Open-Meteo ERA5 archive (no key)
* ENTSO-E actual load (consumption) per zone, with ``--with-load``
  (slow: about four minutes per zone and year)

Usage
-----
    python scripts/fetch_fundamentals.py
    python scripts/fetch_fundamentals.py --with-load
    python scripts/fetch_fundamentals.py --zones NO_2 --start 2023-01-01
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(_PROJECT_ROOT / ".env")

from electricity_forecast.config import HISTORY_START, NORWAY_ZONES  # noqa: E402
from electricity_forecast.data import frost, openmeteo  # noqa: E402
from electricity_forecast.data.nve import load_reservoir, update_reservoir_cache  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Cache reservoir, temperature and load data.")
    parser.add_argument("--zones", nargs="+", default=NORWAY_ZONES)
    parser.add_argument("--start", default=HISTORY_START)
    parser.add_argument("--with-load", action="store_true", help="Also fetch ENTSO-E actual load")
    args = parser.parse_args()

    path = update_reservoir_cache()
    print(f"NVE reservoir → {path.relative_to(_PROJECT_ROOT)}")
    for zone in args.zones:
        df = load_reservoir(zone)
        last = df.iloc[-1]
        print(f"  {zone}: {len(df)} weeks, latest week ending {last.week_end:%Y-%m-%d}: "
              f"{last.filling:.1%} full ({last.dev_pp:+.1f} pp vs median)")

    today = pd.Timestamp.now().normalize()
    if os.getenv("FROST_CLIENT_ID"):
        source, update = "Frost", frost.update_temperature_cache
        end = (today + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    else:
        source, update = "Open-Meteo ERA5", openmeteo.update_temperature_cache
        end = (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")  # archive ends near today
    start = (pd.Timestamp(args.start) - pd.Timedelta(days=31)).strftime("%Y-%m-%d")
    for zone in args.zones:
        p = update(zone, start, end)
        print(f"{source} temperature {zone} → {p.relative_to(_PROJECT_ROOT)}")

    if args.with_load:
        from entsoe import EntsoePandasClient

        from electricity_forecast.data.consumption import fetch_load, save_load

        client = EntsoePandasClient(api_key=os.environ["ENTSOE_API_TOKEN"], retry_count=5, retry_delay=30)
        for zone in args.zones:
            s = fetch_load(client, zone, args.start)
            p = save_load(s, zone)
            print(f"ENTSO-E load {zone}: {len(s)} hours → {p.relative_to(_PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
