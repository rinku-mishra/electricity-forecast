"""
app/main.py – Norway power prices dashboard
=============================================
Launch from the project root:

    streamlit run app/main.py

Findings pages read the local caches in ``data/`` (fill them with
``scripts/fetch_history.py`` and ``scripts/fetch_fundamentals.py --with-load``)
and need no API token. The live tools query ENTSO-E directly and need
``ENTSOE_API_TOKEN`` in ``.env``.
"""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
for p in (APP_DIR, APP_DIR.parent):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402
from dotenv import load_dotenv  # noqa: E402

load_dotenv(APP_DIR.parent / ".env")

st.set_page_config(page_title="Norway power prices", page_icon="⚡", layout="wide")

views = APP_DIR / "views"
nav = st.navigation({
    "Findings": [
        st.Page(views / "overview.py", title="Five price zones", icon="🗺️", default=True),
        st.Page(views / "reservoirs.py", title="Reservoirs", icon="💧", url_path="reservoirs"),
        st.Page(views / "temperature.py", title="Temperature", icon="🌡️", url_path="temperature"),
        st.Page(views / "backtest.py", title="Forecast backtest", icon="📉", url_path="backtest"),
    ],
    "Live tools (API token)": [
        st.Page(views / "live_explorer.py", title="Live data explorer", icon="🔎", url_path="explorer"),
        st.Page(views / "lr_forecast.py", title="Regression forecast", icon="📈", url_path="forecast"),
    ],
})
st.sidebar.caption(
    "Data: ENTSO-E Transparency Platform, NVE, Open-Meteo (ERA5). "
    "[Source code](https://github.com/rinku-mishra/electricity-forecast)"
)
nav.run()
