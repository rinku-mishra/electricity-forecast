"""
electricity_forecast
====================
European electricity market data fetching and forecasting toolkit,
built on top of the ENTSO-E Transparency Platform API.

Public surface
--------------
- config          : project-wide constants and settings
- data            : ENTSO-E API client and data-structure types
- models          : forecasting model implementations

Quick start
-----------
>>> from electricity_forecast.data import EntsoeDataExplorer
>>> explorer = EntsoeDataExplorer()           # reads ENTSOE_API_TOKEN from env
>>> result = explorer.fetch_day_ahead_prices("FR")
>>> print(result.statistics)

Streamlit dashboard
-------------------
    streamlit run app/main.py

CLI data explorer
-----------------
    python -m electricity_forecast.data.entsoe_client --country FR --days-span 3
"""

from __future__ import annotations

__version__ = "1.0.0"
__author__ = "Rinku"
__all__ = ["__version__", "__author__"]
