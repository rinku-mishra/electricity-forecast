"""
electricity_forecast.config
============================
Centralised project-wide constants and default settings.

All tunable parameters live here so that the rest of the codebase
can stay free of magic strings and numbers.

Developer note
--------------
Runtime secrets (API tokens, etc.) must **never** be added here;
use environment variables or a `.env` file instead.
"""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Timezone
# ---------------------------------------------------------------------------

#: ENTSO-E publishes all timestamps in Central European Time (CET/CEST).
#: We normalise everything to this tz internally.
DEFAULT_TIMEZONE: str = "Europe/Brussels"

# ---------------------------------------------------------------------------
# Bidding zones supported by the day-ahead price endpoint
# ---------------------------------------------------------------------------

#: Norwegian bidding zones (elspot areas). Prices are set per zone; the
#: country-level code "NO" returns no day-ahead data.
NORWAY_ZONES: list[str] = ["NO_1", "NO_2", "NO_3", "NO_4", "NO_5"]

#: Human-readable names for the Norwegian zones (by main city / region).
NORWAY_ZONE_NAMES: dict[str, str] = {
    "NO_1": "NO1 Oslo (East)",
    "NO_2": "NO2 Kristiansand (South-West)",
    "NO_3": "NO3 Trondheim (Central)",
    "NO_4": "NO4 Tromsø (North)",
    "NO_5": "NO5 Bergen (West)",
}

#: Bidding-zone codes accepted by ``EntsoePandasClient.query_day_ahead_prices``.
#: Day-ahead prices are published per *bidding zone*, not per country, so
#: countries split into several zones (NO, SE, DK, IT) are listed by zone and
#: Germany uses the joint DE-LU zone. Country codes such as "DE", "NO", "SE",
#: "DK" and "IT" return ``NoMatchingDataError``. Great Britain left the
#: ENTSO-E day-ahead coupling after Brexit and is not available.
#: Source: entsoe-py ``entsoe.mappings.Area``.
SUPPORTED_COUNTRIES: list[str] = [
    "AT",  # Austria
    "BE",  # Belgium
    "BG",  # Bulgaria
    "CH",  # Switzerland
    "CZ",  # Czech Republic
    "DE_LU",  # Germany + Luxembourg
    "DK_1",  # Denmark West
    "DK_2",  # Denmark East
    "EE",  # Estonia
    "ES",  # Spain
    "FI",  # Finland
    "FR",  # France
    "GR",  # Greece
    "HR",  # Croatia
    "HU",  # Hungary
    "IE_SEM",  # Ireland (Single Electricity Market)
    "IT_NORD",  # Italy North
    "IT_CNOR",  # Italy Centre-North
    "IT_CSUD",  # Italy Centre-South
    "IT_SUD",  # Italy South
    "IT_SICI",  # Italy Sicily
    "IT_SARD",  # Italy Sardinia
    "LT",  # Lithuania
    "LV",  # Latvia
    "NL",  # Netherlands
    *NORWAY_ZONES,  # Norway
    "PL",  # Poland
    "PT",  # Portugal
    "RO",  # Romania
    "RS",  # Serbia
    "SE_1",  # Sweden Luleå
    "SE_2",  # Sweden Sundsvall
    "SE_3",  # Sweden Stockholm
    "SE_4",  # Sweden Malmö
    "SI",  # Slovenia
    "SK",  # Slovakia
]

#: Country used when none is specified.
DEFAULT_COUNTRY: str = "FR"

# ---------------------------------------------------------------------------
# Local data cache
# ---------------------------------------------------------------------------

#: Directory (relative to the project root) holding cached parquet files.
DATA_DIR_NAME: str = "data"

#: First date of the long price history cache.
HISTORY_START: str = "2023-01-01"

#: Timezone used for Norwegian delivery days (same offsets as Brussels).
NORWAY_TIMEZONE: str = "Europe/Oslo"

# ---------------------------------------------------------------------------
# API retry policy
# ---------------------------------------------------------------------------

#: How many times to retry a failed API call before giving up.
DEFAULT_RETRY_COUNT: int = 3

#: Initial back-off delay (seconds) before the first retry.
#: Subsequent retries use exponential back-off: delay * 2^attempt.
DEFAULT_RETRY_DELAY: float = 2.0

#: HTTP error codes that are considered transient and worth retrying.
RETRYABLE_HTTP_CODES: tuple[str, ...] = ("502", "503", "504")

# ---------------------------------------------------------------------------
# Forecasting defaults
# ---------------------------------------------------------------------------

#: Default number of hourly periods to forecast ahead.
DEFAULT_FORECAST_PERIODS: int = 48

#: Default z-score multiplier for 95 % confidence intervals.
CONFIDENCE_Z_95: float = 1.96

#: Default z-score multiplier for 90 % confidence intervals.
CONFIDENCE_Z_90: float = 1.645

# ---------------------------------------------------------------------------
# Dashboard / UI
# ---------------------------------------------------------------------------

#: Plotly colour palette used consistently across all charts.
CHART_COLOURS: list[str] = [
    "#2E86AB",  # blue  – history / primary series
    "#A23B72",  # magenta – forecast / secondary series
    "#F18F01",  # amber – tertiary series / load
    "#06A77D",  # teal – actual / success
    "#D90429",  # red   – alert / error
]

#: Streamlit cache TTL (seconds) for ENTSO-E API responses.
#: Day-ahead prices are published once per day (~12:00 CET), so 5 min
#: is a reasonable balance between freshness and API load.
CACHE_TTL_SECONDS: int = 300
