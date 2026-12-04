"""Project-wide constants and defaults."""

from __future__ import annotations


#: ENTSO-E publishes all timestamps in Central European Time (CET/CEST).
#: We normalise everything to this tz internally.
DEFAULT_TIMEZONE: str = "Europe/Brussels"


#: Two-letter area codes accepted by ``EntsoePandasClient.query_day_ahead_prices``.
#: Source: https://transparency.entsoe.eu/content/static_content/Static%20content/
#:         web%20api/Guide.html#_areas
SUPPORTED_COUNTRIES: list[str] = [
    "AT",  # Austria
    "BE",  # Belgium
    "BG",  # Bulgaria
    "HR",  # Croatia
    "CZ",  # Czech Republic
    "DE",  # Germany
    "EE",  # Estonia
    "ES",  # Spain
    "FI",  # Finland
    "FR",  # France
    "GR",  # Greece
    "HU",  # Hungary
    "IE",  # Ireland
    "IT",  # Italy
    "LT",  # Lithuania
    "LV",  # Latvia
    "NL",  # Netherlands
    "NO",  # Norway
    "PL",  # Poland
    "PT",  # Portugal
    "RO",  # Romania
    "RS",  # Serbia
    "SE",  # Sweden
    "SI",  # Slovenia
    "SK",  # Slovakia
    "UK",  # United Kingdom
]

#: Country used when none is specified.
DEFAULT_COUNTRY: str = "FR"


#: How many times to retry a failed API call before giving up.
DEFAULT_RETRY_COUNT: int = 3

#: Initial back-off delay (seconds) before the first retry.
#: Subsequent retries use exponential back-off: delay * 2^attempt.
DEFAULT_RETRY_DELAY: float = 2.0

#: HTTP error codes that are considered transient and worth retrying.
RETRYABLE_HTTP_CODES: tuple[str, ...] = ("502", "503", "504")


#: Default number of hourly periods to forecast ahead.
DEFAULT_FORECAST_PERIODS: int = 48

#: Default z-score multiplier for 95 % confidence intervals.
CONFIDENCE_Z_95: float = 1.96

#: Default z-score multiplier for 90 % confidence intervals.
CONFIDENCE_Z_90: float = 1.645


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
