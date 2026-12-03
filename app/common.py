"""
app/common.py
==============
Shared data access and chart styling for the dashboard pages.

The findings pages read the local caches in ``data/`` (written by
``scripts/fetch_history.py`` and ``scripts/fetch_fundamentals.py``), so they
need no API token at view time.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from electricity_forecast.config import NORWAY_TIMEZONE, NORWAY_ZONE_NAMES, NORWAY_ZONES  # noqa: E402
from electricity_forecast.data.history import DATA_DIR, cache_path, load_prices  # noqa: E402

#: Categorical palette in fixed order (same as the static charts).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ZONE_COLORS = dict(zip(NORWAY_ZONES, SERIES))
SEASON_COLORS = {"winter": SERIES[0], "summer": SERIES[1]}
TEXT = "#191919"
MUTED = "#666666"
GRID = "#e6e6e6"


def short(zone: str) -> str:
    """'NO_1' -> 'NO1 Oslo'."""
    name = NORWAY_ZONE_NAMES.get(zone, zone)
    return zone.replace("_", "") + " " + name.split(" ", 1)[1].split(" (")[0] if " " in name else zone


# ---------------------------------------------------------------------------
# Cached data loaders
# ---------------------------------------------------------------------------


def available_zones() -> list[str]:
    return [z for z in NORWAY_ZONES if cache_path(z).exists()]


@st.cache_data(show_spinner=False)
def prices(zone: str) -> pd.Series:
    return load_prices(zone, tz=NORWAY_TIMEZONE)


@st.cache_data(show_spinner=False)
def all_prices() -> pd.DataFrame:
    return pd.DataFrame({z: prices(z) for z in available_zones()})


@st.cache_data(show_spinner=False)
def reservoir(zone: str) -> Optional[pd.DataFrame]:
    from electricity_forecast.data.nve import load_reservoir

    try:
        return load_reservoir(zone)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def temperature(zone: str) -> Optional[pd.Series]:
    from electricity_forecast.seasonal import load_temperature

    try:
        return load_temperature(zone)
    except FileNotFoundError:
        return None


@st.cache_data(show_spinner=False)
def consumption(zone: str) -> Optional[pd.Series]:
    from electricity_forecast.data.consumption import load_cache_path, load_consumption

    return load_consumption(zone) if load_cache_path(zone).exists() else None


def require_prices() -> list[str]:
    """Stop the page with setup instructions when no price cache exists."""
    zones = available_zones()
    if not zones:
        st.warning("No cached prices found in `data/`.")
        st.markdown(
            "Fetch them once (needs an `ENTSOE_API_TOKEN` in `.env`):\n"
            "```bash\npython scripts/fetch_history.py\n"
            "python scripts/fetch_fundamentals.py --with-load\n```"
        )
        st.stop()
    return zones


# ---------------------------------------------------------------------------
# Plotly styling
# ---------------------------------------------------------------------------


def style(fig: go.Figure, height: int = 420, y_title: str = "", x_title: str = "",
          hover: str = "x unified") -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        font=dict(color=TEXT, size=13),
        hovermode=hover,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title=None),
        hoverlabel=dict(bgcolor="white", font_color=TEXT),
    )
    fig.update_xaxes(showgrid=False, linecolor="#cccccc", title=x_title or None,
                     title_font_color=MUTED, tickfont_color=MUTED)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, title=y_title or None,
                     title_font_color=MUTED, tickfont_color=MUTED)
    return fig


def source(text: str) -> None:
    st.caption(f"Source: {text}")


def data_coverage() -> str:
    df = all_prices()
    return f"{df.index.min():%d %b %Y} – {df.index.max():%d %b %Y}"


__all__ = [
    "DATA_DIR", "GRID", "MUTED", "NORWAY_TIMEZONE", "NORWAY_ZONES", "SEASON_COLORS", "SERIES",
    "TEXT", "ZONE_COLORS", "all_prices", "available_zones", "consumption", "data_coverage",
    "prices", "require_prices", "reservoir", "short", "source", "style", "temperature",
]
