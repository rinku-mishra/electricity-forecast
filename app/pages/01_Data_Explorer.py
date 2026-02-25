"""
app/pages/01_Data_Explorer.py – ENTSO-E Data Explorer Page
============================================================
Streamlit page: fetch day-ahead electricity prices, inspect data
structure, view statistics, plot the price series, and run a quick
moving-average forecast.

Performance notes
-----------------
* API calls are cached with ``@st.cache_data(ttl=300)`` (5 min).
  Re-fetching the same country/date range within that window is instant.
* The ``EntsoeDataExplorer`` client object is cached as a resource
  (``@st.cache_resource``) so we do not re-create it on every re-render.
"""

from __future__ import annotations

import os
import sys
from datetime import timedelta

# ── Path bootstrap ───────────────────────────────────────────────────────────
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from electricity_forecast.config import (
    CACHE_TTL_SECONDS,
    CHART_COLOURS,
    DEFAULT_COUNTRY,
    DEFAULT_TIMEZONE,
    SUPPORTED_COUNTRIES,
)
from electricity_forecast.data import DataStructureInfo, EntsoeDataExplorer

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Data Explorer · Electricity Forecast",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Shared CSS (duplicated so the page works standalone too) ─────────────────
st.markdown(
    """
<style>
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
        border-radius: 8px; padding: 1rem 1.2rem;
    }
    div[data-testid="stMetricValue"] { color: #cae0f4; }
    div[data-testid="stMetricLabel"] { color: #a8c8e8; }
    .status-ok  { color: #06d6a0; font-weight: 600; }
    .status-err { color: #ef476f; font-weight: 600; }
    .section-header { border-bottom: 2px solid #2d5a87; padding-bottom: 0.4rem; margin: 1.5rem 0 1rem 0; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------


@st.cache_resource
def _get_explorer() -> EntsoeDataExplorer | None:
    """
    Return a cached ``EntsoeDataExplorer`` instance.

    Cached as a *resource* (singleton per session) so we avoid
    re-initialising the client on every widget interaction.
    """
    token = os.getenv("ENTSOE_API_TOKEN")
    if not token:
        return None
    try:
        return EntsoeDataExplorer(api_token=token)
    except Exception:
        return None


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_prices(
    country: str,
    start_str: str,
    end_str: str,
    include_raw: bool,
) -> DataStructureInfo:
    """
    Cached wrapper around ``EntsoeDataExplorer.fetch_day_ahead_prices``.

    Parameters are strings (not Timestamps) so Streamlit can hash them
    reliably across re-renders.
    """
    explorer = _get_explorer()
    if explorer is None:
        # Return a failed DataStructureInfo without raw data
        ts = pd.Timestamp.now(tz=DEFAULT_TIMEZONE)
        from electricity_forecast.data.entsoe_client import _build_error_info
        return _build_error_info("??", ts, ts, "ENTSOE_API_TOKEN not set.")

    start = pd.Timestamp(start_str)
    end = pd.Timestamp(end_str)
    return explorer.fetch_day_ahead_prices(
        country, start=start, end=end, include_raw=include_raw
    )


# ---------------------------------------------------------------------------
# Render helpers
# ---------------------------------------------------------------------------


def _render_sidebar() -> tuple[str, int, int, bool]:
    """Render sidebar controls and return (country, days_ago_end, days_span, include_raw)."""
    token = os.getenv("ENTSOE_API_TOKEN")
    if token:
        st.sidebar.markdown('<span class="status-ok">✓ Token configured</span>', unsafe_allow_html=True)
    else:
        st.sidebar.markdown('<span class="status-err">❌ Token not set</span>', unsafe_allow_html=True)
        st.sidebar.caption("Set ENTSOE_API_TOKEN in `.env` or environment.")

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Query parameters")

    country = st.sidebar.selectbox(
        "Country",
        options=SUPPORTED_COUNTRIES,
        index=SUPPORTED_COUNTRIES.index(DEFAULT_COUNTRY) if DEFAULT_COUNTRY in SUPPORTED_COUNTRIES else 0,
        help="Two-letter ENTSO-E area code.",
    )
    days_ago_end = st.sidebar.slider(
        "End date (days ago)",
        min_value=1, max_value=365, value=7,
        help="Query window ends this many days before today.",
    )
    days_span = st.sidebar.slider(
        "Span (days)",
        min_value=1, max_value=30, value=1,
        help="Number of days to fetch.",
    )
    include_raw = st.sidebar.checkbox(
        "Include raw data",
        value=True,
        help="Required for the Chart and Forecast tabs.",
    )
    return country, days_ago_end, days_span, include_raw


def _render_structure(info: DataStructureInfo) -> None:
    """Render the data-structure metrics and sample rows."""
    st.markdown('<h3 class="section-header">Data structure</h3>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Type", info.data_type)
    c2.metric("Points", info.count)
    c3.metric("Shape", str(info.shape))
    c4.metric("Frequency", info.frequency or "—")

    st.markdown("**Index**")
    st.code(
        f"name={info.index_name}  dtype={info.index_dtype}\n"
        f"First: {info.first_ts}\nLast:  {info.last_ts}"
    )

    with st.expander("First 10 rows", expanded=True):
        st.dataframe(info.head, use_container_width=True, hide_index=True)
    with st.expander("Last 10 rows"):
        st.dataframe(info.tail, use_container_width=True, hide_index=True)

    # Download button for full raw data
    if info.raw is not None:
        raw_df = info.raw.to_frame("price_eur_mwh") if isinstance(info.raw, pd.Series) else info.raw
        csv = raw_df.to_csv()
        st.download_button(
            "⬇ Download CSV",
            data=csv,
            file_name=f"{info.country_code}_day_ahead_prices_{info.start.date()}_{info.end.date()}.csv",
            mime="text/csv",
        )


def _render_statistics(info: DataStructureInfo) -> None:
    """Render descriptive statistics as metric tiles."""
    if not info.statistics:
        st.info("No numeric statistics for this response type.")
        return
    st.markdown('<h3 class="section-header">Statistics (EUR/MWh)</h3>', unsafe_allow_html=True)
    cols = st.columns(len(info.statistics))
    for col, (name, value) in zip(cols, info.statistics.items()):
        col.metric(name.capitalize(), f"{value:.2f}")


def _render_chart(info: DataStructureInfo) -> None:
    """Render an interactive Plotly price chart."""
    if info.raw is None or info.count == 0:
        st.warning('Tick **"Include raw data"** in the sidebar, then re-fetch.')
        return

    try:
        import plotly.graph_objects as go
    except ImportError:
        st.warning("Install plotly for charts: `pip install plotly`")
        return

    raw = info.raw
    series = raw if isinstance(raw, pd.Series) else raw.iloc[:, 0]
    if series is None or len(series) == 0:
        st.warning("No numeric series to plot.")
        return

    df = series.reset_index()
    df.columns = ["time", "value"]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["time"],
            y=df["value"],
            mode="lines+markers",
            name="Price (€/MWh)",
            line=dict(color=CHART_COLOURS[0], width=2),
            marker=dict(size=4),
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br><b>%{y:.2f} €/MWh</b><extra></extra>",
        )
    )
    fig.update_layout(
        title=f"Day-ahead prices — {info.country_code}",
        xaxis_title="Time",
        yaxis_title="Price (€/MWh)",
        template="plotly_white",
        height=420,
        margin=dict(l=60, r=40, t=50, b=60),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_forecast(info: DataStructureInfo) -> None:
    """Render a quick moving-average forecast on the fetched data."""
    if info.raw is None or info.count == 0:
        st.warning('Tick **"Include raw data"** in the sidebar and re-fetch to enable forecast.')
        return

    try:
        import plotly.graph_objects as go
        from electricity_forecast.models import ElectricityForecaster
    except ImportError as e:
        st.error(f"Import error: {e}")
        return

    series = info.raw if isinstance(info.raw, pd.Series) else info.raw.iloc[:, 0]

    col1, col2 = st.columns([3, 1])
    with col2:
        method = st.selectbox(
            "Method",
            options=["moving_average", "linear", "exponential"],
            help="Baseline statistical forecast method.",
        )
        periods = st.slider("Horizon (hours)", min_value=6, max_value=96, value=48, step=6)

    with col1:
        try:
            import os as _os
            fc = ElectricityForecaster(api_token=_os.getenv("ENTSOE_API_TOKEN"))
            forecast = fc.simple_forecast(series, periods=periods, method=method)
        except Exception as e:
            st.error(f"Forecast error: {e}")
            return

        if forecast is None:
            st.warning("Forecast could not be generated (not enough data points).")
            return

        hist = series.reset_index()
        hist.columns = ["time", "value"]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist["time"], y=hist["value"],
            mode="lines", name="History",
            line=dict(color=CHART_COLOURS[0], width=2),
        ))
        fig.add_trace(go.Scatter(
            x=forecast.index, y=forecast["forecast"],
            mode="lines", name=f"Forecast ({method.replace('_', ' ').title()})",
            line=dict(color=CHART_COLOURS[1], dash="dash", width=2),
        ))
        # Confidence band (upper trace first, then lower with fill)
        fig.add_trace(go.Scatter(
            x=forecast.index, y=forecast["upper_bound"],
            mode="lines", line=dict(width=0), showlegend=False,
            hoverinfo="skip",
        ))
        fig.add_trace(go.Scatter(
            x=forecast.index, y=forecast["lower_bound"],
            mode="lines", line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(162,59,114,0.15)",
            name="95 % CI",
        ))
        fig.update_layout(
            title=f"Price forecast — next {periods} h ({info.country_code})",
            xaxis_title="Time",
            yaxis_title="Price (€/MWh)",
            template="plotly_white",
            height=420,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Forecast table"):
            st.dataframe(forecast.round(2), use_container_width=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    st.title("📊 Data Explorer")
    st.caption(
        "Fetch and inspect day-ahead electricity prices from the "
        "[ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)."
    )

    country, days_ago_end, days_span, include_raw = _render_sidebar()

    if not os.getenv("ENTSOE_API_TOKEN"):
        st.info("Configure `ENTSOE_API_TOKEN` in `.env` to use the dashboard.")
        return

    # ── Fetch button ─────────────────────────────────────────────────────────
    if st.sidebar.button("🔍 Fetch prices", type="primary", use_container_width=True):
        end = pd.Timestamp.now(tz=DEFAULT_TIMEZONE) - timedelta(days=days_ago_end)
        start = end - timedelta(days=days_span)
        with st.spinner(f"Fetching {country} prices from ENTSO-E…"):
            result = _fetch_prices(
                country,
                start_str=str(start),
                end_str=str(end),
                include_raw=include_raw,
            )
        st.session_state["explorer_result"] = result

    # ── Results ───────────────────────────────────────────────────────────────
    if "explorer_result" not in st.session_state:
        st.info("Choose a country and date range in the sidebar, then click **Fetch prices**.")
        return

    result: DataStructureInfo = st.session_state["explorer_result"]

    if not result.success:
        st.error(f"❌ {result.error}")
        return

    st.success(
        f"✓ **{result.count}** hourly points for **{result.country_code}** "
        f"({result.start.date()} → {result.end.date()})"
    )

    tab1, tab2, tab3, tab4 = st.tabs(["📋 Structure", "📈 Statistics", "📉 Chart", "🔮 Forecast"])
    with tab1:
        _render_structure(result)
    with tab2:
        _render_statistics(result)
    with tab3:
        _render_chart(result)
    with tab4:
        _render_forecast(result)


if __name__ == "__main__":
    main()
