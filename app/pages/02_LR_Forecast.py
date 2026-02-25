"""
app/pages/02_LR_Forecast.py – Linear Regression Forecast Page
==============================================================
Streamlit page: fetch ENTSO-E time series, train a Linear Regression
model with time-series feature engineering, and display the forecast
with confidence intervals.

Model features
--------------
* Trend (integer time index)
* Hour-of-day encoded as sin/cos (cyclic)
* Day-of-week
* Lag-24 h (same hour, previous day)
* Lag-168 h (same hour, previous week)

Cached API calls
----------------
``@st.cache_data(ttl=300)`` means ENTSO-E is queried at most once per
5 minutes for the same country + date range, making sidebar interactions
near-instant after the first fetch.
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
from electricity_forecast.models.linear_regression import LinearRegressionForecaster

# Try to import the ENTSO-E client helpers
try:
    from electricity_forecast.models.statistical import ElectricityForecaster
    from electricity_forecast.data.entsoe_client import EntsoeDataExplorer, _ensure_tz
    _CLIENT_AVAILABLE = True
except ImportError:
    _CLIENT_AVAILABLE = False

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LR Forecast · Electricity Forecast",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border-radius: 8px; padding: 1rem 1.2rem;
    }
    div[data-testid="stMetricValue"] { color: #cae0f4; }
    div[data-testid="stMetricLabel"] { color: #a8c8e8; }
    .status-ok  { color: #06d6a0; font-weight: 600; }
    .status-err { color: #ef476f; font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------


@st.cache_resource
def _get_explorer() -> "EntsoeDataExplorer | None":
    token = os.getenv("ENTSOE_API_TOKEN")
    if not token or not _CLIENT_AVAILABLE:
        return None
    try:
        return EntsoeDataExplorer(api_token=token)
    except Exception:
        return None


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_series(
    country: str,
    data_type: str,     # "Day-ahead prices" | "Load forecast"
    start_str: str,
    end_str: str,
) -> "pd.Series | None":
    """
    Fetch and cache a time series from ENTSO-E.

    Returns a tz-aware ``pd.Series`` or ``None`` on failure.
    """
    explorer = _get_explorer()
    if explorer is None:
        return None

    start = pd.Timestamp(start_str)
    end = pd.Timestamp(end_str)

    try:
        if data_type == "Day-ahead prices":
            info = explorer.fetch_day_ahead_prices(country, start=start, end=end, include_raw=True)
            if info.success and info.raw is not None:
                raw = info.raw
                return raw if isinstance(raw, pd.Series) else raw.iloc[:, 0]
        else:
            # Load forecast – use the raw ENTSO-E client directly
            start_ts = _ensure_tz(start)
            end_ts = _ensure_tz(end)
            load = explorer._client.query_load_forecast(country, start=start_ts, end=end_ts)
            if load is not None and len(load) > 0:
                return load.squeeze() if isinstance(load, pd.DataFrame) else load
    except Exception as exc:
        st.error(f"API error: {exc}")
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    st.title("📈 Linear Regression Forecast")
    st.caption(
        "Fetch ENTSO-E data, train a Linear Regression model with engineered "
        "time-series features, and forecast up to 7 days ahead."
    )

    # ── Token check ──────────────────────────────────────────────────────────
    token = os.getenv("ENTSOE_API_TOKEN")
    if not token:
        st.sidebar.markdown('<span class="status-err">❌ Token not set</span>', unsafe_allow_html=True)
        st.info("Configure `ENTSOE_API_TOKEN` in `.env` to use this page.")
        return
    st.sidebar.markdown('<span class="status-ok">✓ Token configured</span>', unsafe_allow_html=True)

    # ── Sidebar controls ─────────────────────────────────────────────────────
    st.sidebar.markdown("---")
    st.sidebar.markdown("### Query & model")
    country = st.sidebar.selectbox(
        "Country",
        options=SUPPORTED_COUNTRIES,
        index=SUPPORTED_COUNTRIES.index(DEFAULT_COUNTRY) if DEFAULT_COUNTRY in SUPPORTED_COUNTRIES else 0,
    )
    data_type = st.sidebar.radio(
        "Data type",
        ["Day-ahead prices", "Load forecast"],
        index=0,
    )
    days_back = st.sidebar.slider(
        "History (days)",
        min_value=3, max_value=60, value=14,
        help="How many days of history to fetch and train on.",
    )
    forecast_hours = st.sidebar.slider(
        "Forecast horizon (hours)",
        min_value=6, max_value=168, value=48, step=6,
        help="Number of hours to predict ahead (max 7 days = 168 h).",
    )

    y_label = "Price (€/MWh)" if data_type == "Day-ahead prices" else "Load (MW)"

    # ── Fetch button ─────────────────────────────────────────────────────────
    if st.sidebar.button("🚀 Fetch & forecast", type="primary", use_container_width=True):
        end = pd.Timestamp.now(tz=DEFAULT_TIMEZONE) - timedelta(days=1)
        start = end - timedelta(days=days_back)
        with st.spinner(f"Fetching {country} {data_type.lower()} from ENTSO-E…"):
            series = _fetch_series(country, data_type, str(start), str(end))

        if series is None or len(series) < 24:
            st.session_state["lr_error"] = (
                "No data or fewer than 24 points returned. "
                "Try another country or a longer history window."
            )
            st.session_state["lr_series"] = None
        else:
            st.session_state["lr_error"] = None
            st.session_state["lr_series"] = series
            st.session_state["lr_country"] = country
            st.session_state["lr_data_type"] = data_type
            st.session_state["lr_y_label"] = y_label
            st.session_state["lr_forecast_hours"] = forecast_hours

    # ── Guard: no data yet ───────────────────────────────────────────────────
    if st.session_state.get("lr_error"):
        st.error(st.session_state["lr_error"])
        return
    if "lr_series" not in st.session_state or st.session_state["lr_series"] is None:
        st.info("Choose parameters in the sidebar and click **Fetch & forecast**.")
        return

    # ── Retrieve state ───────────────────────────────────────────────────────
    series: pd.Series = st.session_state["lr_series"]
    country_label: str = st.session_state.get("lr_country", "??")
    y_label_state: str = st.session_state.get("lr_y_label", y_label)
    fh: int = st.session_state.get("lr_forecast_hours", forecast_hours)

    st.success(f"✓ Loaded **{len(series)}** hourly points for **{country_label}**.")

    # ── Train model ──────────────────────────────────────────────────────────
    try:
        with st.spinner("Training Linear Regression model…"):
            model = LinearRegressionForecaster(lag_hours=(24, 168))
            model.fit(series)
            fc_df = model.forecast_df(fh, confidence=0.95)
    except Exception as exc:
        st.error(f"Model error: {exc}")
        return

    # ── Metric tiles ─────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("History points", len(series))
    col2.metric("Forecast horizon", f"{fh} h")
    col3.metric(
        "Train RMSE",
        f"{model.residual_std_:.2f}",
        help="Root-mean-square error on the training set (lower is better).",
    )
    col4.metric(
        "Last observed",
        f"{series.iloc[-1]:.1f}",
        delta=f"{series.iloc[-1] - series.iloc[-2]:.1f}" if len(series) > 1 else None,
    )

    # ── Plot ─────────────────────────────────────────────────────────────────
    try:
        import plotly.graph_objects as go
    except ImportError:
        st.warning("Install plotly: `pip install plotly`")
        return

    hist = series.reset_index()
    hist.columns = ["time", "value"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=hist["time"], y=hist["value"],
        mode="lines", name="History",
        line=dict(color=CHART_COLOURS[0], width=2),
        hovertemplate="%{x|%Y-%m-%d %H:%M}<br><b>%{y:.2f}</b><extra></extra>",
    ))
    fig.add_trace(go.Scatter(
        x=fc_df.index, y=fc_df["forecast"],
        mode="lines", name="LR Forecast",
        line=dict(color=CHART_COLOURS[1], width=2, dash="dash"),
        hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Forecast: <b>%{y:.2f}</b><extra></extra>",
    ))
    # CI band
    fig.add_trace(go.Scatter(
        x=fc_df.index, y=fc_df["upper_bound"],
        mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=fc_df.index, y=fc_df["lower_bound"],
        mode="lines", line=dict(width=0),
        fill="tonexty", fillcolor="rgba(162,59,114,0.15)",
        name="95 % CI",
        hovertemplate="95 %% CI: %{y:.2f}<extra></extra>",
    ))
    fig.update_layout(
        title=f"{country_label} — {y_label_state} (history + LR forecast)",
        xaxis_title="Time",
        yaxis_title=y_label_state,
        template="plotly_white",
        height=500,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)

    # ── Forecast table + download ─────────────────────────────────────────────
    with st.expander("Forecast table"):
        st.dataframe(fc_df.round(2), use_container_width=True)
        csv = fc_df.to_csv()
        st.download_button(
            "⬇ Download forecast CSV",
            data=csv,
            file_name=f"{country_label}_lr_forecast_{fh}h.csv",
            mime="text/csv",
        )

    # ── Model coefficients ────────────────────────────────────────────────────
    with st.expander("Model details"):
        if model.feature_names_ is not None:
            coef_df = pd.DataFrame(
                {"Feature": model.feature_names_, "Coefficient": model.model.coef_}
            ).sort_values("Coefficient", key=abs, ascending=False)
            st.dataframe(coef_df.round(4), use_container_width=True, hide_index=True)
            st.caption(f"Intercept: {model.model.intercept_:.4f}")


if __name__ == "__main__":
    main()
