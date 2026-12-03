"""
app/pages/03_Model_Comparison.py – Model Comparison Page
=========================================================
Streamlit page: rolling day-ahead backtest of Moving Average and Linear
Regression against naive baselines on ENTSO-E day-ahead prices.

Methodology
-----------
Rolling day-ahead backtest (``electricity_forecast.backtest``): for each
delivery day the forecast is issued at noon the day before using only prices
known then; models are refitted daily and compared with the naive
"same hour yesterday" and "same hour last week" baselines.

Performance
-----------
Data fetching is cached for ``CACHE_TTL_SECONDS`` (default 5 min) so
changing the forecast horizon or model settings is instant.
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
from electricity_forecast.data import EntsoeDataExplorer
from electricity_forecast.backtest import (
    MODEL_LABELS,
    default_models,
    model_columns,
    rolling_backtest,
    summarise,
)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Model Comparison · Electricity Forecast",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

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
    .winner-badge {
        display: inline-block; background: #06d6a0; color: #0d2137;
        border-radius: 4px; padding: 2px 8px; font-weight: 700; font-size: 0.85rem;
    }
</style>
""",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Cached helpers
# ---------------------------------------------------------------------------


@st.cache_resource
def _get_explorer() -> EntsoeDataExplorer | None:
    token = os.getenv("ENTSOE_API_TOKEN")
    if not token:
        return None
    try:
        return EntsoeDataExplorer(api_token=token)
    except Exception:
        return None


@st.cache_data(ttl=CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_series(country: str, start_str: str, end_str: str) -> pd.Series | None:
    """Fetch and cache day-ahead prices as a plain Series."""
    explorer = _get_explorer()
    if explorer is None:
        return None
    start = pd.Timestamp(start_str)
    end = pd.Timestamp(end_str)
    info = explorer.fetch_day_ahead_prices(country, start=start, end=end, include_raw=True)
    if info.success and info.raw is not None:
        raw = info.raw
        s = raw if isinstance(raw, pd.Series) else raw.iloc[:, 0]
        return pd.to_numeric(s, errors="coerce").dropna()
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

HISTORY_DAYS = 60  # minimum history before the first backtest day (LR uses 56)


def main() -> None:
    st.title("⚖️ Model Comparison")
    st.caption(
        "Rolling day-ahead backtest: every day's 24 hours are forecast at noon the day "
        "before, using only prices known then, and compared with naive baselines."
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
    st.sidebar.markdown("### Backtest settings")
    default_zone = "NO_2" if "NO_2" in SUPPORTED_COUNTRIES else DEFAULT_COUNTRY
    country = st.sidebar.selectbox(
        "Bidding zone",
        options=SUPPORTED_COUNTRIES,
        index=SUPPORTED_COUNTRIES.index(default_zone),
    )
    test_days = st.sidebar.slider(
        "Days to backtest",
        min_value=7, max_value=90, value=28,
        help=f"Delivery days evaluated; {HISTORY_DAYS} extra days are fetched as history.",
    )
    st.sidebar.caption("For a full year, use `python scripts/compare_models.py` on the cached history.")

    if st.sidebar.button("▶ Run backtest", type="primary", width="stretch"):
        last_day = pd.Timestamp.now(tz=DEFAULT_TIMEZONE).normalize() - timedelta(days=1)
        first_test = last_day - timedelta(days=test_days - 1)
        start = first_test - timedelta(days=HISTORY_DAYS + 1)
        with st.spinner(f"Fetching {country} prices…"):
            series = _fetch_series(country, str(start), str(last_day))
        if series is None or len(series) < 24 * (HISTORY_DAYS + 7):
            st.error("Not enough data returned for this zone and window.")
            return
        with st.spinner(f"Backtesting {test_days} days (models refitted daily)…"):
            results = rolling_backtest(series, first_test.date(), (last_day + timedelta(days=1)).date(),
                                       default_models(), tz=DEFAULT_TIMEZONE)
        st.session_state["bt_results"] = results
        st.session_state["bt_country"] = country

    if "bt_results" not in st.session_state:
        st.info("Choose a zone and window in the sidebar and click **Run backtest**.")
        return

    results: pd.DataFrame = st.session_state["bt_results"]
    label: str = st.session_state["bt_country"]
    summary = summarise(results)
    models = model_columns(results)
    n_days = results["delivery_day"].nunique()

    st.success(f"✓ {label}: {n_days} delivery days, {len(results)} hours evaluated")

    # ── Headline metrics ─────────────────────────────────────────────────────
    st.markdown("### Mean absolute error (EUR/MWh)")
    cols = st.columns(len(models))
    ref = summary.loc["naive_weekly", "MAE"] if "naive_weekly" in summary.index else None
    for col, m in zip(cols, models):
        mae = summary.loc[m, "MAE"]
        delta = None if ref is None or m == "naive_weekly" else f"{mae - ref:+.2f} vs last week"
        col.metric(MODEL_LABELS.get(m, m), f"{mae:.2f}", delta=delta, delta_color="inverse")
    st.caption(f"Spike hours: actual ≥ {summary.attrs['spike_threshold']:.1f} EUR/MWh (top 5%). "
               "Skill = 1 − MAE / MAE(same hour last week); positive beats the baseline.")
    st.dataframe(summary.rename(index=MODEL_LABELS).round(3), width="stretch")

    # ── Charts ────────────────────────────────────────────────────────────────
    import plotly.graph_objects as go

    daily = (results[models].sub(results["actual"], axis=0).abs()
             .groupby(results["delivery_day"]).mean())
    fig = go.Figure()
    for i, m in enumerate(models):
        fig.add_trace(go.Scatter(x=daily.index, y=daily[m], mode="lines+markers",
                                 name=MODEL_LABELS.get(m, m),
                                 line=dict(color=CHART_COLOURS[i % len(CHART_COLOURS)], width=2)))
    fig.update_layout(title=f"{label} – daily MAE by model", yaxis_title="MAE (EUR/MWh)",
                      template="plotly_white", height=420, hovermode="x unified",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig, width="stretch")

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=results.index, y=results["actual"], mode="lines", name="Actual",
                              line=dict(color="#1a1a1a", width=2)))
    for i, m in enumerate(models):
        fig2.add_trace(go.Scatter(x=results.index, y=results[m], mode="lines",
                                  name=MODEL_LABELS.get(m, m), visible="legendonly" if i < 2 else True,
                                  line=dict(color=CHART_COLOURS[i % len(CHART_COLOURS)], width=1.5)))
    fig2.update_layout(title=f"{label} – actual vs day-ahead forecasts", yaxis_title="EUR/MWh",
                       template="plotly_white", height=480, hovermode="x unified",
                       legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
    st.plotly_chart(fig2, width="stretch")

    st.download_button("⬇ Download hourly backtest CSV", data=results.to_csv(),
                       file_name=f"{label}_backtest_{n_days}d.csv", mime="text/csv")


if __name__ == "__main__":
    main()
