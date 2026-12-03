"""
app/main.py – Electricity Forecast Dashboard  (Home / Landing Page)
====================================================================
Entry point for the Streamlit multi-page application.

Launch
------
    streamlit run app/main.py

Navigation
----------
The sidebar auto-populates the pages defined in ``app/pages/``:

    01 Data Explorer    – fetch & inspect day-ahead prices
    02 LR Forecast      – linear-regression forecast with feature engineering
    03 Model Comparison – rolling day-ahead backtest vs naive baselines
"""

from __future__ import annotations

import os
import sys

# ---------------------------------------------------------------------------
# Path bootstrap – ensure the project root is on sys.path so that the
# ``electricity_forecast`` package is importable when running via
# ``streamlit run app/main.py`` from the project root.
# ---------------------------------------------------------------------------
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Electricity Forecast",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Shared CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
<style>
    /* Metric card styling */
    div[data-testid="metric-container"] {
        background: linear-gradient(135deg, #1e3a5f 0%, #2d5a87 100%);
        border-radius: 8px;
        padding: 1rem 1.2rem;
    }
    div[data-testid="stMetricValue"] { color: #cae0f4; }
    div[data-testid="stMetricLabel"] { color: #a8c8e8; }
    div[data-testid="stMetricDelta"] { color: #06d6a0; }

    /* Utility classes */
    .status-ok  { color: #06d6a0; font-weight: 600; }
    .status-err { color: #ef476f; font-weight: 600; }
    .section-header {
        border-bottom: 2px solid #2d5a87;
        padding-bottom: 0.4rem;
        margin: 1.5rem 0 1rem 0;
    }
    .hero-box {
        background: linear-gradient(135deg, #0d2137 0%, #1a3a5c 100%);
        border-radius: 12px;
        padding: 2rem;
        margin-bottom: 1.5rem;
    }
    .feature-card {
        background: #0d2137;
        border: 1px solid #2d5a87;
        border-radius: 8px;
        padding: 1.2rem;
        height: 100%;
    }
</style>
""",
    unsafe_allow_html=True,
)

# ── Content ──────────────────────────────────────────────────────────────────
st.markdown(
    """
<div class="hero-box">
  <h1>⚡ Electricity Market Forecast Dashboard</h1>
  <p style="font-size:1.1rem;color:#a8c8e8;margin:0">
    Fetch, explore, and forecast European electricity market data from the
    <strong>ENTSO-E Transparency Platform API</strong>.
  </p>
</div>
""",
    unsafe_allow_html=True,
)

# ── Token status ─────────────────────────────────────────────────────────────
token = os.getenv("ENTSOE_API_TOKEN")
if token:
    st.sidebar.markdown(
        '<span class="status-ok">✓ API token configured</span>',
        unsafe_allow_html=True,
    )
else:
    st.sidebar.markdown(
        '<span class="status-err">❌ ENTSOE_API_TOKEN not set</span>',
        unsafe_allow_html=True,
    )
    st.sidebar.caption("Add it to `.env` or your shell environment.")

st.sidebar.markdown("---")
st.sidebar.markdown("### Navigate")
st.sidebar.info(
    "Use the **Pages** navigation above (or the links below) to access the tools."
)

# ── Feature cards ─────────────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown(
        """
<div class="feature-card">
  <h3>📊 Data Explorer</h3>
  <p>Fetch day-ahead electricity prices, inspect data structure, view statistics
  and charts, and run a quick moving-average forecast.</p>
  <ul>
    <li>25+ European countries</li>
    <li>Hourly granularity (EUR/MWh)</li>
    <li>Downloadable CSV export</li>
  </ul>
</div>
""",
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        """
<div class="feature-card">
  <h3>📈 LR Forecast</h3>
  <p>Train a <strong>Linear Regression</strong> model with time-series feature
  engineering (trend, cyclic hour encoding, lag features) and forecast
  up to 7 days ahead.</p>
  <ul>
    <li>Day-ahead prices <em>or</em> load forecast</li>
    <li>Configurable history window</li>
    <li>95 % confidence intervals</li>
  </ul>
</div>
""",
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        """
<div class="feature-card">
  <h3>⚖️ Model Comparison</h3>
  <p>Rolling day-ahead backtest: each day forecast at noon the day before,
  models refitted daily, compared with <strong>same hour yesterday</strong>
  and <strong>same hour last week</strong>.</p>
  <ul>
    <li>MAE, RMSE, spike-hour error and skill</li>
    <li>Daily error chart per model</li>
    <li>Downloadable hourly results</li>
  </ul>
</div>
""",
        unsafe_allow_html=True,
    )

# ── Quick-start ───────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown("### 🚀 Quick Start")

with st.expander("Setup instructions", expanded=not bool(token)):
    st.markdown(
        """
**1. Install dependencies**
```bash
pip install -r requirements.txt
```

**2. Get an ENTSO-E API token**
- Register at https://transparency.entsoe.eu/
- Email `transparency@entsoe.eu` with **"Restful API access"** in the subject
- You will receive your token by email

**3. Set the token**
```bash
# Recommended: create a .env file in the project root
echo 'ENTSOE_API_TOKEN="your_token_here"' > .env
```
Or export it in your shell:
```bash
export ENTSOE_API_TOKEN="your_token_here"
```

**4. Run the dashboard**
```bash
streamlit run app/main.py
```
"""
    )

# ── Data coverage table ───────────────────────────────────────────────────────
st.markdown("### 🌍 Supported Countries")
st.caption(
    "All 25+ countries available on the ENTSO-E Transparency Platform "
    "day-ahead price endpoint."
)

from electricity_forecast.config import SUPPORTED_COUNTRIES  # noqa: E402 – intentional late import

cols = st.columns(6)
for i, cc in enumerate(SUPPORTED_COUNTRIES):
    cols[i % 6].markdown(f"**{cc}**")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    "Data source: [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) · "
    "Built with [Streamlit](https://streamlit.io/) and [Plotly](https://plotly.com/)"
)
