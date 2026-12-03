"""Overview: one country, five prices."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import ZONE_COLORS, all_prices, data_coverage, require_prices, short, source, style

zones = require_prices()
df = all_prices()

st.title("Norway's five power prices")
st.markdown(
    "Norway is split into five bidding zones. Grid bottlenecks between them mean the "
    "same hour of electricity can cost very different amounts in Oslo and Tromsø. "
    f"Hourly day-ahead prices, {data_coverage()}."
)

# ── Headline tiles: last complete month vs a year earlier ───────────────────
monthly = df.resample("MS").mean()
counts = df.iloc[:, 0].resample("MS").count()
full = counts[counts >= 24 * 27].index
last = full[-1]
prev = last - pd.DateOffset(years=1)
st.subheader(f"Average price, {last:%B %Y}")
cols = st.columns(len(zones))
for col, z in zip(cols, zones):
    now = monthly.loc[last, z]
    delta = None
    if prev in monthly.index:
        delta = f"{now - monthly.loc[prev, z]:+.0f} vs {prev:%b %Y}"
    col.metric(short(z), f"{now:.0f} €/MWh", delta=delta, delta_color="inverse")

# ── Controls (one row above the charts) ─────────────────────────────────────
c1, c2, c3 = st.columns([4, 3, 3])
chosen = c1.multiselect("Zones", zones, default=zones, format_func=lambda z: z.replace("_", ""))
res = c2.segmented_control("Resolution", ["Daily", "Weekly", "Monthly"], default="Weekly")
years = sorted(df.index.year.unique())
y0, y1 = c3.select_slider("Years", options=years, value=(years[0], years[-1]))
if not chosen:
    st.info("Pick at least one zone.")
    st.stop()

rule = {"Daily": "D", "Weekly": "W-SUN", "Monthly": "MS"}[res or "Weekly"]
window = df.loc[str(y0):str(y1), chosen]
agg = window.resample(rule).mean()

fig = go.Figure()
for z in chosen:  # colour follows the zone, never its position in the selection
    fig.add_trace(go.Scatter(x=agg.index, y=agg[z], name=short(z), mode="lines",
                             line=dict(color=ZONE_COLORS[z], width=2),
                             hovertemplate="%{y:.1f} €/MWh"))
st.plotly_chart(style(fig, 440, "€/MWh"), width="stretch")
source("ENTSO-E Transparency Platform, day-ahead prices (15-minute prices since Oct 2025 "
       "averaged to hourly).")

# ── Spread between dearest and cheapest zone ────────────────────────────────
left, right = st.columns([3, 2])
with left:
    st.subheader("Gap between the dearest and cheapest zone")
    m = window.resample("MS").mean()
    gap = m.max(axis=1) - m.min(axis=1)
    who = m.idxmax(axis=1).map(short) + " vs " + m.idxmin(axis=1).map(short)
    fig = go.Figure(go.Bar(x=gap.index, y=gap, marker_color=ZONE_COLORS["NO_1"],
                           customdata=who, hovertemplate="%{y:.0f} €/MWh<br>%{customdata}<extra></extra>"))
    st.plotly_chart(style(fig, 320, "€/MWh", hover="closest"), width="stretch")
    st.caption("Monthly average price of the most expensive zone minus the cheapest, among "
               "the zones selected above.")
with right:
    st.subheader("Annual average, €/MWh")
    annual = df.groupby(df.index.year).mean()
    annual.columns = [short(z).split()[0] for z in annual.columns]
    annual.index.name = None
    hours = df.iloc[:, 0].groupby(df.index.year).count()
    annual.index = [f"{y}" + (" (part)" if hours[y] < 8700 else "") for y in annual.index]
    st.dataframe(annual.style.format("{:.1f}"), width="stretch")

with st.expander("Why are there five prices?"):
    st.markdown(
        "- **South (NO1 Oslo, NO2 Kristiansand, NO5 Bergen)** is cabled to Germany, the "
        "Netherlands, the UK and Denmark, so its prices follow the continent more closely.\n"
        "- **North (NO3 Trondheim, NO4 Tromsø)** has more generation than local demand and "
        "limited transmission south, so surplus power stays cheap.\n"
        "- When the lines between zones are full, prices separate; when they are not, "
        "zones share one price."
    )
