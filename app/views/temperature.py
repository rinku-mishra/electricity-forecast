"""Temperature: a cold day costs more, but only in winter."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import (
    MUTED,
    SEASON_COLORS,
    SERIES,
    TEXT,
    consumption,
    prices,
    require_prices,
    short,
    source,
    style,
    temperature,
)
from electricity_forecast.seasonal import daily_frame, sensitivity

zones = require_prices()
st.title("Temperature: winter vs summer")
st.markdown(
    "Norway heats largely with electricity. Each day is compared with the average of its "
    "own month, which removes the seasonal cycle and year-to-year price swings: "
    "**on a day colder than the rest of its month, did power cost more?**"
)


@st.cache_data(show_spinner=False)
def frame(zone: str) -> pd.DataFrame | None:
    t = temperature(zone)
    if t is None:
        return None
    return daily_frame(prices(zone).loc["2023":], t, consumption(zone))


frames = {z: frame(z) for z in zones}
if any(f is None for f in frames.values()):
    st.warning("No temperature cache. Run `python scripts/fetch_fundamentals.py`.")
    st.stop()
has_load = all("load" in f for f in frames.values())

c1, c2 = st.columns([3, 2])
zone = c1.segmented_control("Zone", zones, default="NO_1" if "NO_1" in zones else zones[0],
                            format_func=short) or zones[0]
measures = ["Price", "Consumption"] if has_load else ["Price"]
measure = c2.segmented_control("Measure", measures, default="Price") or "Price"
value, unit = ("price", "€/MWh") if measure == "Price" else ("load", "MW")
d = frames[zone]

# ── Headline numbers for the chosen zone ────────────────────────────────────
tbl = sensitivity(d, value)
c = st.columns(3)
c[0].metric(f"Winter: per °C colder", f"{-tbl.loc['winter', 'slope']:+.1f} {unit}")
c[1].metric(f"Summer: per °C colder", f"{-tbl.loc['summer', 'slope']:+.1f} {unit}")
c[2].metric("Coldest 10 % of winter days", f"{tbl.loc['winter', 'cold_premium']:+.0f} {unit}",
            help="Average deviation from their month's mean")

# ── Scatter: winter | summer ────────────────────────────────────────────────
fig = make_subplots(rows=1, cols=2, shared_yaxes=True, shared_xaxes="all", horizontal_spacing=0.04,
                    subplot_titles=("Winter (Dec–Feb)", "Summer (Jun–Aug)"))
for i, season in enumerate(("winter", "summer"), start=1):
    x = d[d["season"] == season]
    fig.add_trace(go.Scatter(
        x=x["temp_dev"], y=x[f"{value}_dev"], mode="markers", name=season.title(),
        marker=dict(color=SEASON_COLORS[season], size=7, opacity=0.6,
                    line=dict(color="white", width=1)),
        customdata=np.column_stack([x.index.strftime("%a %d %b %Y"), x["temp"], x[value]]),
        hovertemplate=("%{customdata[0]}<br>%{customdata[1]:.1f} °C (%{x:+.1f} vs month)<br>"
                       f"%{{customdata[2]:.0f}} {unit} (%{{y:+.0f}} vs month)<extra></extra>"),
    ), row=1, col=i)
    slope, icept = np.polyfit(x["temp_dev"], x[f"{value}_dev"], 1)
    xs = np.array([x["temp_dev"].min(), x["temp_dev"].max()])
    fig.add_trace(go.Scatter(x=xs, y=icept + slope * xs, mode="lines", showlegend=False,
                             line=dict(color=TEXT, width=2), hoverinfo="skip"), row=1, col=i)
style(fig, 460, hover="closest")
fig.update_xaxes(title="Temperature vs month average, °C", title_font_color=MUTED)
fig.update_yaxes(title=f"{measure} vs month average, {unit}", row=1, col=1)
fig.update_layout(showlegend=False)
fig.update_annotations(font=dict(size=14, color=TEXT))
st.plotly_chart(fig, width="stretch")

# ── All zones ───────────────────────────────────────────────────────────────
st.subheader(f"Every degree colder, all zones: {measure.lower()}")
all_tbl = pd.concat({z: sensitivity(f, value) for z, f in frames.items()}, names=["zone", "season"])
fig = go.Figure()
for season in ("winter", "summer"):
    vals = [-all_tbl.loc[(z, season), "slope"] for z in zones]
    fig.add_trace(go.Bar(x=[short(z) for z in zones], y=vals, name=f"{season.title()} "
                         f"({'Dec–Feb' if season == 'winter' else 'Jun–Aug'})",
                         marker_color=SEASON_COLORS[season], marker_line=dict(color="white", width=2),
                         hovertemplate=f"%{{y:+.1f}} {unit} per °C colder<extra>{season}</extra>"))
style(fig, 380, f"{unit} per °C colder", hover="closest")
fig.update_layout(barmode="group")
fig.add_hline(y=0, line_color="#999999", line_width=1)
st.plotly_chart(fig, width="stretch")
st.markdown(
    "- **Demand reacts everywhere, price only where the grid is tight.** Tromsø (NO4) is the "
    "coldest zone and its consumption still rises on cold days, but its price barely moves: "
    "it has a power surplus and limited lines south.\n"
    "- **Summer:** temperature hardly moves price. In NO2, warm days are slightly dearer; NO2 is "
    "the zone most tied to Germany and the UK by cable.\n"
    "- Cold, calm winter days also bring little wind, so these are associations, not causal effects."
)

# ── A winter, day by day ────────────────────────────────────────────────────
st.subheader("A winter, day by day")
winter_of = pd.Series([(y if m == 12 else y - 1) if m in (12, 1, 2) else None
                       for y, m in zip(d.index.year, d.index.month)], index=d.index).dropna()
counts = winter_of.value_counts()
winters = sorted((int(w) for w in counts[counts >= 30].index), reverse=True)  # at least a month of data
w = st.selectbox("Winter", winters, format_func=lambda y: f"{y}/{str(y + 1)[2:]}")
span = d.loc[f"{w}-12-01":f"{w + 1}-02-28"]
rows = 3 if has_load else 2
titles = ["Daily mean temperature, °C", "Daily average price, €/MWh"] + (
    ["Daily average consumption, MW"] if has_load else [])
fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.07, subplot_titles=titles)
fig.add_trace(go.Bar(x=span.index, y=span["temp"], marker_color=SERIES[0],
                     hovertemplate="%{y:.1f} °C<extra></extra>"), row=1, col=1)
fig.add_trace(go.Scatter(x=span.index, y=span["price"], line=dict(color=SERIES[1], width=2),
                         hovertemplate="%{y:.0f} €/MWh<extra></extra>"), row=2, col=1)
if has_load:
    fig.add_trace(go.Scatter(x=span.index, y=span["load"], line=dict(color=SERIES[2], width=2),
                             hovertemplate="%{y:,.0f} MW<extra></extra>"), row=3, col=1)
style(fig, 200 * rows + 60)
fig.update_layout(showlegend=False)
fig.update_annotations(font=dict(size=13, color=MUTED), x=0, xanchor="left")
st.plotly_chart(fig, width="stretch")

with st.expander("Method"):
    st.markdown(
        "Daily means of price, consumption and temperature are taken as deviations from their "
        "calendar month's average. The slope comes from regressing the value deviation on the "
        "temperature deviation plus day of week, separately for winter (Dec–Feb) and summer "
        "(Jun–Aug), 2023 onwards. Temperature is the ERA5 reanalysis daily mean at one city per "
        "zone (Oslo, Kristiansand, Trondheim, Tromsø, Bergen). Code: `electricity_forecast/seasonal.py`."
    )
source("ENTSO-E day-ahead prices and actual load; Open-Meteo ERA5 temperature (CC BY 4.0).")
