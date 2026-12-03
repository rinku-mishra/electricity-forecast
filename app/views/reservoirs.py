"""Reservoirs: how full the hydro reservoirs are, and what that does to price."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from common import MUTED, SERIES, prices, require_prices, reservoir, short, source, style

zones = require_prices()
st.title("Hydro reservoirs and price")
st.markdown(
    "About 90 % of Norway's power comes from hydro, so how much water is stored "
    "is the main price driver over weeks and months. NVE publishes reservoir filling "
    "every Wednesday for the week before."
)

zone = st.segmented_control("Zone", zones, default="NO_2" if "NO_2" in zones else zones[0],
                            format_func=short) or zones[0]
res = reservoir(zone)
if res is None:
    st.warning("No reservoir cache. Run `python scripts/fetch_fundamentals.py`.")
    st.stop()

last = res.iloc[-1]
c = st.columns(4)
c[0].metric("Filling", f"{last.filling:.1%}", help=f"Week ending {last.week_end:%d %b %Y}")
c[1].metric("vs normal (20-year median)", f"{last.dev_pp:+.1f} pp", delta_color="off")
c[2].metric("vs 20-year minimum", f"{(last.filling - last['min']) * 100:+.1f} pp", delta_color="off")
c[3].metric("Stored energy", f"{last.filling_twh:.1f} TWh", help=f"Capacity {last.capacity_twh:.1f} TWh")
st.caption(f"Week {last.iso_week} {last.iso_year}, published {last.published:%a %d %b %Y %H:%M}.")

# ── Filling through the year vs the normal range ────────────────────────────
st.subheader("Filling through the year")
years_all = sorted(res["iso_year"].unique(), reverse=True)
default = years_all[:3]
picked = st.multiselect("Years", years_all, default=default, max_selections=6)
norm = res[res["iso_year"] == last.iso_year].set_index("iso_week")[["median", "min", "max"]]
if len(norm) < 52:  # fill weeks not yet reached this year from last year's statistics
    norm = norm.combine_first(res[res["iso_year"] == last.iso_year - 1]
                              .set_index("iso_week")[["median", "min", "max"]])
fig = go.Figure()
fig.add_trace(go.Scatter(x=norm.index, y=norm["max"] * 100, line=dict(width=0), showlegend=False,
                         hoverinfo="skip"))
fig.add_trace(go.Scatter(x=norm.index, y=norm["min"] * 100, fill="tonexty", line=dict(width=0),
                         fillcolor="rgba(150,150,150,0.18)", name="20-year range",
                         hovertemplate="min %{y:.0f}%"))
fig.add_trace(go.Scatter(x=norm.index, y=norm["median"] * 100, name="20-year median",
                         line=dict(color=MUTED, width=1.5, dash="dash"), hovertemplate="median %{y:.0f}%"))
# Colour by year rank among all years (newest first), so a year keeps its colour.
for y in sorted(picked, reverse=True):
    d = res[res["iso_year"] == y]
    color = SERIES[years_all.index(y) % len(SERIES)]
    fig.add_trace(go.Scatter(x=d["iso_week"], y=d["filling"] * 100, name=str(y),
                             line=dict(color=color, width=3 if y == last.iso_year else 2),
                             hovertemplate=f"{y}: " + "%{y:.1f}%<extra></extra>"))
style(fig, 420, "Filling, % of capacity", "ISO week")
fig.update_yaxes(range=[0, 100])
st.plotly_chart(fig, width="stretch")

# ── Deviation and weekly price ──────────────────────────────────────────────
st.subheader("Below normal, above price?")
p = prices(zone)
day = p.index.tz_localize(None).normalize()
week_end = day + pd.to_timedelta(6 - p.index.day_of_week, unit="D")
weekly_price = p.groupby(week_end).mean()
weekly = (res.set_index("week_end")[["dev_pp"]]
          .join(weekly_price.rename("price"), how="inner").dropna())
weekly = weekly[weekly.index >= p.index[0].tz_localize(None) + pd.Timedelta(days=6)]
corr = weekly.corr().iloc[0, 1]

fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.06,
                    subplot_titles=("Reservoir vs median, percentage points", "Weekly average price, €/MWh"))
fig.add_trace(go.Bar(x=weekly.index, y=weekly["dev_pp"], name="Reservoir vs median",
                     marker_color=[SERIES[0] if v >= 0 else SERIES[1] for v in weekly["dev_pp"]],
                     hovertemplate="%{y:+.1f} pp"), row=1, col=1)
fig.add_trace(go.Scatter(x=weekly.index, y=weekly["price"], name="Weekly price",
                         line=dict(color=SERIES[0], width=2), hovertemplate="%{y:.1f} €/MWh"),
              row=2, col=1)
style(fig, 560)
fig.update_layout(showlegend=False)
fig.update_annotations(font=dict(size=13, color=MUTED), x=0, xanchor="left")
st.plotly_chart(fig, width="stretch")
st.markdown(
    f"Correlation between the weekly price and the reservoir deviation: **{corr:+.2f}** over "
    f"{len(weekly)} weeks. Both series trend over this period, so this is an association, "
    "not a measured effect."
)
source("NVE magasinstatistikk (normal = 2006–2025 median for the same ISO week); "
       "ENTSO-E day-ahead prices.")
