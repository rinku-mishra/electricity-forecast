"""Backtest: can a simple model beat 'same hour yesterday'?"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from common import NORWAY_TIMEZONE, SERIES, TEXT, prices, require_prices, short, source, style
from electricity_forecast.backtest import (
    MODEL_LABELS,
    default_models,
    interval_coverage,
    linear_regression_model,
    model_columns,
    monthly_mae,
    rolling_backtest,
    seasonal_mae,
    summarise,
)

zones = require_prices()
st.title("Forecast backtest")
st.markdown(
    "The day-ahead question: **at noon on D-1, when the auction closes, what will each hour of "
    "D cost?** Every model is refitted daily on data known at that moment and compared with "
    "two baselines a power analyst checks first: *same hour yesterday* and *same hour last week*."
)

last_day = prices(zones[0]).index.max().normalize()
end_default = last_day.replace(day=1)
c1, c2, c3 = st.columns([2, 2, 3])
zone = c1.selectbox("Zone", zones, index=zones.index("NO_2") if "NO_2" in zones else 0, format_func=short)
months = c2.select_slider("Months tested (ending last full month)", options=[1, 3, 6, 12], value=12)
extras = c3.multiselect(
    "Extra features",
    ["Reservoir", "Temperature of day D (perfect forecast)"],
    default=["Reservoir"],
    help="Temperature uses the observed temperature of the delivery day as a stand-in for a "
         "perfect weather forecast: an upper bound, not a tradeable result.",
)
start = (end_default - pd.DateOffset(months=months)).date()
end = end_default.date()


@st.cache_data(show_spinner=False)
def run(zone: str, start, end, extras: tuple[str, ...]) -> pd.DataFrame:
    models = default_models()
    if "Reservoir" in extras:
        from electricity_forecast.data.nve import reservoir_feature
        models["linear_regression_reservoir"] = linear_regression_model(exog=reservoir_feature(zone))
    if any(e.startswith("Temperature") for e in extras):
        from electricity_forecast.data.frost import heating_degrees_day_ahead
        models["linear_regression_temp_forecast"] = linear_regression_model(
            exog=heating_degrees_day_ahead(zone))
    return rolling_backtest(prices(zone), start, end, models, tz=NORWAY_TIMEZONE)


try:
    with st.spinner(f"Backtesting {short(zone)}, {start:%b %Y} – {end:%b %Y} (models refitted daily)…"):
        results = run(zone, start, end, tuple(sorted(extras)))
except FileNotFoundError as exc:
    st.warning(f"{exc}")
    st.stop()

models = model_columns(results)
summary = summarise(results)
labels = {m: MODEL_LABELS.get(m, m) for m in models}

# ── Headline tiles ──────────────────────────────────────────────────────────
best = summary["MAE"].idxmin()
spike_best = summary["MAE_spikes"].idxmin()
c = st.columns(3)
c[0].metric("Best average error", f"{summary.loc[best, 'MAE']:.1f} €/MWh", help=labels[best])
c[0].caption(labels[best])
c[1].metric("Best in price spikes (top 5 % hours)", f"{summary.loc[spike_best, 'MAE_spikes']:.1f} €/MWh")
c[1].caption(labels[spike_best])
c[2].metric("Same hour yesterday", f"{summary.loc['naive_daily', 'MAE']:.1f} €/MWh",
            help="The baseline to beat")
c[2].caption(f"{results['delivery_day'].nunique()} days, {len(results):,} hours")

table = summary.rename(index=labels)[["MAE", "RMSE", "MAE_spikes", "worst_month_MAE",
                                      "skill_vs_naive_weekly"]]
table.columns = ["MAE", "RMSE", "MAE, top-5 % hours", "Worst month MAE", "Skill vs last week"]
st.dataframe(table.style.format("{:.1f}").format("{:.0%}", subset=["Skill vs last week"])
             .highlight_min(subset=["MAE", "RMSE", "MAE, top-5 % hours", "Worst month MAE"],
                            props="font-weight:700"), width="stretch")
st.caption(f"€/MWh. Top-5 % hours: actual price ≥ {summary.attrs['spike_threshold']:.0f} €/MWh. "
           "Skill = 1 − MAE / MAE(same hour last week).")

# ── Monthly error ───────────────────────────────────────────────────────────
st.subheader("Error by month")
monthly = monthly_mae(results)
fig = go.Figure()
for i, m in enumerate(models):
    fig.add_trace(go.Scatter(x=monthly.index.to_timestamp(), y=monthly[m], name=labels[m],
                             mode="lines+markers", line=dict(color=SERIES[i], width=2),
                             marker=dict(size=8, line=dict(color="white", width=1.5)),
                             hovertemplate="%{y:.1f} €/MWh"))
st.plotly_chart(style(fig, 400, "Mean absolute error, €/MWh"), width="stretch")
if len(seasonal_mae(results)) > 1:
    seasons = seasonal_mae(results).rename(columns=labels).T
    seasons.columns = [c.title() for c in seasons.columns]
    st.caption("Mean absolute error by season, €/MWh")
    st.dataframe(seasons.style.format("{:.1f}"), width="stretch")

# ── One week up close ───────────────────────────────────────────────────────
st.subheader("One week up close")
days = sorted(results["delivery_day"].unique())
week_start = st.select_slider("Week starting", options=days[: max(1, len(days) - 6)],
                              value=days[max(0, len(days) - 7)],
                              format_func=lambda d: f"{d:%d %b %Y}")
wk = results[(results["delivery_day"] >= week_start)
             & (results["delivery_day"] < week_start + pd.Timedelta(days=7))]
fig = go.Figure()
fig.add_trace(go.Scatter(x=wk.index, y=wk["actual"], name="Actual", line=dict(color=TEXT, width=2.5),
                         hovertemplate="%{y:.1f}"))
for i, m in enumerate(models):
    fig.add_trace(go.Scatter(x=wk.index, y=wk[m], name=labels[m], line=dict(color=SERIES[i], width=1.5),
                             visible=True if m in ("naive_daily", "linear_regression") else "legendonly",
                             hovertemplate="%{y:.1f}"))
st.plotly_chart(style(fig, 420, "€/MWh"), width="stretch")
st.caption("Click a model in the legend to show or hide it.")

if months >= 6:
    cov = interval_coverage(results, "linear_regression", level=0.9)
    st.markdown(
        f"**90 % prediction interval (linear regression):** the interval the model reports covered "
        f"{cov.loc['in_sample', 'coverage']:.0%} of outcomes; one built from the previous 60 days' "
        f"out-of-sample errors covered {cov.loc['out_of_sample', 'coverage']:.0%}."
    )

st.download_button("Download hourly results (CSV)", results.to_csv(),
                   file_name=f"backtest_{zone}_{start}_{end}.csv", mime="text/csv")
source("ENTSO-E day-ahead prices; NVE reservoirs; Open-Meteo ERA5 temperature. "
       "Code: `electricity_forecast/backtest.py`.")
