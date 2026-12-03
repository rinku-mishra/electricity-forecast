"""
electricity_forecast.charts
============================
Static matplotlib charts for the write-up (one chart per finding).

Style: light surface, thin 2px lines, recessive hairline grid, categorical
colours in fixed order (never cycled), text in neutral inks rather than
series colours, and direct labels at line ends alongside the legend.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from electricity_forecast.backtest import MODEL_LABELS  # noqa: E402

#: Categorical slots in fixed order (validated reference palette, light mode).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, linewidth=1)
    ax.grid(False, axis="x")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=10, length=0)
    ax.yaxis.label.set_color(TEXT_SECONDARY)


def _title(fig: plt.Figure, title: str, subtitle: str, source: str) -> None:
    fig.text(0.06, 0.955, title, fontsize=15, fontweight="bold", color=TEXT_PRIMARY, va="top")
    fig.text(0.06, 0.895, subtitle, fontsize=11, color=TEXT_SECONDARY, va="top")
    fig.text(0.06, 0.025, source, fontsize=8.5, color=TEXT_SECONDARY)


def _end_labels(ax: plt.Axes, series: dict[str, pd.Series], min_gap: float) -> None:
    """Direct labels at line ends, spread apart with leader lines when close."""
    ends = sorted(((s.dropna().iloc[-1], name, s.dropna().index[-1]) for name, s in series.items()),
                  key=lambda t: t[0])
    placed: list[float] = []
    scale = _pts_per_unit(ax)
    for y, name, x in ends:
        ty = max(y, placed[-1] + min_gap) if placed else y
        placed.append(ty)
        ax.annotate(name, xy=(x, y), xytext=(14, (ty - y) * scale), textcoords="offset points",
                    fontsize=10, color=TEXT_PRIMARY, va="center", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.8, shrinkA=0, shrinkB=2))


def _pts_per_unit(ax: plt.Axes) -> float:
    fig = ax.figure
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())
    lo, hi = ax.get_ylim()
    return bbox.height * 72 / (hi - lo)


def zone_monthly_prices(prices: dict[str, pd.Series], labels: dict[str, str],
                        path: Path, title: Optional[str] = None) -> pd.DataFrame:
    """
    Post 1: monthly average day-ahead price per zone (one line per zone).

    Only complete months are plotted.  Returns the monthly table.
    """
    monthly = {}
    for zone, s in prices.items():
        local = s.tz_convert("Europe/Oslo")
        m = local.groupby(local.index.tz_localize(None).to_period("M")).agg(["mean", "size"])
        days = m.index.days_in_month.to_numpy()
        complete = m["size"].to_numpy() >= 24 * days - 1  # spring DST month has one hour fewer
        monthly[zone] = m.loc[complete, "mean"]
    table = pd.DataFrame(monthly)
    table.index = table.index.to_timestamp()

    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.07, right=0.88, top=0.76, bottom=0.12)
    for i, zone in enumerate(table.columns):
        ax.plot(table.index, table[zone], color=SERIES[i], linewidth=2, label=labels.get(zone, zone),
                solid_capstyle="round")
    _style(ax)
    ax.set_ylabel("EUR/MWh (monthly average)")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.legend(loc="lower left", ncol=3, frameon=False, fontsize=9.5, labelcolor=TEXT_PRIMARY,
              bbox_to_anchor=(-0.01, 1.0), handlelength=1.6, borderaxespad=0.3)
    _end_labels(ax, {z.replace("_", ""): table[z] for z in table.columns},
                min_gap=(ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.045)
    first, last = table.index[0], table.index[-1]
    _title(fig, title or "Same country, five prices: Norway's bidding zones",
           f"Monthly average day-ahead price, {first:%b %Y} – {last:%b %Y}",
           "Source: ENTSO-E Transparency Platform, day-ahead prices (hourly means of 15-min prices from Oct 2025)")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
    return table


def backtest_monthly_mae(monthly: pd.DataFrame, path: Path, zone: str,
                         models: Optional[list[str]] = None) -> None:
    """Post 3: monthly MAE per model across the backtest year."""
    models = models or list(monthly.columns)
    idx = monthly.index.to_timestamp()
    fig, ax = plt.subplots(figsize=(11, 6.2), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.07, right=0.80, top=0.76, bottom=0.12)
    for i, m in enumerate(models):
        ax.plot(idx, monthly[m], color=SERIES[i], linewidth=2, marker="o", markersize=5,
                markeredgecolor=SURFACE, markeredgewidth=1.5, label=MODEL_LABELS.get(m, m))
    _style(ax)
    ax.set_ylabel("Mean absolute error, EUR/MWh")
    ax.set_ylim(bottom=0)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b\n%Y"))
    ax.legend(loc="lower left", ncol=3, frameon=False, fontsize=9.5,
              labelcolor=TEXT_PRIMARY, bbox_to_anchor=(-0.01, 1.0), borderaxespad=0.3)
    _end_labels(ax, {MODEL_LABELS.get(m, m): pd.Series(monthly[m].to_numpy(), index=idx)
                     for m in models}, min_gap=(ax.get_ylim()[1] - ax.get_ylim()[0]) * 0.05)
    _title(fig, f"{zone.replace('_', '')}: does a model beat \"same hour last week\"?",
           f"Rolling day-ahead backtest, forecast issued at noon the day before, "
           f"{idx[0]:%b %Y} – {idx[-1]:%b %Y}",
           "Source: ENTSO-E day-ahead prices; models refitted daily on data available at issue time")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def reservoir_vs_price(weekly: pd.DataFrame, path: Path, zone: str) -> None:
    """
    Post 2: reservoir deviation from the median (bars, top panel) and weekly
    average price (line, bottom panel) on a shared time axis — two panels,
    never two y-scales on one axis.
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 6.8), dpi=150, sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1], "hspace": 0.12})
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.83, bottom=0.11)
    dev = weekly["reservoir_dev_pp"]
    colors = [SERIES[0] if v >= 0 else SERIES[1] for v in dev]
    ax1.bar(weekly.index, dev, width=5, color=colors, linewidth=0)
    ax1.axhline(0, color="#999999", linewidth=1)
    _style(ax1)
    ax1.set_ylabel("Reservoir vs median\n(percentage points)")
    ax1.text(0.005, 0.95, "Above normal", transform=ax1.transAxes, fontsize=9, color=TEXT_SECONDARY, va="top")
    ax1.text(0.005, 0.05, "Below normal", transform=ax1.transAxes, fontsize=9, color=TEXT_SECONDARY, va="bottom")
    ax2.plot(weekly.index, weekly["price"], color=SERIES[0], linewidth=2)
    _style(ax2)
    ax2.set_ylabel("Weekly average price\n(EUR/MWh)")
    ax2.set_ylim(bottom=min(0, weekly["price"].min()))
    ax2.xaxis.set_major_locator(mdates.MonthLocator(bymonth=(1, 7)))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    corr = weekly[["reservoir_dev_pp", "price"]].corr().iloc[0, 1]
    _title(fig, f"{zone.replace('_', '')}: low reservoirs, high prices?",
           f"Weekly reservoir filling vs the 20-year median, and the weekly price "
           f"(correlation {corr:+.2f})",
           "Sources: NVE reservoir statistics (magasinstatistikk), ENTSO-E day-ahead prices. "
           "Correlation, not causation.")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


SEASON_COLORS = {"winter": SERIES[0], "summer": SERIES[1]}
SEASON_LABELS = {"winter": "Winter (Dec–Feb)", "summer": "Summer (Jun–Aug)"}


def temperature_by_season(daily: pd.DataFrame, path: Path, zone: str, value: str = "price",
                          unit: str = "EUR/MWh") -> None:
    """
    Daily *value* vs temperature, each as a deviation from its month's mean,
    in two side-by-side panels (winter, summer) on a shared y scale.
    """
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(11, 6.2), dpi=150, sharey=True, sharex=True,
                             gridspec_kw={"wspace": 0.08})
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.08, right=0.97, top=0.78, bottom=0.14)
    ycol = f"{value}_dev"
    lim = float(np.nanpercentile(daily[ycol].abs(), 99.5)) * 1.05
    for ax, season in zip(axes, ("winter", "summer")):
        x = daily[daily["season"] == season]
        color = SEASON_COLORS[season]
        ax.scatter(x["temp_dev"], x[ycol], s=16, color=color, alpha=0.55, linewidths=0)
        slope, icept = np.polyfit(x["temp_dev"], x[ycol], 1)
        xs = np.linspace(x["temp_dev"].min(), x["temp_dev"].max(), 2)
        ax.plot(xs, icept + slope * xs, color=TEXT_PRIMARY, linewidth=2)
        ax.axhline(0, color="#999999", linewidth=1)
        _style(ax)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("Temperature vs month average, °C", color=TEXT_SECONDARY)
        ax.set_title(SEASON_LABELS[season], loc="left", fontsize=12, color=TEXT_PRIMARY,
                     fontweight="bold")
        ax.text(0.98, 0.95, f"{-slope:+.1f} {unit} per °C colder", transform=ax.transAxes, ha="right",
                va="top", fontsize=11, color=TEXT_PRIMARY,
                bbox=dict(boxstyle="round,pad=0.35", facecolor=SURFACE, edgecolor=GRID))
    axes[0].set_ylabel(f"Daily {value} vs month average, {unit}")
    name = zone.replace("_", "")
    _title(fig, f"{name}: a cold day costs more, but only in winter",
           "Each dot is one day, compared with the average of its own month (2023–2026)",
           "Sources: ENTSO-E day-ahead prices; Open-Meteo ERA5 daily mean temperature. "
           "Association, not a causal estimate.")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def temperature_sensitivity_zones(tables: dict[str, pd.DataFrame], path: Path,
                                  labels: dict[str, str]) -> None:
    """
    Per-zone effect of a day 1 °C **colder** than its month's average, in
    winter and summer, one panel per measure (the sign of the per-°C-warmer
    slope is flipped so a positive bar means cold days are higher).

    *tables* maps a panel title (e.g. "Price, EUR/MWh per °C") to the output of
    :func:`electricity_forecast.seasonal.zone_sensitivities`.
    """
    import numpy as np

    n = len(tables)
    fig, axes = plt.subplots(1, n, figsize=(11, 6.2), dpi=150, sharey=True,
                             gridspec_kw={"wspace": 0.12})
    axes = np.atleast_1d(axes)
    fig.patch.set_facecolor(SURFACE)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.74, bottom=0.12)
    zones = list(next(iter(tables.values())).index.get_level_values("zone").unique())
    y = np.arange(len(zones))[::-1]
    h = 0.38
    for ax, (panel, tbl) in zip(axes, tables.items()):
        fmt = "{:+.0f}" if tbl["slope"].abs().max() >= 20 else "{:+.1f}"
        for k, season in enumerate(("winter", "summer")):
            vals = [-tbl.loc[(z, season), "slope"] for z in zones]
            ax.barh(y + (h / 2 if k == 0 else -h / 2), vals, height=h, color=SEASON_COLORS[season],
                    edgecolor=SURFACE, linewidth=2, label=SEASON_LABELS[season])
            for yy, v in zip(y + (h / 2 if k == 0 else -h / 2), vals):
                ax.text(v + (0.02 if v >= 0 else -0.02) * max(1, abs(ax.get_xlim()[1])), yy,
                        fmt.format(v), va="center",
                        ha="left" if v >= 0 else "right", fontsize=9, color=TEXT_PRIMARY)
        ax.axvline(0, color="#999999", linewidth=1)
        _style(ax)
        ax.set_axisbelow(True)
        ax.grid(True, axis="x", color=GRID, linewidth=1)
        ax.grid(False, axis="y")
        ax.set_title(panel, loc="left", fontsize=11.5, color=TEXT_PRIMARY, fontweight="bold")
        lo, hi = ax.get_xlim()
        pad = (hi - lo) * 0.12
        ax.set_xlim(lo - pad, hi + pad)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels([labels.get(z, z) for z in zones], color=TEXT_PRIMARY)
    axes[0].legend(loc="lower left", ncol=2, frameon=False, fontsize=10, labelcolor=TEXT_PRIMARY,
                   bbox_to_anchor=(-0.01, 1.07), borderaxespad=0)
    measures = "demand and price" if n > 1 else "price"
    _title(fig, f"Every degree colder: what it does to {measures}",
           "Extra on a day 1 °C colder than its month's average, by zone and season",
           f"Sources: ENTSO-E {'actual load and ' if n > 1 else ''}day-ahead prices; "
           "Open-Meteo ERA5 temperature, one city per zone; 2023–2026.")
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)
