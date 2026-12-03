"""
electricity_forecast.backtest
==============================
Rolling day-ahead backtest for hourly price forecasts.

Protocol
--------
For every delivery day *D* in the test window the forecast is issued at
**12:00 on D-1** (local time), when the day-ahead auction for *D* closes.
At that moment the prices for every hour up to the end of D-1 are known
(they were published on D-2), so each model receives the history strictly
before ``D 00:00`` and must return a forecast for the 24 hours of *D*
(23 or 25 on daylight-saving days).  Models are refitted every day inside
the loop, so no feature or parameter sees the future.

Models are plain callables ``f(history, target_index) -> Series | DataFrame``.
A DataFrame must hold a ``forecast`` column; any other columns (e.g. an
in-sample ``std``) are kept as ``<model>__<column>`` in the results.

Usage
-----
>>> from electricity_forecast.backtest import rolling_backtest, default_models, summarise
>>> results = rolling_backtest(prices, "2025-12-01", "2026-12-01", default_models())
>>> summarise(results)
"""

from __future__ import annotations

import logging
from typing import Callable, Optional, Union

import numpy as np
import pandas as pd

from electricity_forecast.config import NORWAY_TIMEZONE
from electricity_forecast.models import ElectricityForecaster, LinearRegressionForecaster

logger = logging.getLogger(__name__)

ModelFn = Callable[[pd.Series, pd.DatetimeIndex], Union[pd.Series, pd.DataFrame]]

#: Display names, in report order.
MODEL_LABELS: dict[str, str] = {
    "naive_daily": "Same hour yesterday",
    "naive_weekly": "Same hour last week",
    "moving_average": "Moving average",
    "linear_regression": "Linear regression",
    "linear_regression_reservoir": "Linear regression + reservoir",
    "linear_regression_temperature": "Linear regression + temperature (observed, D-2)",
    "linear_regression_temp_forecast": "Linear regression + temperature of day D (perfect forecast)",
}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


def naive_lag(hours: int) -> ModelFn:
    """
    Baseline: the price *hours* earlier (24 = same hour yesterday).

    On the 25-hour autumn DST day the last hour's exact 24 h lag falls inside
    the target day itself (not yet known), so the same clock hour one hour
    further back is used instead.
    """

    def _fn(history: pd.Series, target: pd.DatetimeIndex) -> pd.Series:
        exact = history.reindex(target - pd.Timedelta(hours=hours)).to_numpy()
        clock = history.reindex(target - pd.Timedelta(hours=hours + 1)).to_numpy()
        return pd.Series(exact, index=target).fillna(pd.Series(clock, index=target))

    return _fn


def moving_average_model(history_days: int = 14) -> ModelFn:
    """``ElectricityForecaster`` moving-average method on the last *history_days*."""
    fc = ElectricityForecaster(api_token=None)

    def _fn(history: pd.Series, target: pd.DatetimeIndex) -> pd.Series:
        out = fc.simple_forecast(history.iloc[-24 * history_days:], periods=len(target),
                                 method="moving_average")
        if out is None:
            return pd.Series(np.nan, index=target)
        return pd.Series(out["forecast"].to_numpy()[: len(target)], index=target)

    return _fn


def linear_regression_model(
    train_days: int = 56,
    lag_hours: tuple[int, ...] = (24, 168),
    exog: Optional[pd.DataFrame] = None,
) -> ModelFn:
    """
    ``LinearRegressionForecaster`` refitted daily on the last *train_days*.

    *exog* holds exogenous features indexed by the time each value became
    **available** (not the time it describes), so only values published
    before the issue time are used.
    """

    def _fn(history: pd.Series, target: pd.DatetimeIndex) -> pd.DataFrame:
        train = history.iloc[-24 * train_days:]
        model = LinearRegressionForecaster(lag_hours=lag_hours)
        if exog is None:
            model.fit(train)
            fc, std = model.predict(len(target), return_std=True)  # type: ignore[misc]
        else:
            issue = target[0] - pd.Timedelta(hours=12)
            known = exog[exog.index <= issue]
            idx = train.index.union(target)
            feats = known.reindex(known.index.union(idx)).sort_index().ffill().reindex(idx)
            model.fit(train, exog=feats.loc[train.index])
            fc, std = model.predict(len(target), return_std=True,  # type: ignore[misc]
                                    exog=feats.loc[target])
        return pd.DataFrame({"forecast": fc.to_numpy(), "std": std.to_numpy()}, index=target)

    return _fn


def default_models() -> dict[str, ModelFn]:
    """Baselines plus the two models shipped in this package."""
    return {
        "naive_daily": naive_lag(24),
        "naive_weekly": naive_lag(168),
        "moving_average": moving_average_model(),
        "linear_regression": linear_regression_model(),
    }


# ---------------------------------------------------------------------------
# Backtest loop
# ---------------------------------------------------------------------------


def rolling_backtest(
    prices: pd.Series,
    start: Union[str, pd.Timestamp],
    end: Union[str, pd.Timestamp],
    models: dict[str, ModelFn],
    tz: str = NORWAY_TIMEZONE,
    min_history_days: int = 60,
) -> pd.DataFrame:
    """
    Run a rolling day-ahead backtest over delivery days ``[start, end)``.

    Parameters
    ----------
    prices : pd.Series
        Hourly prices with a tz-aware index.
    start, end : date-like
        First and (exclusive) last delivery day, as local dates in *tz*.
    models : dict
        Name → model callable (see module docstring).
    min_history_days : int
        Skip days with less history than this.

    Returns
    -------
    pd.DataFrame
        One row per target hour, indexed by local timestamp, with columns
        ``delivery_day``, ``hour``, ``actual`` and one column per model.
    """
    s = prices.dropna().tz_convert(tz).sort_index()
    days = pd.date_range(_local_day(start, tz), _local_day(end, tz), freq="D", inclusive="left")
    rows: list[pd.DataFrame] = []
    for day in days:
        cutoff = day  # D 00:00 local: everything strictly before is known at noon D-1
        history = s[s.index < cutoff]
        target = s.index[(s.index >= day) & (s.index < day + pd.DateOffset(days=1))]
        if len(target) == 0:
            continue
        if len(history) < 24 * min_history_days:
            logger.debug("Skipping %s: only %d hours of history", day.date(), len(history))
            continue
        frame = pd.DataFrame({"delivery_day": day.date(), "hour": target.hour,
                              "actual": s.loc[target].to_numpy()}, index=target)
        for name, fn in models.items():
            guarded = _GuardedHistory(history, cutoff)
            out = fn(guarded.series, target)
            guarded.check()
            if isinstance(out, pd.DataFrame):
                frame[name] = out["forecast"].reindex(target).to_numpy()
                for col in out.columns.drop("forecast"):
                    frame[f"{name}__{col}"] = out[col].reindex(target).to_numpy()
            else:
                frame[name] = out.reindex(target).to_numpy()
        rows.append(frame)
    if not rows:
        raise ValueError("No backtest days had enough history and data.")
    return pd.concat(rows)


class _GuardedHistory:
    """Hands a model a copy of the history and verifies it was not extended."""

    def __init__(self, history: pd.Series, cutoff: pd.Timestamp) -> None:
        self.series = history.copy()
        self.cutoff = cutoff

    def check(self) -> None:
        if len(self.series) and self.series.index.max() >= self.cutoff:
            raise RuntimeError("Look-ahead: model history extends past the issue cutoff.")


def _local_day(value: Union[str, pd.Timestamp], tz: str) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    ts = ts.tz_localize(tz) if ts.tz is None else ts.tz_convert(tz)
    return ts.normalize()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def model_columns(results: pd.DataFrame) -> list[str]:
    """Forecast columns in *results*, in :data:`MODEL_LABELS` order."""
    cols = [c for c in results.columns if c not in ("delivery_day", "hour", "actual") and "__" not in c]
    order = list(MODEL_LABELS)
    return sorted(cols, key=lambda c: order.index(c) if c in order else len(order))


def summarise(results: pd.DataFrame, spike_quantile: float = 0.95,
              reference: str = "naive_weekly") -> pd.DataFrame:
    """
    Headline metrics per model.

    Columns: ``MAE``, ``RMSE``, ``MAE_spikes`` (hours whose actual price is
    in the top ``1 - spike_quantile`` of the test period), ``skill_vs_<ref>``
    (1 - MAE / MAE_ref; positive means better than the reference) and
    ``worst_month_MAE``.
    """
    threshold = results["actual"].quantile(spike_quantile)
    spikes = results["actual"] >= threshold
    monthly = monthly_mae(results)
    out = {}
    for m in model_columns(results):
        err = results[m] - results["actual"]
        ok = err.notna()
        out[m] = {
            "MAE": err[ok].abs().mean(),
            "RMSE": float(np.sqrt((err[ok] ** 2).mean())),
            "MAE_spikes": err[ok & spikes].abs().mean(),
            "worst_month_MAE": monthly[m].max(),
            "n_hours": int(ok.sum()),
        }
    table = pd.DataFrame(out).T
    if reference in table.index:
        table[f"skill_vs_{reference}"] = 1 - table["MAE"] / table.loc[reference, "MAE"]
    table.attrs["spike_threshold"] = float(threshold)
    return table


def monthly_mae(results: pd.DataFrame) -> pd.DataFrame:
    """MAE per calendar month (rows) and model (columns)."""
    month = pd.PeriodIndex(pd.to_datetime(results["delivery_day"]), freq="M")
    errs = results[model_columns(results)].sub(results["actual"], axis=0).abs()
    return errs.groupby(month).mean()


SEASONS: dict[int, str] = {12: "winter", 1: "winter", 2: "winter",
                           3: "spring", 4: "spring", 5: "spring",
                           6: "summer", 7: "summer", 8: "summer",
                           9: "autumn", 10: "autumn", 11: "autumn"}


def seasonal_mae(results: pd.DataFrame) -> pd.DataFrame:
    """MAE per meteorological season (Dec–Feb winter, Jun–Aug summer, …) and model."""
    season = pd.to_datetime(results["delivery_day"]).dt.month.map(SEASONS)
    errs = results[model_columns(results)].sub(results["actual"], axis=0).abs()
    out = errs.groupby(season.to_numpy()).mean()
    return out.reindex([s for s in ("winter", "spring", "summer", "autumn") if s in out.index])


def interval_coverage(
    results: pd.DataFrame,
    model: str = "linear_regression",
    level: float = 0.90,
    window_days: int = 60,
) -> pd.DataFrame:
    """
    Compare two prediction intervals for *model* at nominal *level*.

    * ``in_sample`` – forecast ± z·(in-sample RMSE), what the model reports.
    * ``out_of_sample`` – forecast ± the *level* quantile of absolute errors
      at the same hour of day over the previous *window_days* backtest days
      (split-conformal style; only days whose prices were known at issue
      time are used).

    Returns coverage (share of actuals inside) and mean width per method,
    evaluated on days with a full error window.
    """
    from scipy.stats import norm  # sklearn dependency, always installed

    z = float(norm.ppf(0.5 + level / 2))
    df = results[["delivery_day", "hour", "actual", model]].copy()
    df["abs_err"] = (df[model] - df["actual"]).abs()
    std_col = f"{model}__std"
    days = sorted(df["delivery_day"].unique())
    width_oos = pd.Series(np.nan, index=df.index)
    for i, day in enumerate(days):
        if i < window_days:
            continue
        past = df[df["delivery_day"].isin(days[i - window_days:i])]
        q = past.groupby("hour")["abs_err"].quantile(level)
        today = df["delivery_day"] == day
        width_oos[today] = df.loc[today, "hour"].map(q).to_numpy()

    evaluated = width_oos.notna()
    rows = {}
    if std_col in results:
        half = z * results.loc[evaluated, std_col]
        inside = df.loc[evaluated, "abs_err"] <= half
        rows["in_sample"] = {"coverage": inside.mean(), "mean_width": 2 * half.mean()}
    half = width_oos[evaluated]
    inside = df.loc[evaluated, "abs_err"] <= half
    rows["out_of_sample"] = {"coverage": inside.mean(), "mean_width": 2 * half.mean()}
    out = pd.DataFrame(rows).T
    out.attrs.update(level=level, n_hours=int(evaluated.sum()))
    return out
