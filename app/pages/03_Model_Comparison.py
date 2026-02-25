"""
app/pages/03_Model_Comparison.py – Model Comparison Page
=========================================================
Streamlit page: back-test Moving Average vs. Linear Regression on a
held-out window of ENTSO-E day-ahead price data, reporting MSE, RMSE,
and MAE side-by-side.

Methodology
-----------
1. Fetch *N* days of hourly prices.
2. Split: train = all but last *H* hours; test = last *H* hours.
3. Both models forecast *H* hours from the train set end.
4. Predictions are aligned to the test timestamps.
5. Error metrics are computed on the common index.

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

import numpy as np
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
from electricity_forecast.models import ElectricityForecaster, LinearRegressionForecaster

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


def _evaluate(actual: pd.Series, pred: pd.Series) -> dict | None:
    """Compute MSE, RMSE, MAE on the common index of *actual* and *pred*."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    common = actual.index.intersection(pred.index)
    if len(common) == 0:
        return None
    a = actual.reindex(common).dropna()
    p = pred.reindex(common).dropna()
    common = a.index.intersection(p.index)
    a, p = a.reindex(common), p.reindex(common)
    if len(a) == 0:
        return None
    mse = mean_squared_error(a, p)
    return {
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "MAE": float(mean_absolute_error(a, p)),
        "n": int(len(a)),
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    st.title("⚖️ Model Comparison")
    st.caption(
        "Back-test **Moving Average** vs **Linear Regression** on a held-out window "
        "of ENTSO-E day-ahead prices."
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
    st.sidebar.markdown("### Comparison settings")
    country = st.sidebar.selectbox(
        "Country",
        options=SUPPORTED_COUNTRIES,
        index=SUPPORTED_COUNTRIES.index(DEFAULT_COUNTRY) if DEFAULT_COUNTRY in SUPPORTED_COUNTRIES else 0,
    )
    days_back = st.sidebar.slider(
        "History (days)",
        min_value=7, max_value=60, value=21,
        help="Total history fetched (train + holdout).",
    )
    holdout_hours = st.sidebar.slider(
        "Holdout window (hours)",
        min_value=12, max_value=168, value=48, step=12,
        help="Last N hours used as the test set; the rest is the train set.",
    )

    if st.sidebar.button("▶ Run comparison", type="primary", use_container_width=True):
        min_required = holdout_hours + 168  # at least one week of lags for LR
        if days_back * 24 < min_required:
            st.sidebar.warning(
                f"Increase history to at least {min_required // 24 + 1} days "
                f"(holdout + 7 day lag for LR model)."
            )
            return

        end = pd.Timestamp.now(tz=DEFAULT_TIMEZONE) - timedelta(days=1)
        start = end - timedelta(days=days_back)
        with st.spinner(f"Fetching {country} prices…"):
            series = _fetch_series(country, str(start), str(end))

        if series is None or len(series) < holdout_hours + 168:
            st.error(
                "Not enough data returned. Try a longer history window or a different country."
            )
            return

        # Ensure tz
        if series.index.tz is None:
            series.index = series.index.tz_localize(DEFAULT_TIMEZONE, ambiguous="infer")

        train = series.iloc[:-holdout_hours]
        actual = series.iloc[-holdout_hours:]

        st.session_state["cmp_train"] = train
        st.session_state["cmp_actual"] = actual
        st.session_state["cmp_country"] = country
        st.session_state["cmp_holdout"] = holdout_hours

    # ── Guard ────────────────────────────────────────────────────────────────
    if "cmp_train" not in st.session_state:
        st.info("Configure the settings in the sidebar and click **Run comparison**.")
        return

    train: pd.Series = st.session_state["cmp_train"]
    actual: pd.Series = st.session_state["cmp_actual"]
    country_label: str = st.session_state.get("cmp_country", "??")
    holdout: int = st.session_state.get("cmp_holdout", holdout_hours)

    st.success(
        f"✓ Train: **{len(train)}** points | Test (holdout): **{len(actual)}** points "
        f"| Country: **{country_label}**"
    )

    # ── Run models ────────────────────────────────────────────────────────────
    actual_index = actual.index
    pred_ma: pd.Series | None = None
    pred_lr: pd.Series | None = None
    err_ma: str | None = None
    err_lr: str | None = None

    with st.spinner("Running Moving Average…"):
        try:
            ef = ElectricityForecaster(api_token=os.getenv("ENTSOE_API_TOKEN"))
            fc_ma = ef.simple_forecast(train, periods=holdout, method="moving_average")
            if fc_ma is not None:
                raw_arr = np.asarray(fc_ma["forecast"].iloc[:len(actual_index)])
                pred_ma = pd.Series(raw_arr, index=actual_index)
        except Exception as exc:
            err_ma = str(exc)

    with st.spinner("Training and running Linear Regression…"):
        try:
            lr = LinearRegressionForecaster(lag_hours=(24, 168))
            lr.fit(train)
            fc_lr = lr.forecast_df(holdout)
            raw_arr_lr = np.asarray(fc_lr["forecast"].iloc[:len(actual_index)])
            pred_lr = pd.Series(raw_arr_lr, index=actual_index)
        except Exception as exc:
            err_lr = str(exc)

    if err_ma:
        st.warning(f"Moving Average model error: {err_ma}")
    if err_lr:
        st.warning(f"Linear Regression model error: {err_lr}")

    # ── Metrics ───────────────────────────────────────────────────────────────
    metrics_ma = _evaluate(actual, pred_ma) if pred_ma is not None else None
    metrics_lr = _evaluate(actual, pred_lr) if pred_lr is not None else None

    st.markdown("### Evaluation metrics")
    st.caption(f"Holdout: last {holdout} hours · Actual mean: {actual.mean():.2f} €/MWh")

    mcol1, mcol2 = st.columns(2)

    with mcol1:
        st.markdown("**Moving Average**")
        if metrics_ma:
            c1, c2, c3 = st.columns(3)
            c1.metric("RMSE", f"{metrics_ma['RMSE']:.2f}")
            c2.metric("MAE", f"{metrics_ma['MAE']:.2f}")
            c3.metric("MSE", f"{metrics_ma['MSE']:.2f}")
        else:
            st.info("No metrics (model failed).")

    with mcol2:
        st.markdown("**Linear Regression**")
        if metrics_lr:
            c1, c2, c3 = st.columns(3)
            c1.metric("RMSE", f"{metrics_lr['RMSE']:.2f}")
            c2.metric("MAE", f"{metrics_lr['MAE']:.2f}")
            c3.metric("MSE", f"{metrics_lr['MSE']:.2f}")
        else:
            st.info("No metrics (model failed).")

    # Winner badge
    if metrics_ma and metrics_lr:
        if metrics_lr["RMSE"] < metrics_ma["RMSE"]:
            delta = metrics_ma["RMSE"] - metrics_lr["RMSE"]
            st.markdown(
                f'<span class="winner-badge">🏆 Linear Regression wins</span> '
                f'by **{delta:.2f} RMSE** on this holdout period.',
                unsafe_allow_html=True,
            )
        elif metrics_ma["RMSE"] < metrics_lr["RMSE"]:
            delta = metrics_lr["RMSE"] - metrics_ma["RMSE"]
            st.markdown(
                f'<span class="winner-badge">🏆 Moving Average wins</span> '
                f'by **{delta:.2f} RMSE** on this holdout period.',
                unsafe_allow_html=True,
            )
        else:
            st.markdown("**Tie** – both models have identical RMSE.")

    # ── Chart ─────────────────────────────────────────────────────────────────
    st.markdown("### Actual vs. forecasts")
    try:
        import plotly.graph_objects as go

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=actual.index, y=actual.values,
            mode="lines", name="Actual",
            line=dict(color="#1a1a1a", width=2.5),
            hovertemplate="%{x|%Y-%m-%d %H:%M}<br>Actual: <b>%{y:.2f}</b><extra></extra>",
        ))
        if pred_ma is not None:
            fig.add_trace(go.Scatter(
                x=pred_ma.index, y=pred_ma.values,
                mode="lines", name="Moving Average",
                line=dict(color=CHART_COLOURS[0], width=1.5, dash="dash"),
            ))
        if pred_lr is not None:
            fig.add_trace(go.Scatter(
                x=pred_lr.index, y=pred_lr.values,
                mode="lines", name="Linear Regression",
                line=dict(color=CHART_COLOURS[1], width=1.5, dash="dashdot"),
            ))
        fig.update_layout(
            title=f"{country_label} – Actual vs. Forecasts (holdout {holdout} h)",
            xaxis_title="Time",
            yaxis_title="Price (€/MWh)",
            template="plotly_white",
            height=480,
            hovermode="x unified",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        # Download
        download_df = pd.DataFrame({"actual": actual})
        if pred_ma is not None:
            download_df["moving_average"] = pred_ma
        if pred_lr is not None:
            download_df["linear_regression"] = pred_lr
        st.download_button(
            "⬇ Download comparison CSV",
            data=download_df.to_csv(),
            file_name=f"{country_label}_model_comparison_{holdout}h.csv",
            mime="text/csv",
        )

    except ImportError:
        st.warning("Install plotly for charts: `pip install plotly`")

    # ── Full metrics table ────────────────────────────────────────────────────
    with st.expander("Full metrics table"):
        rows = []
        if metrics_ma:
            rows.append({"Model": "Moving Average", **metrics_ma})
        if metrics_lr:
            rows.append({"Model": "Linear Regression", **metrics_lr})
        if rows:
            st.dataframe(pd.DataFrame(rows).round(4), use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
