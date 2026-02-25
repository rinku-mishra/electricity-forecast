"""
electricity_forecast.models
============================
Forecasting model implementations.

Available models
----------------
ElectricityForecaster
    Statistical methods: moving average, linear trend, exponential smoothing,
    and optional TimeGPT (Nixtla) integration.

LinearRegressionForecaster
    sklearn-based linear regression with time-series feature engineering
    (trend, hour-of-day cyclic encoding, day-of-week, and lag features).

Both classes return a standard ``pd.DataFrame`` with columns:
    * ``forecast``     – point forecast
    * ``lower_bound``  – lower confidence interval bound
    * ``upper_bound``  – upper confidence interval bound
"""

from .linear_regression import LinearRegressionForecaster
from .statistical import ElectricityForecaster

__all__ = ["ElectricityForecaster", "LinearRegressionForecaster"]
