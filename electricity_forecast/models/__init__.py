"""Forecasting models."""

from .linear_regression import LinearRegressionForecaster
from .statistical import ElectricityForecaster

__all__ = ["ElectricityForecaster", "LinearRegressionForecaster"]
