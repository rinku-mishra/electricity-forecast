# TimeGPT Integration Guide

## What is TimeGPT?

TimeGPT is Nixtla's advanced time series forecasting API that uses transformer models. It can provide **up to 42% better accuracy** than simple forecasting methods for electricity price forecasting.

## Benefits Over Simple Methods

✅ **Better Accuracy**: Up to 42% improvement over baseline methods  
✅ **Handles Complex Patterns**: Better at capturing seasonality, trends, and anomalies  
✅ **Designed for Energy**: Specifically optimized for electricity/energy forecasting  
✅ **Zero-Shot**: No training required - works out of the box  
✅ **Fast**: 90% faster than deep learning models  

## Setup Instructions

### 1. Install the Package

```bash
pip install nixtlats
```

### 2. Get Your API Key

1. Sign up at: https://nixtla.io/
2. Get your API key from the dashboard
3. Add it to your `.env` file:

```bash
echo 'TIMEGPT_API_KEY="your_api_key_here"' >> .env
```

Or manually add to `.env`:
```
TIMEGPT_API_KEY="your_api_key_here"
```

### 3. Use TimeGPT in Your Code

The script now supports TimeGPT as a forecasting method:

```python
# Use TimeGPT for forecasting
forecast = forecaster.simple_forecast(
    series=prices, 
    periods=48, 
    method='timegpt'  # Use TimeGPT instead of 'moving_average', 'linear', or 'exponential'
)
```

### 4. Update Your Plotting Functions

You can modify the plotting functions to use TimeGPT:

```python
# In plot_prices_with_forecast method, change:
forecast = self.simple_forecast(prices, periods=forecast_periods, method='moving_average')
# To:
forecast = self.simple_forecast(prices, periods=forecast_periods, method='timegpt')
```

## How It Works

1. **Automatic Fallback**: If TimeGPT is not available (no API key or package not installed), the script automatically falls back to simple forecasting methods
2. **Same Interface**: Uses the same `simple_forecast()` method - just change the `method` parameter
3. **Same Output Format**: Returns the same DataFrame format with forecast, upper_bound, and lower_bound

## Cost Considerations

⚠️ **Note**: TimeGPT is a paid API service. Check pricing at: https://nixtla.io/pricing

- Free tier may be available for testing
- Pay-per-use pricing for production
- Consider caching forecasts to reduce API calls

## Comparison: Simple Methods vs TimeGPT

| Feature | Simple Methods | TimeGPT |
|---------|---------------|---------|
| Accuracy | Baseline | Up to 42% better |
| Setup | Free | Requires API key |
| Speed | Very Fast | Fast (90% faster than deep learning) |
| Complexity | Low | Medium (API dependency) |
| Cost | Free | Paid service |
| Best For | Quick forecasts, offline use | Production, high accuracy needs |

## Example Usage

```python
from electricity_forecast import ElectricityForecaster
import os
from dotenv import load_dotenv

load_dotenv()

# Initialize forecaster
forecaster = ElectricityForecaster()

# Fetch data
prices = forecaster.fetch_day_ahead_prices(country_code='DE')

# Forecast with TimeGPT
forecast_timegpt = forecaster.simple_forecast(
    prices, 
    periods=48, 
    method='timegpt'
)

# Compare with simple method
forecast_simple = forecaster.simple_forecast(
    prices, 
    periods=48, 
    method='moving_average'
)

# TimeGPT should provide better accuracy!
```

## Troubleshooting

### "TimeGPT not available"
- Install: `pip install nixtlats`
- Check if package is installed: `pip list | grep nixtlats`

### "TimeGPT API key not found"
- Add `TIMEGPT_API_KEY` to your `.env` file
- Or export: `export TIMEGPT_API_KEY="your_key"`

### "TimeGPT forecast failed"
- Check your API key is valid
- Check your internet connection
- Verify you have API credits/quota
- Check TimeGPT status: https://nixtla.io/

## Recommendation

**For Learning/Testing**: Use simple methods (free, fast, good enough)  
**For Production/Accuracy**: Use TimeGPT (better accuracy, requires API key)

The script automatically falls back to simple methods if TimeGPT isn't available, so you can always run it!
