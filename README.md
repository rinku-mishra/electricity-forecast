# ⚡ Electricity Forecast

> European electricity market data fetching, exploration, and forecasting toolkit  
> powered by the **ENTSO-E Transparency Platform API**.

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-red)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Table of Contents

1. [Overview](#overview)
2. [Project Structure](#project-structure)
3. [Quick Start](#quick-start)
4. [Dashboard](#dashboard)
5. [CLI Scripts](#cli-scripts)
6. [Package API](#package-api)
7. [Testing](#testing)
8. [Configuration Reference](#configuration-reference)
9. [Deployment](#deployment)
10. [Contributing](#contributing)

---

## Overview

This project provides three layers of tooling for European electricity market data:

| Layer | Description |
|---|---|
| **Core package** (`electricity_forecast/`) | Data client, config, and two forecast models |
| **Streamlit dashboard** (`app/`) | Interactive multi-page web UI |
| **CLI scripts** (`scripts/`) | Headless analysis and back-testing |

**Data source**: [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) – the official pan-European electricity market data provider. Covers 25+ countries with hourly day-ahead prices, load forecasts, and generation data.

**Forecast models**:
- **Moving Average** – fast baseline with seasonal adjustment and 95 % CI
- **Linear Regression** – sklearn model with engineered features (trend, cyclic hour, DOW, lag-24/168)
- **TimeGPT** *(optional)* – Nixtla foundation model via `nixtlats` + `TIMEGPT_API_KEY`

---

## Project Structure

```
electricity_forecast/               ← project root
│
├── electricity_forecast/           ← Python package
│   ├── __init__.py
│   ├── config.py                   ← constants, defaults, colour palette
│   ├── data/
│   │   ├── __init__.py
│   │   └── entsoe_client.py        ← EntsoeDataExplorer + DataStructureInfo
│   └── models/
│       ├── __init__.py
│       ├── statistical.py          ← ElectricityForecaster (MA, linear, exp)
│       └── linear_regression.py    ← LinearRegressionForecaster (sklearn)
│
├── app/                            ← Streamlit multi-page app
│   ├── main.py                     ← Home / landing page
│   └── pages/
│       ├── 01_Data_Explorer.py     ← Fetch, inspect, chart, quick forecast
│       ├── 02_LR_Forecast.py       ← LR model with feature engineering
│       └── 03_Model_Comparison.py  ← Back-test MA vs LR
│
├── scripts/                        ← Headless CLI tools
│   ├── run_analysis.py             ← Fetch + plot + stats (CI-friendly)
│   └── compare_models.py           ← Back-test and print metrics
│
├── tests/
│   ├── __init__.py
│   └── test_api.py                 ← Unit + integration tests
│
├── docs/
│   ├── DATA_GUIDE.md               ← ENTSO-E data types & analysis ideas
│   ├── SETUP_TOKEN.md              ← Detailed token setup instructions
│   └── TIMEGPT_SETUP.md            ← Optional TimeGPT integration guide
│
├── outputs/                        ← Generated plots (git-ignored)
│   └── .gitkeep
│
├── .env.example                    ← Copy to .env and fill in your token
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

---

## Quick Start

### 1. Clone / download

```bash
git clone https://github.com/<your-username>/electricity-forecast.git
cd electricity-forecast
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

For development tools (pytest, ruff, mypy):
```bash
pip install -r requirements-dev.txt
```

### 4. Configure your ENTSO-E API token

```bash
cp .env.example .env
# Open .env and replace the placeholder with your real token
```

See [docs/SETUP_TOKEN.md](docs/SETUP_TOKEN.md) for how to obtain a token.

### 5. Verify the connection

```bash
python -m electricity_forecast.data.entsoe_client --country FR
```

You should see a data structure table with ~24 hourly price rows.

---

## Dashboard

The Streamlit app has three pages accessible from the sidebar:

```bash
streamlit run app/main.py
```

Then open **http://localhost:8501**.

| Page | Description |
|---|---|
| 📊 Data Explorer | Fetch prices, inspect structure, view stats & chart, quick forecast |
| 📈 LR Forecast | Train LR model, plot history + forecast with 95 % CI, download CSV |
| ⚖️ Model Comparison | Back-test MA vs LR, compare RMSE / MAE, download results |

**Performance**: all API calls are cached for 5 minutes (`@st.cache_data(ttl=300)`), so changing chart settings or forecast horizons is instant after the first fetch.

---

## CLI Scripts

### Full analysis (fetch + plot)

```bash
# France, 7 days, 48-hour forecast (defaults)
python scripts/run_analysis.py

# Custom options
python scripts/run_analysis.py --country DE --days 14 --forecast-hours 24
python scripts/run_analysis.py --country ES --no-load   # skip load data
```

Output plots are saved to `outputs/`.

### Model back-test

```bash
# France, 21 days history, 48-hour holdout (defaults)
python scripts/compare_models.py

# Custom
python scripts/compare_models.py --country FR --days 30 --hours 72
```

### ENTSO-E data explorer (CLI)

```bash
# Quick data structure inspection
python -m electricity_forecast.data.entsoe_client --country FR
python -m electricity_forecast.data.entsoe_client -c DE --days-ago-end 14 --days-span 3 -v
```

---

## Package API

```python
from electricity_forecast.data import EntsoeDataExplorer
from electricity_forecast.models import ElectricityForecaster, LinearRegressionForecaster

# ── Fetch data ────────────────────────────────────────────────────────────────
explorer = EntsoeDataExplorer()                     # reads ENTSOE_API_TOKEN from env
info = explorer.fetch_day_ahead_prices("FR")        # returns DataStructureInfo
print(info.statistics)                              # {'mean': 62.3, 'min': 10.1, ...}
print(info.count)                                   # 24

# ── Statistical forecasting ────────────────────────────────────────────────────
fc = ElectricityForecaster()
prices = fc.fetch_day_ahead_prices("FR")            # pd.Series
forecast = fc.simple_forecast(prices, periods=48, method="moving_average")
# forecast: pd.DataFrame with columns [forecast, lower_bound, upper_bound]

# ── Linear Regression forecasting ─────────────────────────────────────────────
model = LinearRegressionForecaster(lag_hours=(24, 168))
model.fit(prices)
fc_df = model.forecast_df(48, confidence=0.95)
print(fc_df.head())
```

### Key classes

| Class | Module | Description |
|---|---|---|
| `EntsoeDataExplorer` | `electricity_forecast.data` | Fetches ENTSO-E prices with retry + structured output |
| `DataStructureInfo` | `electricity_forecast.data` | Immutable result dataclass from every fetch |
| `ElectricityForecaster` | `electricity_forecast.models` | Statistical baseline models |
| `LinearRegressionForecaster` | `electricity_forecast.models` | sklearn LR with time-series features |

---

## Testing

```bash
# Run all tests (unit tests only – no API required)
python -m pytest tests/ -v

# Run with coverage report
python -m pytest tests/ --cov=electricity_forecast --cov-report=term-missing

# Run including live API tests (requires ENTSOE_API_TOKEN)
ENTSOE_API_TOKEN=<your_token> python -m pytest tests/ -v

# Or use the standalone test runner
python tests/test_api.py
```

Tests are split into:
- **Unit tests** – no API calls, run always (synthetic data)
- **Integration tests** – marked `@unittest.skipIf(token_missing)`, skipped in CI

---

## Configuration Reference

All project-wide constants live in `electricity_forecast/config.py`.

| Constant | Default | Description |
|---|---|---|
| `DEFAULT_TIMEZONE` | `"Europe/Brussels"` | Timezone for all timestamps |
| `DEFAULT_COUNTRY` | `"FR"` | Fallback country code |
| `DEFAULT_RETRY_COUNT` | `3` | API call retry attempts |
| `DEFAULT_RETRY_DELAY` | `2.0 s` | Initial back-off (doubles each retry) |
| `DEFAULT_FORECAST_PERIODS` | `48` | Default forecast horizon (hours) |
| `CACHE_TTL_SECONDS` | `300` | Streamlit cache lifetime |
| `CONFIDENCE_Z_95` | `1.96` | Z-score for 95 % CI |

Environment variables (set in `.env`):

| Variable | Required | Description |
|---|---|---|
| `ENTSOE_API_TOKEN` | **Yes** | ENTSO-E personal API token |
| `TIMEGPT_API_KEY` | No | Nixtla TimeGPT key (optional) |

---

## Deployment

### Local / development

```bash
streamlit run app/main.py
```

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
EXPOSE 8501
CMD ["streamlit", "run", "app/main.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

```bash
docker build -t electricity-forecast .
docker run -p 8501:8501 -e ENTSOE_API_TOKEN=<your_token> electricity-forecast
```

### Streamlit Cloud

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) → **New app**.
3. Set **Main file path** to `app/main.py`.
4. Add `ENTSOE_API_TOKEN` in **Advanced settings → Secrets**.

### Heroku / Railway / Fly.io

Add a `Procfile`:
```
web: streamlit run app/main.py --server.port=$PORT --server.address=0.0.0.0
```

Set the `ENTSOE_API_TOKEN` environment variable in the platform's dashboard.

---

## Contributing

1. Fork the repository and create a feature branch.
2. Install dev dependencies: `pip install -r requirements-dev.txt`
3. Run the test suite: `python -m pytest tests/ -v`
4. Lint your code: `ruff check . && ruff format .`
5. Open a pull request with a clear description.

---

## Data Attribution

Data provided by the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/)  
under the [ENTSO-E terms of use](https://transparency.entsoe.eu/content/static_content/Static%20content/terms%20and%20conditions/Terms%20and%20Conditions.html).

---

*Built with [Streamlit](https://streamlit.io/), [Plotly](https://plotly.com/), [entsoe-py](https://github.com/EnergieID/entsoe-py), and [scikit-learn](https://scikit-learn.org/).*
