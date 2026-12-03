# Electricity Forecast: Norway's five price zones

Hourly day-ahead electricity prices for Norway's bidding zones NO1–NO5,
with reservoir data, an honest rolling backtest, and simple models
compared against the baselines a power analyst checks first.

Data: [ENTSO-E Transparency Platform](https://transparency.entsoe.eu/) (prices),
[NVE](https://www.nve.no/) reservoir statistics, daily temperature from the
[Open-Meteo](https://open-meteo.com/) ERA5 archive (or
[MET Norway Frost](https://frost.met.no/) stations when a client ID is set),
and ENTSO-E actual load.

## Findings (data to 4 December 2026)

**1. One country, five prices.** Southern Norway (NO1, NO2, NO5) and the
north (NO3, NO4) are separated by grid bottlenecks. In 2025 NO2 averaged
65 EUR/MWh and NO4 9 EUR/MWh; in 2026 the gap between the highest and
lowest zone widened to 88 EUR/MWh.

![Monthly average price per zone](outputs/zone_monthly_prices.png)

| Annual mean, EUR/MWh | NO1 | NO2 | NO3 | NO4 | NO5 |
|---|---:|---:|---:|---:|---:|
| 2023 | 67.0 | 79.4 | 38.6 | 29.9 | 67.0 |
| 2024 | 42.0 | 50.1 | 28.2 | 23.3 | 41.0 |
| 2025 | 58.4 | 65.4 | 21.1 | 8.7 | 46.9 |
| 2026 (to 4 Dec) | 117.2 | 121.3 | 89.4 | 33.5 | 116.5 |

**2. Reservoirs and price move together in NO2.** Since mid-2025 NO2's
reservoirs have been below their 20-year median, and by late November 2026
they stood at 48 % — 31 points below normal and under the 20-year minimum
for the week. Weekly price and reservoir deviation correlate at −0.71 over
2023–2026. Both series trend, so this is a correlation, not a measured
effect.

![Reservoir deviation and weekly price, NO2](outputs/reservoir_vs_price_NO2.png)

**3. A cold day costs more, but only in winter.** Norway heats largely
with electricity: Oslo's zone uses twice as much power in winter as in
summer. A winter day colder than the rest of its month pulls demand up in
every zone (correlation −0.83) and price up in the south. In summer the
price link disappears. Comparing each day with
its own month's average (which removes the seasonal cycle and the 2026
price jump):

| Per 1 °C colder than the month's average | NO1 | NO2 | NO3 | NO4 | NO5 |
|---|---:|---:|---:|---:|---:|
| Price, winter (EUR/MWh) | +3.2 | +3.8 | +3.7 | +0.9 | +2.2 |
| Price, summer (EUR/MWh) | −1.0 | −2.7 | −0.8 | +0.1 | −0.7 |
| Coldest 10 % of winter days vs month average (EUR/MWh) | +24 | +17 | +28 | +10 | +13 |
| Consumption, winter (MW) | +103 | +70 | +50 | +26 | +30 |
| Consumption, summer (MW) | +30 | +22 | +19 | +17 | +8 |

![Winter vs summer temperature effect on price, NO1](outputs/temperature_by_season_NO1.png)

- Demand reacts everywhere, but price only where the grid is tight. The far
  north (NO4, Tromsø) is the coldest zone and its demand still rises on
  cold days, yet its price barely moves: it has a large power surplus and
  limited transmission south.
- In summer NO2 prices rise slightly on *warm* days. NO2 is the zone most
  tied to Germany and the UK by cable, so the continent's summer demand
  probably matters more there than Norwegian weather.
- Cold, calm high-pressure days also bring little wind, so the winter slope
  mixes heating demand with weather that travels with it. It is an
  association, not a causal estimate.

![Temperature sensitivity by zone and season](outputs/temperature_sensitivity_zones.png)

**4. A simple model barely beats "same hour yesterday".** Rolling day-ahead
backtest for NO2, December 2025 – November 2026 (365 days, 8 760 hours):

| Model | MAE | RMSE | MAE, top-5 % hours | Worst month MAE | Skill vs last week |
|---|---:|---:|---:|---:|---:|
| Same hour yesterday | 19.6 | 30.7 | **33.4** | 29.3 | 30 % |
| Same hour last week | 28.2 | 42.3 | 64.5 | 48.6 | 0 % |
| Moving average | 22.8 | 32.0 | 35.5 | 31.7 | 19 % |
| Linear regression | **19.4** | **27.2** | 37.6 | **28.2** | 31 % |
| Linear regression + reservoir | **19.4** | **27.2** | 34.8 | 28.3 | 31 % |
| Linear regression + temperature, observed (D-2) | 19.7 | 27.3 | 36.6 | 28.4 | 30 % |
| Linear regression + temperature of day D ¹ | **19.4** | **26.8** | **32.8** | 28.9 | 31 % |

EUR/MWh; top-5 % hours are those with actual price ≥ 199 EUR/MWh.
¹ Uses the *observed* temperature of the delivery day as a stand-in for a
perfect day-ahead weather forecast, so it is an upper bound, not a tradeable result.

- Every model beats *same hour last week* by about 30 %, but the regression
  only ties *same hour yesterday* on MAE, and does worse on price spikes.
- Adding the reservoir deviation leaves the average unchanged but cuts the
  spike-hour error from 37.6 to 34.8 EUR/MWh.
- Yesterday's observed temperature does not help: what moves D's price is
  D's own weather. With D's temperature (a perfect weather forecast) the
  spike-hour error falls to 32.8 EUR/MWh, the only model that beats
  *same hour yesterday* on spikes. The value of temperature is in the
  forecast, not the history.
- The regression's 90 % interval covered 87 % of outcomes over the year,
  ranging from 97 % in calm months to 75 % in September 2026, when errors
  jumped. An interval built from the previous 60 days' out-of-sample errors
  per hour also covered 87 %: both lag behind a sudden rise in volatility.

![Monthly backtest error by model, NO2](outputs/backtest_NO2_monthly_mae.png)

Reproduce: `python scripts/compare_models.py --with-reservoir --with-temperature`.

## Dashboard

`streamlit run app/main.py` opens an interactive version of the findings:

![Dashboard: Norway's five price zones](docs/images/dashboard_zones.png)

- **Five price zones**: prices per zone at daily, weekly or monthly resolution, and the gap
  between the dearest and cheapest zone.
- **Reservoirs**: filling through the year against the 20-year range and median, back to 1995,
  and weekly reservoir deviation against price.
- **Temperature**: winter vs summer sensitivity per zone, for price or consumption, and any
  winter day by day.
- **Forecast backtest**: rerun the rolling backtest for any zone, window and feature set,
  then inspect a single week.

| Temperature | Reservoirs |
|---|---|
| ![Dashboard: winter vs summer temperature effect](docs/images/dashboard_temperature.png) | ![Dashboard: reservoir filling against the 20-year range](docs/images/dashboard_reservoirs.png) |

The findings pages read the local caches in `data/`, so they need no API token once the
fetch scripts have run.

## How the backtest works

The question is the one a day-ahead trader faces: **at noon on day D-1, when
the auction for day D closes, what will each of D's hours cost?**

- For every delivery day in the test year, models see only prices up to the
  end of D-1 (published the day before) and forecast D's 24 hours
  (23 or 25 on daylight-saving days).
- Models are **refitted every day inside the loop**; the backtest checks
  in code that no model's history reaches past the cutoff.
- Exogenous inputs are indexed by when they were **published**: NVE reservoir
  figures for week W appear on the Wednesday after, 13:00, so a forecast
  issued before then cannot use them.
- Baselines: *same hour yesterday* and *same hour last week*.
- Reported: MAE and RMSE over the full year, MAE in the top-5 % price hours,
  MAE by month (including the worst month), and the skill against last week
  (1 − MAE / MAE_baseline).
- Prediction intervals: the in-sample interval the regression reports is
  compared with an out-of-sample interval built from the previous 60 days'
  errors at the same hour.

Code: [`electricity_forecast/backtest.py`](electricity_forecast/backtest.py).

## Data notes

- Day-ahead prices are published per **bidding zone**. Country codes such as
  `NO`, `SE`, `DK`, `IT` or `DE` return no data; use `NO_2`, `SE_3`, `DK_1`,
  `IT_NORD`, `DE_LU`, … (see `SUPPORTED_COUNTRIES` in `config.py`).
- Since **1 October 2025** the day-ahead market clears in 15-minute steps.
  Prices are aggregated to hourly means so the series is uniform.
- The price cache stores timestamps in UTC; validation checks there are no
  gaps, duplicate hours or daylight-saving shifts (`tests/test_history_backtest.py`).
- NVE's "normal" is the 2006–2025 median filling for the same ISO week.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt -r requirements-dev.txt
cp .env.example .env        # add ENTSOE_API_TOKEN (see docs/SETUP_TOKEN.md)

python scripts/fetch_history.py          # NO1–NO5 hourly prices from 2023 → data/*.parquet
python scripts/fetch_fundamentals.py --with-load   # NVE reservoirs, temperature, consumption
python scripts/make_charts.py            # zone, reservoir and temperature charts → outputs/
python scripts/compare_models.py --with-reservoir --with-temperature   # backtest, NO2, last 12 months
streamlit run app/main.py                # dashboard: zones, reservoirs, temperature, backtest
```

The first history download takes a few minutes per zone; reruns fetch only
new days.

## Project layout

```
electricity_forecast/
  config.py               zones, timezones, defaults
  data/entsoe_client.py   ENTSO-E client: retries, 15-min → hourly
  data/history.py         multi-year parquet cache + gap/duplicate validation
  data/nve.py             NVE weekly reservoir filling (open API)
  data/openmeteo.py       Open-Meteo ERA5 daily temperature (no key)
  data/frost.py           MET Norway Frost daily temperature (needs client ID)
  data/consumption.py     ENTSO-E actual load per zone
  seasonal.py             winter vs summer temperature sensitivity
  models/statistical.py   moving average / linear trend / exponential smoothing
  models/linear_regression.py   regression on hour, weekday, lags (+ exogenous)
  backtest.py             rolling day-ahead backtest and metrics
  charts.py               static charts
scripts/                  fetch_history, fetch_fundamentals, make_charts,
                          compare_models (backtest), run_analysis (quick look)
app/                      Streamlit dashboard: findings pages read data/ (no token);
                          live explorer and forecast pages query ENTSO-E
tests/                    unit tests; live-API tests run when a token is set
```

## Tests

```bash
python -m pytest tests/
```

Unit tests use synthetic data and need no token. Live ENTSO-E tests run
when `ENTSOE_API_TOKEN` is set; the cache test runs when `data/` holds
fetched prices.

## Configuration

| Variable | Required | Purpose |
|---|---|---|
| `ENTSOE_API_TOKEN` | yes | ENTSO-E API token |
| `FROST_CLIENT_ID` | no | MET Norway Frost station temperature instead of Open-Meteo |
| `TIMEGPT_API_KEY` | no | Nixtla TimeGPT, optional model (docs/TIMEGPT_SETUP.md) |

Data © ENTSO-E, NVE, Open-Meteo (CC BY 4.0, ERA5 by Copernicus/ECMWF) and
MET Norway, used under their respective terms.
